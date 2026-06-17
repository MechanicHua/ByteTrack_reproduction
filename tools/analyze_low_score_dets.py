import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO

from yolox.exp import get_exp
from yolox.data.data_augment import ValTransform
from yolox.utils import fuse_model, postprocess


def iou_xyxy(box, boxes):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-12)


def parse_args():
    parser = argparse.ArgumentParser("Low-score detection box analysis")
    parser.add_argument("-f", "--exp_file", required=True)
    parser.add_argument("-c", "--ckpt", required=True)
    parser.add_argument("--ann", default="datasets/mot/annotations/val_half.json")
    parser.add_argument("--img-root", default="datasets/mot")
    parser.add_argument("--low-thresh", type=float, default=0.1)
    parser.add_argument("--high-thresh", type=float, default=0.6)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--nms", type=float, default=0.7)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--out", default="YOLOX_outputs/yolox_x_ablation/low_score_analysis")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp = get_exp(args.exp_file, None)
    model = exp.get_model()
    model.eval()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.cuda()

    if args.fuse:
        model = fuse_model(model)
    if args.fp16:
        model = model.half()

    coco = COCO(args.ann)
    img_ids = sorted(coco.getImgIds())
    preproc = ValTransform()

    per_seq = defaultdict(lambda: {"low_total": 0, "low_tp": 0, "low_fp": 0, "high_total": 0})
    total = {"low_total": 0, "low_tp": 0, "low_fp": 0, "high_total": 0}

    detail_path = out_dir / "low_score_details.csv"
    with detail_path.open("w", newline="") as detail_file:
        detail_writer = csv.DictWriter(detail_file, fieldnames=[
            "image_id", "file_name", "seq", "score", "max_iou", "is_tp",
            "x1", "y1", "x2", "y2"
        ])
        detail_writer.writeheader()

        for idx, img_id in enumerate(img_ids, 1):
            info = coco.loadImgs([img_id])[0]
            file_name = info["file_name"]
            img_path = os.path.join(args.img_root, file_name)
            seq = file_name.split("/")[1] if file_name.startswith("train/") else file_name.split("/")[0]

            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(img_path)

            height, width = img.shape[:2]
            img_in, _ = preproc(img, None, exp.test_size)
            img_in = torch.from_numpy(img_in).unsqueeze(0).cuda()
            img_in = img_in.half() if args.fp16 else img_in.float()

            with torch.no_grad():
                outputs = model(img_in)
                outputs = postprocess(outputs, exp.num_classes, args.conf, args.nms)

            ann_ids = coco.getAnnIds(imgIds=[img_id])
            anns = coco.loadAnns(ann_ids)
            gt_boxes = []
            for ann in anns:
                if ann.get("iscrowd", 0):
                    continue
                x, y, w, h = ann["bbox"]
                if w <= 0 or h <= 0:
                    continue
                gt_boxes.append([x, y, x + w, y + h])
            gt_boxes = np.asarray(gt_boxes, dtype=np.float32)

            if outputs[0] is None:
                continue

            dets = outputs[0].detach().float().cpu().numpy()
            ratio = min(exp.test_size[0] / height, exp.test_size[1] / width)
            dets[:, :4] /= ratio

            for det in dets:
                x1, y1, x2, y2 = det[:4]
                score = float(det[4] * det[5])
                max_iou = float(iou_xyxy(det[:4], gt_boxes).max()) if len(gt_boxes) else 0.0

                if score >= args.high_thresh:
                    per_seq[seq]["high_total"] += 1
                    total["high_total"] += 1
                    continue

                if args.low_thresh <= score < args.high_thresh:
                    is_tp = max_iou >= args.iou_thresh
                    per_seq[seq]["low_total"] += 1
                    total["low_total"] += 1
                    if is_tp:
                        per_seq[seq]["low_tp"] += 1
                        total["low_tp"] += 1
                    else:
                        per_seq[seq]["low_fp"] += 1
                        total["low_fp"] += 1

                    detail_writer.writerow({
                        "image_id": img_id,
                        "file_name": file_name,
                        "seq": seq,
                        "score": f"{score:.6f}",
                        "max_iou": f"{max_iou:.6f}",
                        "is_tp": int(is_tp),
                        "x1": f"{x1:.2f}",
                        "y1": f"{y1:.2f}",
                        "x2": f"{x2:.2f}",
                        "y2": f"{y2:.2f}",
                    })

            if idx % 500 == 0:
                print(f"processed {idx}/{len(img_ids)} images")

    summary_path = out_dir / "low_score_summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "seq", "low_total", "low_tp", "low_fp", "low_tp_ratio",
            "high_total", "low_to_high_ratio"
        ])
        writer.writeheader()

        for seq, s in sorted(per_seq.items()):
            low_total = s["low_total"]
            high_total = s["high_total"]
            writer.writerow({
                "seq": seq,
                "low_total": low_total,
                "low_tp": s["low_tp"],
                "low_fp": s["low_fp"],
                "low_tp_ratio": f"{s['low_tp'] / low_total:.4f}" if low_total else "0.0000",
                "high_total": high_total,
                "low_to_high_ratio": f"{low_total / max(high_total, 1):.4f}",
            })

        low_total = total["low_total"]
        high_total = total["high_total"]
        writer.writerow({
            "seq": "OVERALL",
            "low_total": low_total,
            "low_tp": total["low_tp"],
            "low_fp": total["low_fp"],
            "low_tp_ratio": f"{total['low_tp'] / low_total:.4f}" if low_total else "0.0000",
            "high_total": high_total,
            "low_to_high_ratio": f"{low_total / max(high_total, 1):.4f}",
        })

    print("saved:", summary_path)
    print("saved:", detail_path)
    print("overall:", total)


if __name__ == "__main__":
    main()
