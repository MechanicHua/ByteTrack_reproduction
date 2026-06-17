import argparse
from pathlib import Path

import cv2
import motmetrics as mm
import numpy as np
import pandas as pd


def xywhn_to_tlwh(xc, yc, w, h, img_w, img_h):
    bw = w * img_w
    bh = h * img_h
    x = xc * img_w - bw / 2
    y = yc * img_h - bh / 2
    return x, y, bw, bh


def load_gt(gt_path, half="all"):
    gt = pd.read_csv(gt_path, header=None)
    gt.columns = ["frame", "id", "x", "y", "w", "h", "mark", "class", "vis"]
    gt = gt[(gt["mark"] == 1) & (gt["class"] == 1)]

    if half == "val_half":
        max_frame = gt["frame"].max()
        gt = gt[gt["frame"] > max_frame // 2]
    elif half == "train_half":
        max_frame = gt["frame"].max()
        gt = gt[gt["frame"] <= max_frame // 2]

    return gt


def parse_label_line(parts):
    # Expected Ultralytics save_txt track formats:
    # class xc yc w h track_id
    # class xc yc w h conf track_id
    # class track_id xc yc w h conf
    vals = [float(p) for p in parts]
    if len(vals) == 6:
        cls, xc, yc, w, h, tid = vals
        conf = 1.0
    elif len(vals) >= 7:
        cls = vals[0]
        # Heuristic: normalized coords should be <= 1.
        if vals[1] <= 1 and vals[2] <= 1 and vals[3] <= 1 and vals[4] <= 1:
            xc, yc, w, h, conf, tid = vals[1], vals[2], vals[3], vals[4], vals[5], vals[6]
        else:
            tid, xc, yc, w, h, conf = vals[1], vals[2], vals[3], vals[4], vals[5], vals[6]
    else:
        return None

    return int(cls), int(tid), xc, yc, w, h, float(conf)


def load_pred(labels_dir, img_dir):
    preds = []
    label_files = sorted(Path(labels_dir).glob("*.txt"))

    for lf in label_files:
        stem = lf.stem
        try:
            frame = int(stem)
        except ValueError:
            # Some Ultralytics outputs may use original image stem.
            frame = int("".join(ch for ch in stem if ch.isdigit()))

        img_path = Path(img_dir) / f"{frame:06d}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        for line in lf.read_text().splitlines():
            parts = line.strip().split()
            parsed = parse_label_line(parts)
            if parsed is None:
                continue
            cls, tid, xc, yc, w, h, conf = parsed
            if cls != 0:
                continue
            x, y, bw, bh = xywhn_to_tlwh(xc, yc, w, h, img_w, img_h)
            preds.append([frame, tid, x, y, bw, bh, conf])

    return pd.DataFrame(preds, columns=["frame", "id", "x", "y", "w", "h", "conf"])


def evaluate(gt, pred):
    acc = mm.MOTAccumulator(auto_id=True)

    frames = sorted(set(gt["frame"].unique()) | set(pred["frame"].unique()))
    for frame in frames:
        g = gt[gt["frame"] == frame]
        p = pred[pred["frame"] == frame]

        gt_ids = g["id"].astype(int).tolist()
        pred_ids = p["id"].astype(int).tolist()

        gt_boxes = g[["x", "y", "w", "h"]].to_numpy()
        pred_boxes = p[["x", "y", "w", "h"]].to_numpy()

        dists = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=0.5)
        acc.update(gt_ids, pred_ids, dists)

    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=mm.metrics.motchallenge_metrics, name="YOLO11-MOT17-02")
    print(mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap=mm.io.motchallenge_metric_names,
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--half", default="all", choices=["all", "train_half", "val_half"])
    args = parser.parse_args()

    gt = load_gt(args.gt, args.half)
    pred = load_pred(args.labels, args.img_dir)

    print("GT boxes:", len(gt))
    print("Pred boxes:", len(pred))
    print("GT frames:", gt["frame"].min(), gt["frame"].max())
    print("Pred frames:", pred["frame"].min(), pred["frame"].max())
    evaluate(gt, pred)


if __name__ == "__main__":
    main()
