# ByteTrack

## 本项目文件说明（复现整理版）

本仓库是在原始 ByteTrack 代码基础上进行论文复现与补充实验的工作目录。原始 ByteTrack 的安装、训练、推理和模型说明仍保留在本 README 后半部分；本节放在最前面，用于说明当前项目中各类代码、配置、数据、权重和实验结果文件的用途。

本次整理只补充文档索引，不移动、不删除已有代码、数据集、权重或实验结果。后续复现实验建议优先按照本节的路径查找文件，再参考下面的官方 README 说明。

### 1. 快速入口

| 路径 | 类型 | 说明 |
|---|---|---|
| `README.md` | 文档 | 当前文件。顶部为本复现项目文件说明，后半部分为原始 ByteTrack 官方说明。 |
| `tools/track.py` | 跟踪入口 | ByteTrack 主评估脚本；MOT17/MOT20 val-half、本地 tracking 指标主要由该脚本产生。 |
| `tools/train.py` | 训练入口 | YOLOX/ByteTrack detector 训练入口。 |
| `exps/example/mot/` | 实验配置 | MOT17、MOT20、YOLOX-X/S 等训练和验证配置集中放在这里。 |
| `yolox/tracker/byte_tracker.py` | 核心算法 | ByteTrack 二阶段关联逻辑的核心实现。 |
| `yolox/` | 主代码包 | YOLOX 模型、数据集、训练、评估、tracker 和工具函数实现。 |
| `datasets/` | 数据目录 | MOT17、MOT20、CrowdHuman、Cityscapes、ETHZ 及混合 COCO annotation。 |
| `pretrained/` | 预训练权重 | 官方 ByteTrack / ReID / YOLOX 预训练权重存放目录。 |
| `YOLOX_outputs/` | 实验输出 | 训练 checkpoint、tracking 结果、评估日志、MOT20 横向验证日志等。 |
| `reports/figures/` | 报告图片 | threshold ablation、low-score 分析、定性可视化示例图。 |
| `YOLO11_outputs/` | 扩展实验 | YOLO11 + ByteTrack 单序列扩展实验输出。 |

如工作区中存在 `bytetrack_reproduction_report.md`、`bytetrack_reproduction_log.md` 或 `bytetrack_conversation_handoff_*.md`，它们分别对应复现实验报告、连续实验日志和对话交接记录；这些文件属于复现过程文档，优先用于查阅已完成实验的结论与命令。

### 2. 核心算法代码

| 路径 | 说明 |
|---|---|
| `yolox/tracker/byte_tracker.py` | ByteTrack 主 tracker。核心逻辑包括高分检测框第一次关联、低分检测框第二次关联、lost/removed track 管理、track 激活与更新。 |
| `yolox/tracker/basetrack.py` | track 基类和状态定义，例如 `Tracked`、`Lost`、`Removed` 等生命周期状态。 |
| `yolox/tracker/kalman_filter.py` | ByteTrack 运动模型使用的 Kalman Filter。 |
| `yolox/tracker/matching.py` | IoU 距离、线性分配、融合检测分数等匹配函数。 |
| `yolox/sort_tracker/sort.py` | SORT baseline 实现，用于无 ReID 的对照实验。 |
| `yolox/deepsort_tracker/` | DeepSORT baseline 相关代码，包括 ReID 网络、检测封装、Kalman Filter 和匹配逻辑。 |
| `yolox/motdt_tracker/` | MOTDT baseline 相关代码，包括 ReID 模型、关联和 track 管理。 |
| `yolox/tracking_utils/` | MOT 格式读写、计时器、评估辅助函数等 tracking 工具。 |

### 3. YOLOX 模型、训练与评估代码

| 路径 | 说明 |
|---|---|
| `yolox/models/` | YOLOX backbone、FPN、head、loss 和整体模型定义。 |
| `yolox/data/` | 数据增强、dataloader、sampler、MOTDataset、COCO/MOT 数据读取逻辑。 |
| `yolox/evaluators/` | COCO AP 和 MOT 评估封装。tracking 结果中的 AP、AP50、AP75 等来自这里。 |
| `yolox/core/` | 训练主循环、分布式启动、trainer 等核心训练流程。 |
| `yolox/exp/` | 实验配置基类和配置加载逻辑。 |
| `yolox/utils/` | checkpoint、可视化、box 处理、日志、分布式同步、学习率调度等通用工具。 |
| `yolox/layers/` | YOLOX 自定义 layer 和 fast COCO eval C++/CUDA 扩展。 |

### 4. 复现实验配置文件

`exps/example/mot/` 是本项目最重要的配置目录。训练、验证、MOT20 横向比较都通过这些 Exp 文件指定数据集、模型尺寸、输入尺寸、测试尺寸和 annotation。

| 配置文件 | 用途 |
|---|---|
| `yolox_x_ablation.py` | MOT17 half-train + CrowdHuman ablation 配置；用于论文核心 ablation、threshold scan、low-score、ReID/SORT 对比。 |
| `yolox_x_mix_det.py` | YOLOX-X full / mix-det 训练配置；训练数据为 MOT17 + CrowdHuman + Cityperson + ETHZ 混合数据。 |
| `yolox_x_mix_det_val.py` | 本复现新增/使用的 YOLOX-X MOT17 val-half 验证配置，用于官方 X 权重和本地 full/latest 权重本地验证。 |
| `yolox_x_mix_mot20_ch.py` | 官方 MOT20 X 配置，训练包含 MOT20；只适合作为 MOT20 域内模型或参考上界。 |
| `yolox_x_mix_mot20_ch_val.py` | 本复现新增/使用的 YOLOX-X MOT20 val-half 横向验证配置。用于无法做 MOTChallenge 官网验证时比较 full X 权重。 |
| `yolox_s_mix_det.py` | YOLOX-S mix-det 训练配置；本地 S best 权重来自该配置。 |
| `yolox_s_mix_det_val.py` | 本复现新增/使用的 YOLOX-S MOT17 val-half 补充验证配置。 |
| `yolox_s_mix_mot20_ch_val.py` | 本复现新增/使用的 YOLOX-S MOT20 val-half 横向验证配置。当前 full/S 横向比较主口径使用该配置和 X 的 MOT20 val 配置。 |
| `yolox_l_mix_det.py`, `yolox_m_mix_det.py`, `yolox_tiny_mix_det.py`, `yolox_nano_mix_det.py` | 其他模型尺寸的 mix-det 配置；当前复现重点不在这些模型。 |
| `yolox_x_ch.py`, `yolox_x_mot17_half.py` | CrowdHuman 或 MOT17 half 相关基础配置。 |

当前无法依赖 MOTChallenge 官网 test 评测时，建议统一使用 MOT20 val-half 做横向比较：YOLOX-X 使用 `yolox_x_mix_mot20_ch_val.py`，YOLOX-S 使用 `yolox_s_mix_mot20_ch_val.py`。MOT20 未进入当前 MOT17 full / ablation / S mix-det 训练集，因此该口径适合比较跨数据集泛化能力。

### 5. 命令行脚本说明

| 脚本 | 说明 |
|---|---|
| `tools/track.py` | ByteTrack 主 tracking / validation 脚本。常用参数包括 `-f` 配置文件、`-c` checkpoint、`-b 1`、`--fp16`、`--fuse`、`--track_thresh`、`--match_thresh`、`--mot20`。 |
| `tools/track_sort.py` | SORT baseline tracking 脚本。 |
| `tools/track_deepsort.py` | DeepSORT + ReID baseline tracking 脚本。 |
| `tools/track_motdt.py` | MOTDT + ReID baseline tracking 脚本。 |
| `tools/train.py` | 训练入口。训练 full、ablation、S 模型时通过 `-f exps/example/mot/*.py` 指定配置。 |
| `tools/analyze_low_score_dets.py` | 本复现新增/使用的低分检测框分析脚本，用于统计 `0.1 <= score < 0.6` 区间内可匹配 GT 的比例。 |
| `tools/eval_yolo11_mot17_seq.py` | 本复现新增/使用的 YOLO11 + ByteTrack 单序列扩展评估脚本。 |
| `tools/convert_mot17_to_coco.py`, `tools/convert_mot20_to_coco.py` | 将 MOT17/MOT20 转为 COCO annotation。 |
| `tools/convert_crowdhuman_to_coco.py`, `tools/convert_cityperson_to_coco.py`, `tools/convert_ethz_to_coco.py` | 将 CrowdHuman、Cityperson、ETHZ 转为 COCO annotation。 |
| `tools/mix_data_ablation.py` | 生成 ablation 训练所需的混合数据 annotation。 |
| `tools/mix_data_test_mot17.py` | 生成 MOT17 full / mix-det 训练所需的混合数据 annotation。 |
| `tools/mix_data_test_mot20.py` | 生成 MOT20 训练所需的混合数据 annotation。 |
| `tools/demo_track.py` | 视频或图片 demo tracking。 |
| `tools/txt2video.py`, `tools/convert_video.py` | tracking 结果可视化和视频转换辅助脚本。 |
| `tools/interpolation.py` | MOT 结果插值后处理脚本。 |
| `tools/mota.py` | MOT 指标计算相关脚本。 |
| `tools/export_onnx.py`, `tools/trt.py` | 模型导出 ONNX / TensorRT 相关脚本。 |

### 6. 数据目录说明

| 目录 | 说明 |
|---|---|
| `datasets/mot/` | MOT17 数据及 COCO annotation，包含 `annotations/train.json`、`train_half.json`、`val_half.json`、`test.json`。 |
| `datasets/MOT20/` | MOT20 数据及 COCO annotation，当前横向比较使用 `annotations/val_half.json` 和 train split 的 `gt_val_half.txt`。 |
| `datasets/crowdhuman/` | CrowdHuman 数据和 COCO annotation。 |
| `datasets/Cityscapes/` | Cityperson / Cityscapes 相关训练数据。 |
| `datasets/ETHZ/` | ETHZ 训练数据。 |
| `datasets/mix_mot_ch/` | ablation 训练混合数据，主要用于 `yolox_x_ablation.py`。 |
| `datasets/mix_det/` | MOT17 full / mix-det 与 YOLOX-S mix-det 使用的混合训练数据。当前检查显示其中不包含 MOT20。 |
| `datasets/mix_mot20_ch/` | MOT20 专用训练混合数据，包含 MOT20；只用于 MOT20 专用模型，不用于公平泛化对比。 |

### 7. 权重与输出目录说明

| 路径 | 说明 |
|---|---|
| `pretrained/` | 官方预训练权重目录，例如 `bytetrack_x_mot17.pth.tar`、`bytetrack_s_mot17.pth.tar`、`bytetrack_x_mot20.tar`、DeepSORT/MOTDT ReID 权重等。 |
| `YOLOX_outputs/yolox_x_ablation/` | YOLOX-X ablation 训练输出、checkpoint、原始日志和部分历史 tracking 结果。 |
| `YOLOX_outputs/yolox_x_ablation/reid_best_logs/` | BYTE、SORT、DeepSORT、MOTDT 在同一 ablation best detector 上的对比日志。 |
| `YOLOX_outputs/yolox_x_ablation/threshold_logs/` | threshold ablation 日志。 |
| `YOLOX_outputs/yolox_x_ablation/no_low_logs/` | 禁用低分框二次关联的对比日志。 |
| `YOLOX_outputs/yolox_x_mix_det/` | YOLOX-X full / mix-det 本地训练输出。当前存在 `latest_ckpt.pth.tar`，本地 `best_ckpt.pth.tar` 在当前目录中未找到。 |
| `YOLOX_outputs/yolox_x_mix_det_val/` | YOLOX-X MOT17 val-half 本地验证输出。 |
| `YOLOX_outputs/mot20_val_compare_logs/` | YOLOX-X MOT20 val-half 横向比较日志，包括 official MOT17 X、local full/latest、official MOT20 X。 |
| `YOLOX_outputs/yolox_s_mix_det/` | YOLOX-S mix-det 本地训练输出，包含本地 S `best_ckpt.pth.tar`。 |
| `YOLOX_outputs/yolox_s_mix_det_val/` | YOLOX-S MOT17 val-half 补充验证日志。 |
| `YOLOX_outputs/yolox_s_mot20_val_compare_logs/` | YOLOX-S MOT20 val-half 横向比较日志，包括 official S 和 local S best。 |
| `YOLO11_outputs/` | YOLO11 + ByteTrack 扩展实验输出。 |

### 8. 报告与图像文件

| 路径 | 说明 |
|---|---|
| `reports/figures/threshold_ablation_mot17_halfval.png` / `.svg` | `track_thresh` 扫描实验图。 |
| `reports/figures/low_score_detection_analysis.png` / `.svg` | 低分检测框 TP/FP 分析图。 |
| `reports/figures/mot17_09_ablation_frame260.jpg` | MOT17-09 ablation 定性示例帧。 |
| `reports/figures/mot17_14_full_frame375.jpg` | MOT17-14 full test 定性示例帧。 |
| `assets/` | 原始 ByteTrack README 使用的官方图片和 GIF。 |
| `videos/` | demo 视频素材。 |

### 9. 部署、教程和构建目录

| 路径 | 说明 |
|---|---|
| `deploy/ONNXRuntime/` | ONNXRuntime 部署示例。 |
| `deploy/TensorRT/` | TensorRT C++ / Python 部署示例。 |
| `deploy/DeepStream/` | NVIDIA DeepStream 部署示例。 |
| `deploy/ncnn/` | ncnn 部署示例。 |
| `tutorials/` | ByteTrack 迁移到 CenterTrack、FairMOT、JDE、MOTR、QDTrack、TransTrack 等 tracker 的教程代码。 |
| `build/`, `yolox.egg-info/` | 本地 `setup.py develop` 或扩展编译生成文件，一般不需要手动修改。 |
| `.vscode/` | 本地 IDE 配置。 |

### 10. 当前复现评判口径

当前无法依赖 MOTChallenge 官网 test 验证，因此本项目使用 MOT20 val-half 作为 MOT17 full 与 YOLOX-S 的主要横向比较口径。公平比较只包含训练未使用 MOT20 的权重：

| 模型 | 权重 | MOT20 val-half 角色 |
|---|---|---|
| Official MOT17 X | `pretrained/bytetrack_x_mot17.pth.tar` | full X 官方权重泛化验证。 |
| Local full/latest X | `YOLOX_outputs/yolox_x_mix_det/latest_ckpt.pth.tar` | 本地 full/latest 权重泛化验证。 |
| Official MOT17 S | `pretrained/bytetrack_s_mot17.pth.tar` | S 官方权重泛化验证。 |
| Local S best | `YOLOX_outputs/yolox_s_mix_det/best_ckpt.pth.tar` | 本地 S best 权重泛化验证。 |
| Official MOT20 X | `pretrained/bytetrack_x_mot20.tar` | 训练包含 MOT20，只作为 MOT20 域内参考上界。 |

复现 tracking 测试阶段统一使用 `-b 1`，不使用 `-o/--occupy`，避免预占显存。

---

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/bytetrack-multi-object-tracking-by-1/multi-object-tracking-on-mot17)](https://paperswithcode.com/sota/multi-object-tracking-on-mot17?p=bytetrack-multi-object-tracking-by-1)

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/bytetrack-multi-object-tracking-by-1/multi-object-tracking-on-mot20-1)](https://paperswithcode.com/sota/multi-object-tracking-on-mot20-1?p=bytetrack-multi-object-tracking-by-1)

#### ByteTrack is a simple, fast and strong multi-object tracker.

<p align="center"><img src="assets/sota.png" width="500"/></p>

> [**ByteTrack: Multi-Object Tracking by Associating Every Detection Box**](https://arxiv.org/abs/2110.06864)
> 
> Yifu Zhang, Peize Sun, Yi Jiang, Dongdong Yu, Fucheng Weng, Zehuan Yuan, Ping Luo, Wenyu Liu, Xinggang Wang
> 
> *[arXiv 2110.06864](https://arxiv.org/abs/2110.06864)*

## Demo Links
| Google Colab Demo | Huggingface Demo |                  YouTube Tutorial                   | Original Paper: ByteTrack |
|:-----------------:|:----------------:|:---------------------------------------------------:|:-------------------------:|
|[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1bDilg4cmXFa8HCKHbsZ_p16p0vrhLyu0?usp=sharing)|[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/akhaliq/bytetrack)|[![YouTube](https://badges.aleen42.com/src/youtube.svg)](https://youtu.be/QCG8QMhga9k)|[arXiv 2110.06864](https://arxiv.org/abs/2110.06864) |
* Integrated to [Huggingface Spaces](https://huggingface.co/spaces) with [Gradio](https://github.com/gradio-app/gradio).


## Abstract
Multi-object tracking (MOT) aims at estimating bounding boxes and identities of objects in videos. Most methods obtain identities by associating detection boxes whose scores are higher than a threshold. The objects with low detection scores, e.g. occluded objects, are simply thrown away, which brings non-negligible true object missing and fragmented trajectories. To solve this problem, we present a simple, effective and generic association method, tracking by associating every detection box instead of only the high score ones. For the low score detection boxes, we utilize their similarities with tracklets to recover true objects and filter out the background detections. When applied to 9 different state-of-the-art trackers, our method achieves consistent improvement on IDF1 scores ranging from 1 to 10 points. To put forwards the state-of-the-art performance of MOT, we design a simple and strong tracker, named ByteTrack. For the first time, we achieve 80.3 MOTA, 77.3 IDF1 and 63.1 HOTA on the test set of MOT17 with 30 FPS running speed on a single V100 GPU.
<p align="center"><img src="assets/teasing.png" width="400"/></p>

## News
* (2022.07) Our paper is accepted by ECCV 2022!
* (2022.06) A [nice re-implementation](https://github.com/PaddlePaddle/PaddleDetection/tree/develop/configs/mot/bytetrack) by Baidu [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection)!

## Tracking performance
### Results on MOT challenge test set
| Dataset    |  MOTA | IDF1 | HOTA | MT | ML | FP | FN | IDs | FPS |
|------------|-------|------|------|-------|-------|------|------|------|------|
|MOT17       | 80.3 | 77.3 | 63.1 | 53.2% | 14.5% | 25491 | 83721 | 2196 | 29.6 |
|MOT20       | 77.8 | 75.2 | 61.3 | 69.2% | 9.5%  | 26249 | 87594 | 1223 | 13.7 |

### Visualization results on MOT challenge test set
<img src="assets/MOT17-01-SDP.gif" width="400"/>   <img src="assets/MOT17-07-SDP.gif" width="400"/>
<img src="assets/MOT20-07.gif" width="400"/>   <img src="assets/MOT20-08.gif" width="400"/>

## Installation
### 1. Installing on the host machine
Step1. Install ByteTrack.
```shell
git clone https://github.com/ifzhang/ByteTrack.git
cd ByteTrack
pip3 install -r requirements.txt
python3 setup.py develop
```

Step2. Install [pycocotools](https://github.com/cocodataset/cocoapi).

```shell
pip3 install cython; pip3 install 'git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI'
```

Step3. Others
```shell
pip3 install cython_bbox
```
### 2. Docker build
```shell
docker build -t bytetrack:latest .

# Startup sample
mkdir -p pretrained && \
mkdir -p YOLOX_outputs && \
xhost +local: && \
docker run --gpus all -it --rm \
-v $PWD/pretrained:/workspace/ByteTrack/pretrained \
-v $PWD/datasets:/workspace/ByteTrack/datasets \
-v $PWD/YOLOX_outputs:/workspace/ByteTrack/YOLOX_outputs \
-v /tmp/.X11-unix/:/tmp/.X11-unix:rw \
--device /dev/video0:/dev/video0:mwr \
--net=host \
-e XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR \
-e DISPLAY=$DISPLAY \
--privileged \
bytetrack:latest
```

## Data preparation

Download [MOT17](https://motchallenge.net/), [MOT20](https://motchallenge.net/), [CrowdHuman](https://www.crowdhuman.org/), [Cityperson](https://github.com/Zhongdao/Towards-Realtime-MOT/blob/master/DATASET_ZOO.md), [ETHZ](https://github.com/Zhongdao/Towards-Realtime-MOT/blob/master/DATASET_ZOO.md) and put them under <ByteTrack_HOME>/datasets in the following structure:
```
datasets
   |——————mot
   |        └——————train
   |        └——————test
   └——————crowdhuman
   |         └——————Crowdhuman_train
   |         └——————Crowdhuman_val
   |         └——————annotation_train.odgt
   |         └——————annotation_val.odgt
   └——————MOT20
   |        └——————train
   |        └——————test
   └——————Cityscapes
   |        └——————images
   |        └——————labels_with_ids
   └——————ETHZ
            └——————eth01
            └——————...
            └——————eth07
```

Then, you need to turn the datasets to COCO format and mix different training data:

```shell
cd <ByteTrack_HOME>
python3 tools/convert_mot17_to_coco.py
python3 tools/convert_mot20_to_coco.py
python3 tools/convert_crowdhuman_to_coco.py
python3 tools/convert_cityperson_to_coco.py
python3 tools/convert_ethz_to_coco.py
```

Before mixing different datasets, you need to follow the operations in [mix_xxx.py](https://github.com/ifzhang/ByteTrack/blob/c116dfc746f9ebe07d419caa8acba9b3acfa79a6/tools/mix_data_ablation.py#L6) to create a data folder and link. Finally, you can mix the training data:

```shell
cd <ByteTrack_HOME>
python3 tools/mix_data_ablation.py
python3 tools/mix_data_test_mot17.py
python3 tools/mix_data_test_mot20.py
```


## Model zoo

### Ablation model

Train on CrowdHuman and MOT17 half train, evaluate on MOT17 half val

| Model    |  MOTA | IDF1 | IDs | FPS |
|------------|-------|------|------|------|
|ByteTrack_ablation [[google]](https://drive.google.com/file/d/1iqhM-6V_r1FpOlOzrdP_Ejshgk0DxOob/view?usp=sharing), [[baidu(code:eeo8)]](https://pan.baidu.com/s/1W5eRBnxc4x9V8gm7dgdEYg) | 76.6 | 79.3 | 159 | 29.6 |

### MOT17 test model

Train on CrowdHuman, MOT17, Cityperson and ETHZ, evaluate on MOT17 train.

* **Standard models**

| Model    |  MOTA | IDF1 | IDs | FPS |
|------------|-------|------|------|------|
|bytetrack_x_mot17 [[google]](https://drive.google.com/file/d/1P4mY0Yyd3PPTybgZkjMYhFri88nTmJX5/view?usp=sharing), [[baidu(code:ic0i)]](https://pan.baidu.com/s/1OJKrcQa_JP9zofC6ZtGBpw) | 90.0 | 83.3 | 422 | 29.6 |
|bytetrack_l_mot17 [[google]](https://drive.google.com/file/d/1XwfUuCBF4IgWBWK2H7oOhQgEj9Mrb3rz/view?usp=sharing), [[baidu(code:1cml)]](https://pan.baidu.com/s/1242adimKM6TYdeLU2qnuRA) | 88.7 | 80.7 | 460 | 43.7 |
|bytetrack_m_mot17 [[google]](https://drive.google.com/file/d/11Zb0NN_Uu7JwUd9e6Nk8o2_EUfxWqsun/view?usp=sharing), [[baidu(code:u3m4)]](https://pan.baidu.com/s/1fKemO1uZfvNSLzJfURO4TQ) | 87.0 | 80.1 | 477 | 54.1 |
|bytetrack_s_mot17 [[google]](https://drive.google.com/file/d/1uSmhXzyV1Zvb4TJJCzpsZOIcw7CCJLxj/view?usp=sharing), [[baidu(code:qflm)]](https://pan.baidu.com/s/1PiP1kQfgxAIrnGUbFP6Wfg) | 79.2 | 74.3 | 533 | 64.5 |

* **Light models**

| Model    |  MOTA | IDF1 | IDs | Params(M) | FLOPs(G) |
|------------|-------|------|------|------|-------|
|bytetrack_nano_mot17 [[google]](https://drive.google.com/file/d/1AoN2AxzVwOLM0gJ15bcwqZUpFjlDV1dX/view?usp=sharing), [[baidu(code:1ub8)]](https://pan.baidu.com/s/1dMxqBPP7lFNRZ3kFgDmWdw) | 69.0 | 66.3 | 531 | 0.90 | 3.99 |
|bytetrack_tiny_mot17 [[google]](https://drive.google.com/file/d/1LFAl14sql2Q5Y9aNFsX_OqsnIzUD_1ju/view?usp=sharing), [[baidu(code:cr8i)]](https://pan.baidu.com/s/1jgIqisPSDw98HJh8hqhM5w) | 77.1 | 71.5 | 519 | 5.03 | 24.45 |



### MOT20 test model

Train on CrowdHuman and MOT20, evaluate on MOT20 train.


| Model    |  MOTA | IDF1 | IDs | FPS |
|------------|-------|------|------|------|
|bytetrack_x_mot20 [[google]](https://drive.google.com/file/d/1HX2_JpMOjOIj1Z9rJjoet9XNy_cCAs5U/view?usp=sharing), [[baidu(code:3apd)]](https://pan.baidu.com/s/1bowJJj0bAnbhEQ3_6_Am0A) | 93.4 | 89.3 | 1057 | 17.5 |


## Training

The COCO pretrained YOLOX model can be downloaded from their [model zoo](https://github.com/Megvii-BaseDetection/YOLOX/tree/0.1.0). After downloading the pretrained models, you can put them under <ByteTrack_HOME>/pretrained.

* **Train ablation model (MOT17 half train and CrowdHuman)**

```shell
cd <ByteTrack_HOME>
python3 tools/train.py -f exps/example/mot/yolox_x_ablation.py -d 8 -b 48 --fp16 -o -c pretrained/yolox_x.pth
```

* **Train MOT17 test model (MOT17 train, CrowdHuman, Cityperson and ETHZ)**

```shell
cd <ByteTrack_HOME>
python3 tools/train.py -f exps/example/mot/yolox_x_mix_det.py -d 8 -b 48 --fp16 -o -c pretrained/yolox_x.pth
```

* **Train MOT20 test model (MOT20 train, CrowdHuman)**

For MOT20, you need to clip the bounding boxes inside the image.

Add clip operation in [line 134-135 in data_augment.py](https://github.com/ifzhang/ByteTrack/blob/72cd6dd24083c337a9177e484b12bb2b5b3069a6/yolox/data/data_augment.py#L134), [line 122-125 in mosaicdetection.py](https://github.com/ifzhang/ByteTrack/blob/72cd6dd24083c337a9177e484b12bb2b5b3069a6/yolox/data/datasets/mosaicdetection.py#L122), [line 217-225 in mosaicdetection.py](https://github.com/ifzhang/ByteTrack/blob/72cd6dd24083c337a9177e484b12bb2b5b3069a6/yolox/data/datasets/mosaicdetection.py#L217), [line 115-118 in boxes.py](https://github.com/ifzhang/ByteTrack/blob/72cd6dd24083c337a9177e484b12bb2b5b3069a6/yolox/utils/boxes.py#L115).

```shell
cd <ByteTrack_HOME>
python3 tools/train.py -f exps/example/mot/yolox_x_mix_mot20_ch.py -d 8 -b 48 --fp16 -o -c pretrained/yolox_x.pth
```

* **Train custom dataset**

First, you need to prepare your dataset in COCO format. You can refer to [MOT-to-COCO](https://github.com/ifzhang/ByteTrack/blob/main/tools/convert_mot17_to_coco.py) or [CrowdHuman-to-COCO](https://github.com/ifzhang/ByteTrack/blob/main/tools/convert_crowdhuman_to_coco.py). Then, you need to create a Exp file for your dataset. You can refer to the [CrowdHuman](https://github.com/ifzhang/ByteTrack/blob/main/exps/example/mot/yolox_x_ch.py) training Exp file. Don't forget to modify get_data_loader() and get_eval_loader in your Exp file. Finally, you can train bytetrack on your dataset by running:

```shell
cd <ByteTrack_HOME>
python3 tools/train.py -f exps/example/mot/your_exp_file.py -d 8 -b 48 --fp16 -o -c pretrained/yolox_x.pth
```


## Tracking

* **Evaluation on MOT17 half val**

Run ByteTrack:

```shell
cd <ByteTrack_HOME>
python3 tools/track.py -f exps/example/mot/yolox_x_ablation.py -c pretrained/bytetrack_ablation.pth.tar -b 1 -d 1 --fp16 --fuse
```
You can get 76.6 MOTA using our pretrained model.

Run other trackers:
```shell
python3 tools/track_sort.py -f exps/example/mot/yolox_x_ablation.py -c pretrained/bytetrack_ablation.pth.tar -b 1 -d 1 --fp16 --fuse
python3 tools/track_deepsort.py -f exps/example/mot/yolox_x_ablation.py -c pretrained/bytetrack_ablation.pth.tar -b 1 -d 1 --fp16 --fuse
python3 tools/track_motdt.py -f exps/example/mot/yolox_x_ablation.py -c pretrained/bytetrack_ablation.pth.tar -b 1 -d 1 --fp16 --fuse
```

* **Test on MOT17**

Run ByteTrack:

```shell
cd <ByteTrack_HOME>
python3 tools/track.py -f exps/example/mot/yolox_x_mix_det.py -c pretrained/bytetrack_x_mot17.pth.tar -b 1 -d 1 --fp16 --fuse
python3 tools/interpolation.py
```
Submit the txt files to [MOTChallenge](https://motchallenge.net/) website and you can get 79+ MOTA (For 80+ MOTA, you need to carefully tune the test image size and high score detection threshold of each sequence).

* **Test on MOT20**

We use the input size 1600 x 896 for MOT20-04, MOT20-07 and 1920 x 736 for MOT20-06, MOT20-08. You can edit it in [yolox_x_mix_mot20_ch.py](https://github.com/ifzhang/ByteTrack/blob/main/exps/example/mot/yolox_x_mix_mot20_ch.py)

Run ByteTrack:

```shell
cd <ByteTrack_HOME>
python3 tools/track.py -f exps/example/mot/yolox_x_mix_mot20_ch.py -c pretrained/bytetrack_x_mot20.pth.tar -b 1 -d 1 --fp16 --fuse --match_thresh 0.7 --mot20
python3 tools/interpolation.py
```
Submit the txt files to [MOTChallenge](https://motchallenge.net/) website and you can get 77+ MOTA (For higher MOTA, you need to carefully tune the test image size and high score detection threshold of each sequence).

## Applying BYTE to other trackers

See [tutorials](https://github.com/ifzhang/ByteTrack/tree/main/tutorials).

## Combining BYTE with other detectors

Suppose you have already got the detection results 'dets' (x1, y1, x2, y2, score) from other detectors, you can simply pass the detection results to BYTETracker (you need to first modify some post-processing code according to the format of your detection results in [byte_tracker.py](https://github.com/ifzhang/ByteTrack/blob/main/yolox/tracker/byte_tracker.py)):

```
from yolox.tracker.byte_tracker import BYTETracker
tracker = BYTETracker(args)
for image in images:
   dets = detector(image)
   online_targets = tracker.update(dets, info_imgs, img_size)
```

You can get the tracking results in each frame from 'online_targets'. You can refer to [mot_evaluators.py](https://github.com/ifzhang/ByteTrack/blob/main/yolox/evaluators/mot_evaluator.py) to pass the detection results to BYTETracker.

## Demo

<img src="assets/palace_demo.gif" width="600"/>

```shell
cd <ByteTrack_HOME>
python3 tools/demo_track.py video -f exps/example/mot/yolox_x_mix_det.py -c pretrained/bytetrack_x_mot17.pth.tar --fp16 --fuse --save_result
```

## Deploy

1.  [ONNX export and ONNXRuntime](./deploy/ONNXRuntime)
2.  [TensorRT in Python](./deploy/TensorRT/python)
3.  [TensorRT in C++](./deploy/TensorRT/cpp)
4.  [ncnn in C++](./deploy/ncnn/cpp)
5.  [Deepstream](./deploy/DeepStream)

## Citation

```
@article{zhang2022bytetrack,
  title={ByteTrack: Multi-Object Tracking by Associating Every Detection Box},
  author={Zhang, Yifu and Sun, Peize and Jiang, Yi and Yu, Dongdong and Weng, Fucheng and Yuan, Zehuan and Luo, Ping and Liu, Wenyu and Wang, Xinggang},
  booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
  year={2022}
}
```

## Acknowledgement

A large part of the code is borrowed from [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [FairMOT](https://github.com/ifzhang/FairMOT), [TransTrack](https://github.com/PeizeSun/TransTrack) and [JDE-Cpp](https://github.com/samylee/Towards-Realtime-MOT-Cpp). Many thanks for their wonderful works.
