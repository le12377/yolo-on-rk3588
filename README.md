# YOLO on RK3588

从训练好的 `.pt` 到香橙派 RK3588 NPU 实时推理并发布至 ROS1 的完整部署仓库：内置主机训练/导出源码、板端 `rknn-toolkit-lite2`、`librknnrt.so`、`rknn_server` 及 Model Zoo，克隆即可走完全流程。

> **测试平台**：主机 Ubuntu 20.04.6 x86_64（RTX 4070 / CUDA 12.1 / Python 3.9.18）· 板卡 Orange Pi 5 Max（RK3588 / Ubuntu 20.04.6 aarch64 / Python 3.8 / ROS1 Noetic）· RKNN-Toolkit2 & Lite2 2.3.2
>
> **验证状态**：主机已跑通 YOLOv8n（PT → 640×640 / 9 输出 ONNX → RK3588 FP RKNN），板端已部署并启动 `v888_basic.py` 验证。零基础大白话 8 条命令版见 [新手复现指南.md](新手复现指南.md)。

---

## 部署流程

```mermaid
flowchart LR
    A["① 主机环境<br/>Conda py3.9 + Torch 2.4"] --> B["② 训练 / 下载<br/>yolov8n.pt"]
    B --> C["③ PT → ONNX<br/>convert/yolov8_p-o (9 输出)"]
    C --> D["④ ONNX → RKNN<br/>Toolkit2 2.3.2 (rk3588 fp)"]
    D -->|"scp .rknn"| E["⑤ 板卡运行库<br/>Lite2 + librknnrt.so + rknn_server"]
    E --> F["⑥ 板卡 ROS1 推理<br/>v888_basic.py → /cls_ids /scores"]
    C -.->|"可选 ⑦"| G["YOLO-RKNN9-Export<br/>自定义 3 / 6 / 9 输出"]
```

---

## 环境与仓库结构

| 端 | 关键版本 |
|---|---|
| **主机（训练 & 转换）** | Ubuntu 20.04.6 x86_64 · Conda `deeplearning` (Python 3.9.18) · PyTorch 2.4.0 / CUDA 12.1 · Ultralytics 8.4.120 · RKNN-Toolkit2 2.3.2 · ONNX 1.17.0 · NumPy 1.26.4 |
| **板卡（NPU 推理）** | Orange Pi 5 Max (RK3588) · Ubuntu 20.04.6 aarch64 · 系统 `/usr/bin/python3` (3.8) · ROS1 Noetic · RKNN-Toolkit-Lite2 / Runtime 2.3.2 |

| 路径 | 说明 |
|---|---|
| `scripts/host_run.sh` | 主机一键脚本：下载/读取 `.pt` → 导出 ONNX → 转 RKNN → `scp` 传板卡 |
| `scripts/board_run.sh` | 板卡一键脚本：装 Lite2 与运行库 → 拉推理代码 → 启动 `roscore` + 推理 |
| `新手复现指南.md` | 零基础 8 条命令版复现说明 |
| `requirements-vision.txt` | 主机视觉与导出依赖 |
| `train/` | 主机训练源码：`ultralytics/`（含 `train.py`、`data.yaml`）与 `yolov5/` |
| `convert/` | RKNN 友好导出源码（含 YOLOv5 / v7 / v8 / v10 / v11） |
| `rknn_model_zoo/` | 修改版 Model Zoo 源码（ONNX → RKNN 转换脚本） |
| `rknn_api/` | 板端 `rknn-toolkit-lite2` wheel、`librknnrt.so`、`rknn_server` |
| `YOLO-RKNN9-Export/` | 可选工具：将 YOLO 导出为 3 / 6 / 9 输出结构的 ONNX / RKNN |

> 本仓收录完整 `rknn_api`（约 0.56 GiB）与 `rknn_model_zoo`（约 0.62 GiB），不含权重文件，首次克隆请预留约 1.2 GiB 空间。以下示例默认仓库路径为 `VISION_ROOT=$HOME/yolo-on-rk3588`。

---

## 快速上手（一键脚本）

已装好主机 Conda 环境（见步骤 1）且板卡已装好 ROS Noetic 与 RKNPU 驱动时，可直接用一键脚本：

```bash
# 1. 主机：转模型并传到板卡（不传参数则只转模型，可用 MODEL=best 换自训权重）
./scripts/host_run.sh <board_user>@<board_ip>

# 2. 板卡：装 Lite2 运行库并启动 roscore + 无头推理
./scripts/board_run.sh
```

需要逐步操作、排查问题或使用自定义数据集时，按下面七步执行。

---

## 分步复现

### 1. 主机：安装 Miniconda 与 PyTorch 环境

```bash
sudo apt update && sudo apt install -y \
  git curl ca-certificates bzip2 build-essential python3-pip openssh-client libgl1 libglib2.0-0

curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-py39_24.7.1-0-Linux-x86_64.sh -o /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda init bash

conda create -y -n deeplearning python=3.9.18
conda activate deeplearning
python -m pip install torch==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/cu121

# 检查驱动与 PyTorch（后续 CPU 导出不强依赖 GPU）
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

### 2. 主机：克隆仓库并准备模型

首次建议直接用官方 80 类 `yolov8n.pt` 跑通全链路，再替换自训模型：

```bash
export VISION_ROOT="$HOME/yolo-on-rk3588"
git clone https://github.com/le12377/yolo-on-rk3588.git "$VISION_ROOT"
cd "$VISION_ROOT"
python -m pip install -r requirements-vision.txt -e ./train/ultralytics

mkdir -p models
curl -fsSL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt \
  -o models/yolov8n.pt
```

- **训练自用模型**：修改 [train/ultralytics/data.yaml](train/ultralytics/data.yaml) 与 [train/ultralytics/train.py](train/ultralytics/train.py)（默认 YOLOv8、640 输入、200 epochs、SGD）后运行 `python train.py`，把产出的 `best.pt` 放入 `models/` 即可；另保留 `train/yolov5/` 及辅助脚本（`detect_ocr.py` 需另装 PaddleOCR）。

### 3. 主机：PT → ONNX（RKNN 友好 9 输出）

```bash
cd "$VISION_ROOT/convert/yolov8_p-o"
PYTHONPATH=. python -c "
import os
from ultralytics import YOLO
m = YOLO(os.path.join(os.environ['VISION_ROOT'], 'models/yolov8n.pt'))
m.export(format='rknn', imgsz=640, device='cpu')
print('模型类别顺序:', m.names)
"
```

- 此处 `format='rknn'` 实际导出的是 RKNN 友好 9 输出结构的 `models/yolov8n.onnx`（输入仍为 RGB 三通道）。

### 4. 主机：ONNX → RKNN 并传至板卡

```bash
cd "$VISION_ROOT"
git clone --branch v2.3.2 --depth 1 https://github.com/airockchip/rknn-toolkit2.git
python -m pip install rknn-toolkit2/rknn-toolkit2/packages/x86_64/rknn_toolkit2-2.3.2-cp39-*.whl

cd "$VISION_ROOT/rknn_model_zoo/examples/yolov8/python"
python convert.py "$VISION_ROOT/models/yolov8n.onnx" rk3588 fp "$VISION_ROOT/models/yolov8n.rknn"
test -s "$VISION_ROOT/models/yolov8n.rknn"
```

- 首次用非量化 `fp` 无需校准集；如需 INT8 量化，自备校准图像列表并将 `fp` 改为 `i8`（同步更新 `DATASET_PATH`）。
- 完成板卡步骤 5 后，将 `.rknn` 传到板卡并两端比对 `sha256sum`：

```bash
read -rp '板卡用户@IP（如 orangepi@192.168.1.100）: ' BOARD
ssh "$BOARD" 'mkdir -p ~/yolo-on-rk3588/models'
scp "$VISION_ROOT/models/yolov8n.rknn" "$BOARD:yolo-on-rk3588/models/"
sha256sum "$VISION_ROOT/models/yolov8n.rknn"
```

### 5. 板卡：安装 Lite2 与 NPU 运行库

板卡需先具备带匹配 RKNPU 内核驱动的 Ubuntu 20.04.6、ROS1 Noetic 与 `python3-pip`（无显示器时另装 `xvfb`、`xauth`）。以下命令**全部使用系统 `/usr/bin/python3`（3.8）**，不要与主机 `cp39` / `x86_64` 混装：

```bash
export VISION_ROOT="$HOME/yolo-on-rk3588"
git clone https://github.com/le12377/yolo-on-rk3588.git "$VISION_ROOT"
mkdir -p "$VISION_ROOT/models"

cd "$VISION_ROOT/rknn_api"
/usr/bin/python3 -m pip install --user numpy==1.24.4 opencv-python==4.11.0.86
PY_TAG=$(/usr/bin/python3 -c 'import sys; print("cp%d%d" % sys.version_info[:2])')
/usr/bin/python3 -m pip install --user rknn-toolkit-lite2/packages/*-"${PY_TAG}"-*.whl

sudo cp rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so /usr/lib/librknnrt.so
sudo cp rknpu2/runtime/Linux/rknn_server/aarch64/usr/bin/rknn_server /usr/bin/rknn_server
sudo chmod +x /usr/bin/rknn_server && sudo ldconfig

/usr/bin/python3 -c 'import cv2, numpy, rospy; from rknnlite.api import RKNNLite; print("依赖导入 OK")'
```

### 6. 板卡：启动 ROS1 并运行三线程推理

拉取已验证版本的推理脚本并放入模型：

```bash
git clone https://github.com/zdongdong12311-a11y/rknn_yolov8-ros1.git "$HOME/rknn_yolov8-ros1"
cd "$HOME/rknn_yolov8-ros1" && git checkout 69e6ace08d606600563c66027e5840d837aac102
mkdir -p multi_threaded-python-v8_ros_pub/model
cp "$HOME/yolo-on-rk3588/models/yolov8n.rknn" multi_threaded-python-v8_ros_pub/model/
```

分别在板卡两个终端运行：

```bash
# 终端 A：启动 ROS Master
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11311
roscore
```

```bash
# 终端 B：启动推理（有桌面弹窗）
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11311
cd "$HOME/rknn_yolov8-ros1/multi_threaded-python-v8_ros_pub"
/usr/bin/python3 v888_basic.py

# 无显示器（仅 SSH）改用虚拟帧缓冲：
xvfb-run -a -s '-screen 0 1920x1080x24' /usr/bin/python3 v888_basic.py
```

启动成功会打印三个 `[Worker-*] init OK`。另开终端检查检测结果（识别到目标后生成参数）：

```bash
source /opt/ros/noetic/setup.bash
rosnode list && rosparam get /cls_ids && rosparam get /scores
```

- 换自训模型时同步修改 `v888_basic.py` 中的 `MODEL_PATH`、`IMG_SIZE`、`CLASSES`（严格按训练类别顺序）及摄像头索引 `cv2.VideoCapture(0)`；该后处理适配 YOLOv8 DFL 6/9 输出，不适用于 YOLOv5 的 3 输出。

### 7. 可选：自定义 3 / 6 / 9 输出结构

[YOLO-RKNN9-Export](YOLO-RKNN9-Export) 支持直接将 `.pt` 或 `.onnx` 导出为 3（YOLOv5 风格）/ 6 / 9 输出结构（默认直接转 RKNN，加 `--onnx-only` 仅生成 ONNX）：

```bash
cd "$VISION_ROOT/YOLO-RKNN9-Export"
python -m pip install -r requirements.txt
cd src/yolo26_rknn9
python3 export.py "$VISION_ROOT/models/yolov8n.onnx" 6 --onnx-only
python3 export.py "$VISION_ROOT/models/yolov8n.onnx" 9 --onnx-only
```

---

## 来源与许可证

本仓第三方组件均保留原有许可证，使用或再分发前请查阅各自目录下的 `LICENSE`：

| 目录 / 组件 | 来源 | 许可证 |
|---|---|---|
| `train/ultralytics`、`train/yolov5`、`convert/yolov8_p-o`、`convert/yolov10`、`convert/yolov11_p-o` | Ultralytics 系源码（含 Rockchip 优化版） | AGPL-3.0 |
| `convert/yolov5`、`convert/yolov7` | YOLOv5 / YOLOv7 Rockchip 优化版 | GPL-3.0 |
| `rknn_model_zoo` | [airockchip/rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) | Apache-2.0 |
| `rknn_api` | Rockchip RKNPU2 / RKNN-Toolkit-Lite2 | Rockchip 版权声明 |
| 第 6 步推理脚本（外部仓库） | [zdongdong12311-a11y/rknn_yolov8-ros1](https://github.com/zdongdong12311-a11y/rknn_yolov8-ros1) | 原仓库未声明 |

## 相关项目

- [yolo-distance](https://github.com/le12377/yolo-distance)：基于 YOLO 二维检测框的单目测距与 ROS TF 三维世界坐标转换
- [mid360l-uav-2d-nav](https://github.com/le12377/mid360l-uav-2d-nav)：Livox Mid-360L + FAST-LIO2 + Cartographer 2D + move_base + PX4 室内自主导航（含 RK3588 机载视觉）
