#!/usr/bin/env bash
# 主机一键：yolov8n.pt -> yolov8n.onnx(9输出) -> yolov8n.rknn(fp) -> scp 到板卡
# 前置：已装好 conda deeplearning 环境 (Python 3.9.18, torch 2.4.0, CUDA 12.1)
# 用法：./host_run.sh orangepi@192.168.1.100   # 不传参数则只转模型、不传板卡
set -euo pipefail
R=$HOME/yolo-on-rk3588
MODEL=${MODEL:-yolov8n}
BOARD=${1:-}
[ -d "$R" ] || git clone https://github.com/le12377/yolo-on-rk3588.git "$R"
cd "$R"

mkdir -p models
[ -f "models/$MODEL.pt" ] || curl -fsSL \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt \
  -o "models/$MODEL.pt"

cd "$R/convert/yolov8_p-o"
PYTHONPATH=. conda run -n deeplearning python -c \
  "from ultralytics import YOLO; m=YOLO('$R/models/$MODEL.pt'); m.export(format='rknn', imgsz=640, device='cpu'); print(m.names)"
test -s "$R/models/$MODEL.onnx"

[ -d "$R/rknn-toolkit2" ] || git clone --branch v2.3.2 --depth 1 \
  https://github.com/airockchip/rknn-toolkit2.git "$R/rknn-toolkit2"
conda run -n deeplearning pip install \
  "$R/rknn-toolkit2/rknn-toolkit2/packages/x86_64/rknn_toolkit2-2.3.2-cp39-"*.whl
cd "$R/rknn_model_zoo/examples/yolov8/python"
conda run -n deeplearning python convert.py \
  "$R/models/$MODEL.onnx" rk3588 fp "$R/models/$MODEL.rknn"
test -s "$R/models/$MODEL.rknn"

if [ -n "$BOARD" ]; then
  ssh "$BOARD" "mkdir -p ~/yolo-on-rk3588/models"
  scp "$R/models/$MODEL.rknn" "$BOARD:yolo-on-rk3588/models/"
  sha256sum "$R/models/$MODEL.rknn"
  echo "板端再跑一次 sha256sum，对上即传完"
fi
echo "OK: $R/models/$MODEL.rknn"
