#!/usr/bin/env bash
# 板卡一键：装 Lite2/运行库 -> 取推理脚本 -> 后台 roscore -> xvfb 跑推理
# 前置：香橙派 RK3588, Ubuntu 20.04.6 aarch64, Python 3.8, ROS Noetic, RKNPU 驱动已装
set -euo pipefail
[ -d ~/yolo-on-rk3588 ] || git clone https://github.com/le12377/yolo-on-rk3588.git ~/yolo-on-rk3588
cd ~/yolo-on-rk3588/rknn_api
/usr/bin/python3 -m pip install --user \
  numpy==1.24.4 opencv-python==4.11.0.86 \
  rknn-toolkit-lite2/packages/*-cp38-*.whl
sudo cp rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so /usr/lib/
sudo cp rknpu2/runtime/Linux/rknn_server/aarch64/usr/bin/rknn_server /usr/bin/
sudo chmod +x /usr/bin/rknn_server
sudo ldconfig
/usr/bin/python3 -c 'import cv2, numpy, rospy; from rknnlite.api import RKNNLite; print("OK")'

[ -d ~/rknn_yolov8-ros1 ] || git clone https://github.com/zdongdong12311-a11y/rknn_yolov8-ros1.git ~/rknn_yolov8-ros1
cd ~/rknn_yolov8-ros1 && git checkout 69e6ace08d606600563c66027e5840d837aac102
cp ~/yolo-on-rk3588/models/yolov8n.rknn multi_threaded-python-v8_ros_pub/model/

source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11311
(roscore & sleep 3
 cd ~/rknn_yolov8-ros1/multi_threaded-python-v8_ros_pub
 xvfb-run -a -s '-screen 0 1920x1080x24' /usr/bin/python3 v888_basic.py)
