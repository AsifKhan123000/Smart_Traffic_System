"""FPS benchmark for the Smart Traffic AI pipeline.

Reports the device in use and measures:
  1. Detection-only FPS (YOLO inference)
  2. Full-pipeline FPS (detection + DeepSORT tracking)

Run:  python benchmark_fps.py [video_path] [frames]
"""
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "traffic-demo.mp4")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
WARMUP = 12
PROC = (640, 360)
CLASSES = [2, 3, 5, 7]

cuda = torch.cuda.is_available()
device = 0 if cuda else "cpu"
name = torch.cuda.get_device_name(0) if cuda else "CPU"

print("=" * 56)
print(f" Device          : {name}")
print(f" torch           : {torch.__version__}")
print(f" CUDA available  : {cuda}  (FP16={'on' if cuda else 'off'})")
print("=" * 56)

model = YOLO("yolov5nu.pt"); model.fuse()
if cuda:
    model.to("cuda")
tracker = DeepSort(max_age=60, n_init=2, max_iou_distance=0.8,
                   max_cosine_distance=0.4, embedder_gpu=cuda)

cap = cv2.VideoCapture(VIDEO)
assert cap.isOpened(), f"cannot open {VIDEO}"


def read_frame():
    ok, f = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, f = cap.read()
    return cv2.resize(f, PROC)


def infer(frame):
    return model(frame, classes=CLASSES, conf=0.35, device=device,
                 half=cuda, verbose=False)

# Warm-up (first GPU calls compile kernels / autotune cudnn)
for _ in range(WARMUP):
    infer(read_frame())
if cuda:
    torch.cuda.synchronize()

# 1) Detection-only
t0 = time.perf_counter()
for _ in range(N):
    infer(read_frame())
if cuda:
    torch.cuda.synchronize()
det_fps = N / (time.perf_counter() - t0)

# 2) Full pipeline (detection + tracking)
t0 = time.perf_counter()
for _ in range(N):
    frame = read_frame()
    res = infer(frame)
    dets = []
    for r in res:
        for b in r.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            dets.append(([x1, y1, x2 - x1, y2 - y1], float(b.conf[0]), "v"))
    tracker.update_tracks(dets, frame=frame)
if cuda:
    torch.cuda.synchronize()
full_fps = N / (time.perf_counter() - t0)

cap.release()
print(f"\n Detection-only FPS   : {det_fps:6.1f}")
print(f" Full-pipeline FPS    : {full_fps:6.1f}   ({N} frames)")
print("\n Note: the app throttles playback to the video's native FPS, so the")
print(" pipeline FPS above is the *headroom* — higher = smoother, no stutter.")
