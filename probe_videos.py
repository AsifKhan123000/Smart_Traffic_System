"""Scan candidate videos and report vehicle-detection counts to pick a demo clip."""
import glob, os
import cv2
from ultralytics import YOLO

model = YOLO("yolov5nu.pt"); model.fuse()
classes = [2, 3, 5, 7]

vids = glob.glob(r"C:\coding\4\my-video\public\stock\*.mp4") + \
       glob.glob(r"C:\coding\4\my-video\out\*.mp4")

rows = []
for v in vids:
    cap = cv2.VideoCapture(v)
    if not cap.isOpened():
        continue
    det = 0
    for _ in range(40):                      # sample first 40 frames
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 360))
        res = model(frame, classes=classes, conf=0.30, verbose=False)
        det += sum(len(r.boxes) for r in res)
    cap.release()
    rows.append((det, os.path.basename(v)))

rows.sort(reverse=True)
print("\n=== vehicle detections in first 40 frames (desc) ===")
for det, name in rows[:12]:
    print(f"{det:5d}  {name}")
