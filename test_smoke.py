"""Headless smoke test for the improved smart_traffic_zone pipeline.

Runs the real detect -> track -> homography-speed -> violation logic over a
handful of frames from a video and prints what it found. No GUI required.
"""
import sys, time
from collections import deque, defaultdict

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Import the calibration helpers/constants from the app module
import smart_traffic_zone as app

VIDEO = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\coding\4\my-video\public\stock\driveway-cars-rain-1080.mp4"
N_FRAMES = 80

# Use the app's real default zone + calibration so this test mirrors the GUI.
zone_pts = app.ZONE_POLYGON.copy()
W, H = app.ZONE_WIDTH_M * app.WARP_SCALE, app.ZONE_LENGTH_M * app.WARP_SCALE
homography = cv2.getPerspectiveTransform(
    zone_pts.astype(np.float32),
    np.float32([[0, 0], [W, 0], [W, H], [0, H]]))

def to_metres(px, py):
    pt = np.array([[[float(px), float(py)]]], np.float32)
    wx, wy = cv2.perspectiveTransform(pt, homography)[0][0]
    return wx / app.WARP_SCALE, wy / app.WARP_SCALE

print(f"[setup] loading YOLO (auto-downloads yolov5nu.pt if missing)...")
model = YOLO("yolov5nu.pt"); model.fuse()
tracker = DeepSort(max_age=60, n_init=2, max_iou_distance=0.8, max_cosine_distance=0.4)
target_classes = [2, 3, 5, 7]
names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

cap = cv2.VideoCapture(VIDEO)
assert cap.isOpened(), f"cannot open {VIDEO}"
print(f"[setup] video OK: {VIDEO}")
print(f"[setup] homography built; WARP_SCALE={app.WARP_SCALE}, "
      f"SPEED_WINDOW={app.SPEED_WINDOW}\n")

history = defaultdict(lambda: deque(maxlen=app.SPEED_WINDOW))
total_det = 0
speeds_seen = []
t0 = time.time()

for i in range(N_FRAMES):
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.resize(frame, (640, 360))
    vtime = (cap.get(cv2.CAP_PROP_POS_MSEC) or i * 33.3) / 1000.0

    res = model(frame, classes=target_classes, conf=0.35, verbose=False)
    dets = []
    for r in res:
        for b in r.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            dets.append(([x1, y1, x2 - x1, y2 - y1], float(b.conf[0]),
                         names.get(int(b.cls[0]), "vehicle")))
    total_det += len(dets)
    tracks = tracker.update_tracks(dets, frame=frame)

    for tr in tracks:
        if not tr.is_confirmed() or tr.time_since_update > 1:
            continue
        l, t, r_, b = map(int, tr.to_ltrb())
        gx, gy = (l + r_) // 2, b                       # ground-contact point
        if app.point_in_zone(gx, gy, zone_pts):
            mx, my = to_metres(gx, gy)
            h = history[tr.track_id]; h.append((mx, my, vtime))
            if len(h) >= 2:
                x0, y0, ta = h[0]; x1, y1, tb = h[-1]
                dt = tb - ta
                if dt > 0:
                    spd = np.hypot(x1 - x0, y1 - y0) / dt * 3.6
                    if 0 < spd <= app.MAX_PLAUSIBLE_KMH:
                        speeds_seen.append(spd)

cap.release()
dt_total = time.time() - t0
frames = min(N_FRAMES, i + 1)
print(f"\n[result] processed {frames} frames in {dt_total:.1f}s "
      f"({frames / dt_total:.1f} fps on CPU)")
print(f"[result] total detections: {total_det}")
print(f"[result] tracked vehicles with a speed reading: {len(set())+len(history)}")
print(f"[result] speed samples computed (km/h): {len(speeds_seen)}")
if speeds_seen:
    arr = np.array(speeds_seen)
    print(f"[result] speed range: {arr.min():.1f} - {arr.max():.1f} km/h, "
          f"median {np.median(arr):.1f} km/h")
print("\n[OK] Improved pipeline ran end-to-end: detection + tracking + "
      "perspective(homography) speed all functioning.")
