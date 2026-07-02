"""Smart Traffic AI — web dashboard backend (FastAPI).

Runs the YOLO + DeepSORT speed-detection pipeline in a background thread and
serves a modern web UI: MJPEG video stream, live stats, violation feed, and
challan (PDF) issuing. Reuses challan.py for fines and PDF generation.

Run:  python web_app.py   (or run_web.bat)  ->  http://127.0.0.1:8000
"""
import os
import io
import glob
import time
import threading
from collections import deque, defaultdict

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import (HTMLResponse, StreamingResponse, JSONResponse,
                               Response, FileResponse)

import challan

HERE = os.path.dirname(os.path.abspath(__file__))

# ── Pipeline constants (match the desktop app) ───────────────────────────────
ZONE_POLYGON = np.array([[209, 131], [383, 134], [840, 360], [-92, 360]], np.int32)
ZONE_WIDTH_M, ZONE_LENGTH_M = 25.0, 250.0

# Per-video default zones (points are in the 640x360 processing frame).
# points = [P1 top-left, P2 top-right, P3 bottom-right, P4 bottom-left]
ZONE_PRESETS = {
    "traffic-demo.mp4": {"points": [[360, 190], [505, 190], [635, 340], [390, 340]],
                         "width_m": 14.0, "length_m": 62.0},
    "BRT.mp4":          {"points": [[195, 150], [290, 148], [335, 322], [85, 322]],
                         "width_m": 5.0, "length_m": 8.0},
}
DEFAULT_ZONE = {"points": [[195, 150], [290, 148], [335, 322], [85, 322]],
                "width_m": 5.0, "length_m": 8.0}

WARP_SCALE, SPEED_WINDOW, VIOLATION_HITS = 12, 30, 5
SPEED_MAX_AGE = 1.0      # use the last 1.0s of positions for speed (recent motion)
SPEED_MIN_SPAN = 0.5     # wait for 0.5s of data before the first reading (no startup spike)
STALE_SECONDS, MAX_PLAUSIBLE_KMH = 2.0, 170.0
PROC_W, PROC_H = 640, 360
OUT_W, OUT_H = 960, 540
# COCO classes. Note: COCO has no rickshaw/auto-rickshaw class, so rickshaws are
# only caught when the model reads them as car / motorcycle / truck.
CLASS_NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
TARGET = [1, 2, 3, 5, 7]
DET_IMGSZ = 640          # detection resolution (640 = default, fast; higher is slower)
TRACKER_CFG = os.path.join(HERE, "botsort_stable.yaml")   # stable-ID tracker tuning


def point_in_zone(cx, cy, poly):
    return cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0


def _resolve_video(name):
    """Find a video by name in the project root or the web/ folder."""
    for base in (HERE, os.path.join(HERE, "web")):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return os.path.join(HERE, name)


def _placeholder(text):
    img = np.full((OUT_H, OUT_W, 3), 22, np.uint8)
    cv2.putText(img, text, (OUT_W // 2 - 180, OUT_H // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 120), 2)
    return cv2.imencode(".jpg", img)[1].tobytes()


class Processor:
    def __init__(self):
        # Detect GPU first (fast — no model loading yet)
        try:
            import torch
            self.cuda_available = torch.cuda.is_available()
            self.gpu_name_full = (torch.cuda.get_device_name(0)
                                  if self.cuda_available else "CPU")
        except Exception:
            self.cuda_available, self.gpu_name_full = False, "CPU"
        self.device_mode = "auto"
        self.cuda = self.cuda_available
        self.device = 0 if self.cuda else "cpu"
        self.gpu_name = self.gpu_name_full if self.cuda else "CPU"

        # Model is loaded in the background via _load_model(); None until ready
        self.model = None
        self.model_ready = False
        self.model_status = "Loading YOLO model weights…"
        self._new_sequence = True

        # Detection zone + homography
        self.zone_pts = None
        self.set_zone(DEFAULT_ZONE["points"], DEFAULT_ZONE["width_m"],
                      DEFAULT_ZONE["length_m"])

        # Speed calibration mode (live-switchable via /api/calibration)
        #   'perspective' — uses the 4-point homography (more accurate for angled cameras)
        #   'simple'      — Asif's formula: m/px = distance / pixel_length, no warp needed
        self.calib_mode = "perspective"
        self.calib_distance = 5.0
        self.calib_pixel_length = 200.0
        self.calib_mpp = self.calib_distance / self.calib_pixel_length

        # settings (live-tunable)
        self.speed_limit = 130.0
        self.conf = 0.25
        self.detect_every = 1

        # runtime state
        self.cap = None
        self.running = False
        self.paused = False
        self.thread = None
        self.lock = threading.Lock()
        self.latest = _placeholder("Load a video and press Start")
        self.challan_dir = os.path.join(HERE, "challans")
        os.makedirs(self.challan_dir, exist_ok=True)
        self.evidence_dir = os.path.join(HERE, "violations")
        os.makedirs(self.evidence_dir, exist_ok=True)
        self._reset_state()

    def _load_model(self):
        """Load YOLO + warmup in a background thread. Sets model_ready when done."""
        try:
            from ultralytics import YOLO
            model_path = os.path.join(HERE, "yolo11n.pt")
            if not os.path.exists(model_path):
                self.model_status = "Downloading YOLO model weights (first run — ~6 MB)…"
            else:
                self.model_status = "Loading YOLO model weights…"
            self.model = YOLO(model_path)
            self.model_status = "Moving model to GPU…" if self.cuda else "Setting up model…"
            if self.cuda:
                self.model.to("cuda")
            self.model_ready = True
            self.model_status = "Ready"
            self._warmup()
        except Exception as e:
            self.model_status = f"Error: {e}"
            self.model_ready = False

    def _warmup(self):
        """One predict() pass to compile CUDA kernels — much faster than track()
        because it skips tracker initialisation. Tracker starts on the first real frame."""
        try:
            dummy = np.zeros((PROC_H, PROC_W, 3), np.uint8)
            self.model.predict(dummy, classes=TARGET, conf=0.5,
                               imgsz=DET_IMGSZ, device=self.device,
                               half=self.cuda, verbose=False)
        except Exception:
            pass

    def apply_device(self, mode):
        """Switch between GPU and CPU. mode: 'auto' | 'gpu' | 'cpu'.
        Must be called while NOT processing (no thread using the model)."""
        self.device_mode = mode
        want_cuda = self.cuda_available and mode != "cpu"
        if mode == "gpu" and not self.cuda_available:
            want_cuda = False
        if want_cuda == self.cuda:
            return                                 # already on that device
        self.cuda = want_cuda
        self.device = 0 if want_cuda else "cpu"
        self.gpu_name = self.gpu_name_full if want_cuda else "CPU"
        self.model.to("cuda" if want_cuda else "cpu")
        self._new_sequence = True          # reinitialise the tracker after the switch
        self._warmup()

    def set_zone(self, points, width_m, length_m):
        """Update the detection zone (4 points in 640x360 space) and the
        real-world size, then rebuild the speed-calibration homography."""
        try:
            pts = np.array(points, dtype=np.int32)
            if pts.shape != (4, 2):
                return False
            w = max(float(width_m), 0.1) * WARP_SCALE
            h = max(float(length_m), 0.1) * WARP_SCALE
            dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            self.H = cv2.getPerspectiveTransform(pts.astype(np.float32), dst)
            self.zone_pts = pts
            self.zone_w_m = float(width_m)
            self.zone_l_m = float(length_m)
            return True
        except Exception:
            return False                       # keep the previous valid zone

    def _reset_state(self):
        self.history = defaultdict(lambda: deque(maxlen=SPEED_WINDOW))
        self.speed_ema = {}                    # per-track smoothed speed (km/h)
        self.last_seen = {}
        self.over_count = defaultdict(int)
        self.logged = set()
        self.violations = []          # list of records (newest last)
        self.viol_seq = 0
        self.throughput = deque(maxlen=80)
        self.draw_items = []
        self.frame_idx = 0
        self.fps = 0.0
        self.kpi = {"vehicles": 0, "avg_speed": 0, "violations": 0}
        self.type_counts = {"car": 0, "truck": 0, "bus": 0, "motorcycle": 0}
        self.progress = 0.0
        self.total_frames = 0

    def to_m(self, px, py):
        p = cv2.perspectiveTransform(np.array([[[float(px), float(py)]]], np.float32), self.H)[0][0]
        return p[0] / WARP_SCALE, p[1] / WARP_SCALE

    @staticmethod
    def _window_speed(h):
        """Robust speed (km/h) via least-squares velocity over the position window.
        Averages out per-frame box jitter that the perspective transform amplifies."""
        if len(h) < 6:
            return None
        ts = np.array([p[2] for p in h], dtype=np.float64)
        xs = np.array([p[0] for p in h], dtype=np.float64)
        ys = np.array([p[1] for p in h], dtype=np.float64)
        if ts[-1] - ts[0] < SPEED_MIN_SPAN:   # enough time span -> robust first reading
            return None
        tm = ts - ts.mean()
        denom = float((tm * tm).sum())
        if denom <= 1e-6:
            return None
        vx = float((tm * (xs - xs.mean())).sum()) / denom
        vy = float((tm * (ys - ys.mean())).sum()) / denom
        return float(np.hypot(vx, vy) * 3.6)

    # ── control ──────────────────────────────────────────────────────────────
    def start(self, video_path):
        if not self.model_ready:
            return False
        self.stop()
        prev_video = getattr(self, "current_video", None)
        name = os.path.basename(video_path)
        if not os.path.isabs(video_path):
            video_path = _resolve_video(video_path)    # looks in root and web/
        # Apply the per-video zone preset when switching to a new video
        if video_path != prev_video:
            preset = ZONE_PRESETS.get(name)
            if preset:
                self.set_zone(preset["points"], preset["width_m"], preset["length_m"])
        self.current_video = video_path            # remembered for device switch
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            return False
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.video_fps = fps if fps > 0 else 30
        self.total_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        self._new_sequence = True             # BoT-SORT: begin a fresh track sequence
        self._reset_state()
        self.running, self.paused = True, False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release(); self.cap = None
        self.latest = _placeholder("Stopped")

    def _loop(self):
        interval = 1.0 / getattr(self, "video_fps", 30)
        last = time.perf_counter()
        ema = None
        while self.running:
            if self.paused:
                time.sleep(0.05); continue
            now = time.perf_counter()
            dt_wall = now - last
            if dt_wall < interval:
                time.sleep(max(0, interval - dt_wall)); continue
            inst = 1.0 / max(dt_wall, 1e-3)
            ema = inst if ema is None else 0.9 * ema + 0.1 * inst
            self.fps = ema
            last = now

            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # loop the video
                ok, frame = self.cap.read()
                if not ok:
                    self.running = False
                    self.latest = _placeholder("Video error")
                    break
            frame = cv2.resize(frame, (PROC_W, PROC_H))
            msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            vtime = msec / 1000.0 if msec > 0 else time.time()
            self._process(frame, vtime)

    def _process(self, frame, vtime):
        zone = self.zone_pts
        # Detect + track on the CLEAN frame FIRST. Drawing the green zone tint
        # before detection would hide vehicles inside the zone from YOLO.
        self.frame_idx += 1
        if self.frame_idx % self.detect_every == 0:
            results = self.model.track(
                frame, persist=not self._new_sequence, classes=TARGET,
                conf=self.conf, imgsz=DET_IMGSZ, tracker=TRACKER_CFG,
                device=self.device, half=self.cuda, verbose=False)
            self._new_sequence = False

            in_zone_n, ssum, sn = 0, 0.0, 0
            tcounts = defaultdict(int)
            self.draw_items = []
            r0 = results[0]
            boxes = r0.boxes if (r0.boxes is not None and r0.boxes.id is not None) else []
            for box in boxes:
                tid = int(box.id[0])
                l, t, r, b = map(int, box.xyxy[0])
                gx, gy = (l + r) // 2, b
                self.last_seen[tid] = time.perf_counter()
                inz = point_in_zone(gx, gy, self.zone_pts)
                vtype = CLASS_NAMES.get(int(box.cls[0]), "vehicle")
                speed = 0.0
                if inz:
                    in_zone_n += 1; tcounts[vtype] += 1
                    if self.calib_mode == "simple":
                        # Asif's formula: scale raw pixels to metres, reuse same speed math
                        mx, my = gx * self.calib_mpp, gy * self.calib_mpp
                    else:
                        mx, my = self.to_m(gx, gy)
                    h = self.history[tid]; h.append((mx, my, vtime))
                    while len(h) > 2 and vtime - h[0][2] > SPEED_MAX_AGE:
                        h.popleft()                    # keep only recent, contiguous motion
                    raw = self._window_speed(h)        # robust least-squares velocity
                    if raw is not None:
                        prev = self.speed_ema.get(tid)
                        ok = raw <= MAX_PLAUSIBLE_KMH
                        if prev is not None and raw > prev * 1.4 + 12:
                            ok = False                # reject sudden upward spikes
                        if ok:                        # heavy EMA to kill flicker
                            self.speed_ema[tid] = (raw if prev is None
                                                   else 0.22 * raw + 0.78 * prev)
                    speed = self.speed_ema.get(tid, 0.0)
                    if speed > 0:
                        ssum += speed; sn += 1
                else:
                    # Keep the history/speed on a brief dip out of the zone — the
                    # stale-prune (2s) and max-age window clean up truly-gone vehicles.
                    self.over_count[tid] = 0

                if not inz:
                    color = (130, 130, 130)
                elif speed > self.speed_limit:
                    color = (80, 80, 255)
                    self.over_count[tid] += 1
                    if self.over_count[tid] >= VIOLATION_HITS and tid not in self.logged:
                        crop = frame[max(t, 0):b, max(l, 0):r].copy()
                        self._log_violation(tid, speed, vtype, crop)
                        self.logged.add(tid)
                else:
                    color = (90, 220, 90); self.over_count[tid] = 0
                tag = f"{vtype} #{tid}" + (f"  {speed:.0f}km/h" if (inz and speed > 0) else "")
                self.draw_items.append((l, t, r, b, color, tag))

            for tid in [k for k, v in self.last_seen.items()
                        if time.perf_counter() - v > STALE_SECONDS]:
                self.last_seen.pop(tid, None); self.history.pop(tid, None)
                self.over_count.pop(tid, None); self.speed_ema.pop(tid, None)
            self.throughput.append(int(in_zone_n))
            self.kpi = {"vehicles": int(in_zone_n),
                        "avg_speed": int(round(float(ssum) / sn)) if sn else 0,
                        "violations": len(self.logged)}
            self.type_counts = {c: tcounts.get(c, 0) for c in
                                ("car", "truck", "bus", "motorcycle")}

        # Now draw the green zone overlay + corner dots (display only)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [zone], (40, 110, 30))
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        cv2.polylines(frame, [zone], True, (0, 220, 90), 2)
        for pt in zone:
            cv2.circle(frame, tuple(int(v) for v in pt), 5, (0, 255, 255), -1)

        for (l, t, r, b, color, tag) in self.draw_items:
            cv2.rectangle(frame, (l, t), (r, b), color, 2)
            cv2.rectangle(frame, (l, t - 18), (l + 9 * len(tag), t), color, -1)
            cv2.putText(frame, tag, (l + 2, t - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 1)

        if self.total_frames:
            self.progress = self.cap.get(cv2.CAP_PROP_POS_FRAMES) / self.total_frames
        else:                                    # some clips report no frame count
            self.progress = self.cap.get(cv2.CAP_PROP_POS_AVI_RATIO) or 0.0
        disp = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        jpg = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self.lock:
            self.latest = jpg

    def _log_violation(self, tid, speed, vtype, crop):
        self.viol_seq += 1
        vt = time.strftime("%Y-%m-%d %H:%M:%S")
        snap = os.path.join(self.evidence_dir,
                            f"{time.strftime('%Y%m%d_%H%M%S')}_id{tid}_{speed:.0f}kmh.jpg")
        if crop is not None and crop.size:
            cv2.imwrite(snap, crop)
            jpg = cv2.imencode(".jpg", crop)[1].tobytes()
        else:
            jpg = b""
        self.violations.append({
            "id": self.viol_seq, "track_id": tid, "speed": round(float(speed), 1),
            "vehicle_type": vtype, "time": vt,
            "fine": int(challan.calculate_fine(speed, self.speed_limit, vtype)),
            "snapshot_path": snap, "jpeg": jpg, "issued": False, "challan_id": None,
        })
        if len(self.violations) > 80:          # keep memory bounded when looping
            self.violations = self.violations[-80:]

    def issue(self, vid, plate, location, officer):
        rec = next((v for v in self.violations if v["id"] == vid), None)
        if not rec:
            return None
        cid = challan.make_challan_id(vid)
        record = {"challan_id": cid, "plate": plate, "vehicle_type": rec["vehicle_type"],
                  "speed": rec["speed"], "limit": self.speed_limit, "fine": rec["fine"],
                  "location": location, "officer": officer,
                  "violation_time": rec["time"], "snapshot_path": rec["snapshot_path"]}
        pdf = challan.generate_challan_pdf(record, self.challan_dir)
        import csv
        cpath = os.path.join(self.challan_dir, "challans.csv")
        newfile = not os.path.exists(cpath)
        with open(cpath, "a", newline="") as f:
            w = csv.writer(f)
            if newfile:
                w.writerow(["challan_id", "plate", "vehicle_type", "speed_kmh",
                            "limit", "fine", "location", "officer", "violation_time", "pdf_path"])
            w.writerow([cid, plate, rec["vehicle_type"], rec["speed"], self.speed_limit,
                        rec["fine"], location, officer, rec["time"], pdf])
        rec["issued"] = True; rec["challan_id"] = cid
        return {"challan_id": cid, "pdf": pdf, "fine": rec["fine"]}

    def get_jpeg(self):
        with self.lock:
            return self.latest


app = FastAPI(title="Smart Traffic AI")
proc = None
CHALLAN_DIR = os.path.join(HERE, "challans")
os.makedirs(CHALLAN_DIR, exist_ok=True)


@app.on_event("startup")
def _startup():
    def _build():
        global proc
        p = Processor()   # instant — just state setup, no model yet
        proc = p          # dashboard is live immediately
        p._load_model()   # YOLO download + GPU init + warmup in background
    threading.Thread(target=_build, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(HERE, "web", "index.html"), encoding="utf-8") as f:
        return HTMLResponse(content=f.read(),
                            headers={"Cache-Control": "no-store"})


@app.get("/video_feed")
def video_feed():
    def gen():
        while True:
            jpg = proc.get_jpeg() if proc else _placeholder("Initializing...")
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            time.sleep(0.033)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/frame")
def frame():
    jpg = proc.get_jpeg() if proc else _placeholder("Initializing AI model...")
    return Response(jpg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/stats")
def stats():
    if proc is None:
        return {"model_ready": False, "model_status": "Starting server…",
                "running": False, "paused": False,
                "device": "loading...", "cuda": False, "cuda_available": False,
                "device_mode": "auto", "fps": 0,
                "kpi": {"vehicles": 0, "avg_speed": 0, "violations": 0},
                "type_counts": {"car": 0, "truck": 0, "bus": 0, "motorcycle": 0},
                "throughput": [], "progress": 0, "speed_limit": 130,
                "confidence": 0.25, "detect_every": 1,
                "zone": {"points": DEFAULT_ZONE["points"],
                         "width_m": DEFAULT_ZONE["width_m"],
                         "length_m": DEFAULT_ZONE["length_m"]},
                "calibration": {"mode": "perspective", "distance": 5.0,
                                "pixel_length": 200.0, "mpp": 0.025}}
    return {
        "model_ready": proc.model_ready,
        "model_status": proc.model_status,
        "zone": {"points": proc.zone_pts.tolist(),
                 "width_m": proc.zone_w_m, "length_m": proc.zone_l_m},
        "running": proc.running, "paused": proc.paused,
        "device": proc.gpu_name, "cuda": proc.cuda,
        "cuda_available": proc.cuda_available, "device_mode": proc.device_mode,
        "fps": round(proc.fps, 1),
        "kpi": proc.kpi, "type_counts": proc.type_counts,
        "throughput": list(proc.throughput), "progress": round(proc.progress, 3),
        "speed_limit": proc.speed_limit, "confidence": proc.conf,
        "detect_every": proc.detect_every,
        "calibration": {"mode": proc.calib_mode,
                        "distance": proc.calib_distance,
                        "pixel_length": proc.calib_pixel_length,
                        "mpp": round(proc.calib_mpp, 6)},
    }


@app.get("/api/violations")
def violations():
    if proc is None:
        return []
    return [{k: v[k] for k in ("id", "speed", "vehicle_type", "time", "fine",
                               "issued", "challan_id")} for v in reversed(proc.violations)]


@app.get("/api/violation_img/{vid}")
def violation_img(vid: int):
    rec = next((v for v in proc.violations if v["id"] == vid), None) if proc else None
    if not rec or not rec["jpeg"]:
        return Response(status_code=404)
    return Response(rec["jpeg"], media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


@app.get("/api/videos")
def videos():
    vids = set(os.path.basename(p) for p in glob.glob(os.path.join(HERE, "*.mp4")))
    vids |= set(os.path.basename(p) for p in glob.glob(os.path.join(HERE, "web", "*.mp4")))
    return sorted(vids)


@app.post("/api/start")
async def start(req: Request):
    if proc is None or not proc.model_ready:
        return {"ok": False, "error": "model still loading"}
    d = await req.json()
    proc.speed_limit = float(d.get("speed_limit", proc.speed_limit))
    proc.conf = float(d.get("confidence", proc.conf))
    proc.detect_every = int(d.get("detect_every", proc.detect_every))
    ok = proc.start(d.get("video", "traffic-demo.mp4"))
    return {"ok": ok}


@app.post("/api/pause")
def pause():
    if proc is None:
        return {"paused": False}
    proc.paused = not proc.paused
    return {"paused": proc.paused}


@app.post("/api/stop")
def stop():
    if proc:
        proc.stop()
    return {"ok": True}


@app.post("/api/device")
async def set_device(req: Request):
    if proc is None:
        return {"ok": False, "error": "model loading"}
    d = await req.json()
    mode = d.get("mode", "auto")                 # 'auto' | 'gpu' | 'cpu'
    was_running = proc.running
    video = getattr(proc, "current_video", None)
    if was_running:
        proc.stop()
    proc.apply_device(mode)                       # moves model + tracker, warms up
    if was_running and video:
        proc.start(video)                         # resume on the new device
    return {"ok": True, "cuda": proc.cuda, "device": proc.gpu_name,
            "device_mode": proc.device_mode}


@app.post("/api/zone")
async def set_zone(req: Request):
    if proc is None:
        return {"ok": False, "error": "model loading"}
    d = await req.json()
    ok = proc.set_zone(d["points"], d.get("width_m", proc.zone_w_m),
                       d.get("length_m", proc.zone_l_m))
    return {"ok": ok, "points": proc.zone_pts.tolist(),
            "width_m": proc.zone_w_m, "length_m": proc.zone_l_m}


@app.post("/api/calibration")
async def set_calibration(req: Request):
    """Switch between speed-calibration methods.
    mode='perspective' (default) uses the 4-point homography.
    mode='simple' uses Asif's formula: m/px = distance / pixel_length."""
    if proc is None:
        return {"ok": False, "error": "model loading"}
    d = await req.json()
    mode = d.get("mode", proc.calib_mode)
    if mode not in ("perspective", "simple"):
        return {"ok": False, "error": "mode must be 'perspective' or 'simple'"}
    proc.calib_mode = mode
    if "distance" in d:
        dist = float(d["distance"])
        if dist <= 0:
            return {"ok": False, "error": "distance must be positive"}
        proc.calib_distance = dist
    if "pixel_length" in d:
        px = float(d["pixel_length"])
        if px <= 0:
            return {"ok": False, "error": "pixel_length must be positive"}
        proc.calib_pixel_length = px
    proc.calib_mpp = proc.calib_distance / proc.calib_pixel_length
    return {"ok": True, "mode": proc.calib_mode, "distance": proc.calib_distance,
            "pixel_length": proc.calib_pixel_length, "mpp": round(proc.calib_mpp, 6)}


@app.post("/api/zone_reset")
def zone_reset():
    """Restore the current video's default zone (or the app default)."""
    if proc is None:
        return {"ok": False}
    name = os.path.basename(getattr(proc, "current_video", "") or "")
    preset = ZONE_PRESETS.get(name, DEFAULT_ZONE)
    proc.set_zone(preset["points"], preset["width_m"], preset["length_m"])
    return {"ok": True, "points": proc.zone_pts.tolist(),
            "width_m": proc.zone_w_m, "length_m": proc.zone_l_m}


@app.post("/api/settings")
async def settings(req: Request):
    if proc is None:
        return {"ok": False}
    d = await req.json()
    if "speed_limit" in d: proc.speed_limit = float(d["speed_limit"])
    if "confidence" in d: proc.conf = float(d["confidence"])
    if "detect_every" in d: proc.detect_every = int(d["detect_every"])
    return {"ok": True}


@app.post("/api/challan")
async def issue_challan(req: Request):
    if proc is None:
        return JSONResponse({"error": "model loading"}, status_code=503)
    d = await req.json()
    r = proc.issue(int(d["violation_id"]), d.get("plate", "").strip(),
                   d.get("location", "Zone A - Main Highway"),
                   d.get("officer", "Officer #A-102"))
    return JSONResponse(r or {"error": "not found"}, status_code=200 if r else 404)


@app.get("/api/challans")
def challans():
    import csv
    cpath = os.path.join(CHALLAN_DIR, "challans.csv")
    rows = []
    if os.path.exists(cpath):
        with open(cpath, newline="") as f:
            rd = csv.reader(f); next(rd, None)
            rows = [r for r in rd if r]
    total = sum(int(float(r[5])) for r in rows if len(r) > 5 and r[5])
    items = [{"challan_id": r[0], "plate": r[1], "vehicle": r[2],
              "speed": r[3], "fine": r[5]} for r in reversed(rows)]
    return {"count": len(rows), "total_fine": total, "items": items,
            "currency": challan.CURRENCY}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
