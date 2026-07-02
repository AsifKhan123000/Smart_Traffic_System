import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pkg_resources")

import os
import csv
import time
from collections import deque, defaultdict

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from ultralytics import YOLO
from PIL import Image, ImageTk
from deep_sort_realtime.deepsort_tracker import DeepSort


# ─────────────────────────────────────────────────────────────────────────────
#  SPEED-ESTIMATION ZONE  (coordinates for the 640×360 processed frame).
#  P1..P4 are the four corners of a *road-plane rectangle*. Their real-world
#  size is given by ZONE_WIDTH_M (across the road) and ZONE_LENGTH_M (along it).
#  A homography maps these pixels to a flat top-down view, so speed is measured
#  in true metres regardless of camera perspective.
# ─────────────────────────────────────────────────────────────────────────────
# Defaults calibrated for the bundled traffic-demo.mp4 (overhead autobahn clip,
# resized to 640×360). Bottom corners sit just off-frame on purpose — they keep
# the homography accurate even though the road fills the frame edge. Edit these
# in the GUI's Zone panel for a different camera.
ZONE_POLYGON = np.array([
    [209, 131],   # P1 – top-left   (far end of road segment)
    [383, 134],   # P2 – top-right
    [840, 360],   # P3 – bottom-right (near end, off-frame edge)
    [-92, 360],   # P4 – bottom-left
], dtype=np.int32)

ZONE_WIDTH_M  = 25.0    # real width  of the zone across the road  (P1→P2)
ZONE_LENGTH_M = 250.0   # real length of the zone along the road   (P2→P3)

WARP_SCALE      = 12      # warped pixels per metre (resolution of top-down space)
SPEED_WINDOW    = 6       # frames of history used to smooth speed
VIOLATION_HITS  = 3       # consecutive over-limit frames before logging
STALE_SECONDS   = 2.0     # drop per-track state unseen for this long
MAX_PLAUSIBLE_KMH = 200.0 # reject readings above this as tracking noise
                          # (far-field perspective jitter / ID switches)


def point_in_zone(cx: int, cy: int, polygon: np.ndarray) -> bool:
    """Return True if (cx, cy) is inside the polygon."""
    return cv2.pointPolygonTest(polygon, (float(cx), float(cy)), False) >= 0


class SmartTrafficApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Traffic AI System – Zone Edition (improved)")
        self.root.geometry("1200x720")

        # Real-world dimensions of the zone (drives the homography calibration)
        self.zone_width_m  = ZONE_WIDTH_M
        self.zone_length_m = ZONE_LENGTH_M

        self.speed_limit    = 40.0
        self.conf_threshold = 0.35

        # Zone polygon (editable at runtime) + its homography to top-down metres
        self.zone_pts = ZONE_POLYGON.copy()
        self.homography = None
        self.update_homography()

        # YOLO classes: 2=car, 3=motorcycle, 5=bus, 7=truck
        self.target_classes = [2, 3, 5, 7]
        self.class_names    = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

        # Device selection (GPU if available)
        try:
            import torch
            self.cuda = torch.cuda.is_available()
            self.gpu_name = torch.cuda.get_device_name(0) if self.cuda else "CPU"
        except Exception:
            self.cuda, self.gpu_name = False, "CPU"
        self.device = 0 if self.cuda else "cpu"
        print(f"Inference on: {self.gpu_name}{' (FP16)' if self.cuda else ''}")

        # Load YOLO
        self.model = YOLO("yolov5nu.pt")
        self.model.fuse()
        if self.cuda:
            self.model.to("cuda")

        # DeepSORT tracker
        self.tracker = DeepSort(
            max_age=60,
            n_init=2,
            max_iou_distance=0.8,
            max_cosine_distance=0.4,
            embedder_gpu=self.cuda
        )

        self.cap               = None
        self.video_path        = None
        self.is_tracking       = False

        # Per-track state. history: deque of (warp_x_m, warp_y_m, t_seconds)
        self.history           = defaultdict(lambda: deque(maxlen=SPEED_WINDOW))
        self.last_seen         = {}          # track_id -> wall-clock time
        self.over_count        = defaultdict(int)
        self.logged_violators  = set()

        self.fps               = 30.0
        self.frame_interval_ms = 33
        self.last_frame_time   = 0

        # Evidence output
        self.evidence_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "violations")
        os.makedirs(self.evidence_dir, exist_ok=True)
        self.csv_path = os.path.join(self.evidence_dir, "violations.csv")
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp", "track_id", "vehicle_type", "speed_kmh", "limit"])

        self.setup_gui()

    # ──────────────────────────────────────────────────────────────────────────
    def update_homography(self):
        """Build the perspective transform mapping zone pixels → top-down metres.

        Output space is metres * WARP_SCALE, so dividing a transformed point by
        WARP_SCALE yields real-world metres on the flat road plane.
        """
        src = self.zone_pts.astype(np.float32)
        w = self.zone_width_m  * WARP_SCALE
        h = self.zone_length_m * WARP_SCALE
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])   # P1,P2,P3,P4
        self.homography = cv2.getPerspectiveTransform(src, dst)

    def to_metres(self, px, py):
        """Map an image-space ground point to (x, y) in real metres."""
        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
        wx, wy = cv2.perspectiveTransform(pt, self.homography)[0][0]
        return wx / WARP_SCALE, wy / WARP_SCALE

    # ──────────────────────────────────────────────────────────────────────────
    def setup_gui(self):
        tk.Label(self.root,
                 text="Smart Traffic Surveillance AI – Zone Speed Detection",
                 font=("Helvetica", 18, "bold")).pack(pady=5)

        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=False, padx=10, pady=5)

        # Left panel
        left_panel = tk.Frame(main_frame)
        left_panel.pack(side=tk.LEFT, padx=15, fill=tk.Y)

        self.canvas = tk.Canvas(left_panel, width=640, height=360, bg="#111")
        self.canvas.pack(side=tk.TOP)

        # Right panel
        right_panel = tk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=5)

        tk.Label(right_panel, text="Violation Logs",
                 font=("Helvetica", 14, "bold")).pack(anchor="w")
        self.log_window = tk.Text(right_panel, width=45, height=12,
                                  bg="#0a0a0a", fg="white",
                                  font=("Courier", 9))
        self.log_window.pack(pady=5, fill=tk.BOTH, expand=True)

        # ── Calibration & Settings ────────────────────────────────────────────
        calib_frame = tk.LabelFrame(right_panel,
                                    text="Calibration & Settings",
                                    padx=10, pady=5)
        calib_frame.pack(fill=tk.X, pady=4)

        tk.Label(calib_frame, text="Zone width (m):").grid(row=0, column=0, sticky="w")
        self.width_entry = tk.Entry(calib_frame, width=10)
        self.width_entry.insert(0, str(self.zone_width_m))
        self.width_entry.grid(row=0, column=1, padx=5)

        tk.Label(calib_frame, text="Zone length (m):").grid(row=1, column=0, sticky="w")
        self.length_entry = tk.Entry(calib_frame, width=10)
        self.length_entry.insert(0, str(self.zone_length_m))
        self.length_entry.grid(row=1, column=1, padx=5)

        tk.Button(calib_frame, text="Apply Calibration",
                  command=self.apply_calibration).grid(
                  row=2, column=0, columnspan=2, pady=4)

        tk.Label(calib_frame, text="Speed limit (km/h):").grid(row=3, column=0, sticky="w")
        self.limit_entry = tk.Entry(calib_frame, width=10)
        self.limit_entry.insert(0, str(self.speed_limit))
        self.limit_entry.grid(row=3, column=1, padx=5)

        tk.Button(calib_frame, text="Set Limit",
                  command=self.set_speed_limit).grid(
                  row=4, column=0, columnspan=2, pady=4)

        tk.Label(calib_frame, text="Confidence:").grid(row=5, column=0, sticky="w")
        self.conf_scale = tk.Scale(calib_frame, from_=0.1, to=0.8,
                                   resolution=0.05, orient=tk.HORIZONTAL)
        self.conf_scale.set(self.conf_threshold)
        self.conf_scale.grid(row=5, column=1, padx=5)

        tk.Button(calib_frame, text="Set Confidence",
                  command=self.set_confidence).grid(
                  row=6, column=0, columnspan=2, pady=4)

        # ── Zone Editor ───────────────────────────────────────────────────────
        zone_frame = tk.LabelFrame(right_panel,
                                   text="Zone Points (x, y) – 640×360",
                                   padx=10, pady=5)
        zone_frame.pack(fill=tk.X, pady=4)

        self.zone_entries = []
        labels = ["P1 top-left", "P2 top-right", "P3 bot-right", "P4 bot-left"]
        for i, lbl in enumerate(labels):
            tk.Label(zone_frame, text=lbl, width=11, anchor="w").grid(
                row=i, column=0, sticky="w")
            ex = tk.Entry(zone_frame, width=6)
            ex.insert(0, str(self.zone_pts[i][0]))
            ex.grid(row=i, column=1, padx=2)
            ey = tk.Entry(zone_frame, width=6)
            ey.insert(0, str(self.zone_pts[i][1]))
            ey.grid(row=i, column=2, padx=2)
            self.zone_entries.append((ex, ey))

        tk.Button(zone_frame, text="Apply Zone",
                  command=self.apply_zone).grid(
                  row=4, column=0, columnspan=3, pady=4)

        # Status bar — pack FIRST so it anchors to the true bottom
        self.status_var = tk.StringVar(value="Ready. Load a video to begin.")
        tk.Label(self.root, textvariable=self.status_var,
                 relief=tk.SUNKEN, anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

        # ── Control buttons ───────────────────────────────────────────────────
        controls = tk.Frame(left_panel)
        controls.pack(side=tk.TOP, fill=tk.X, padx=15)

        for text, cmd in [
            ("Load Video",  self.load_video),
            ("Start",       self.start_tracking),
            ("Stop",        self.stop_tracking),
            ("Exit",        self.root.destroy),
        ]:
            ttk.Button(controls, text=text, command=cmd, width=12).pack(
                side=tk.LEFT, expand=True, padx=5)

    # ──────────────────────────────────────────────────────────────────────────
    #  Settings callbacks
    # ──────────────────────────────────────────────────────────────────────────
    def apply_calibration(self):
        try:
            w = float(self.width_entry.get())
            h = float(self.length_entry.get())
            if w <= 0 or h <= 0:
                messagebox.showerror("Invalid", "Zone dimensions must be positive.")
                return
            self.zone_width_m  = w
            self.zone_length_m = h
            self.update_homography()
            self.status_var.set(
                f"Calibration: zone {w}m × {h}m on road plane")
        except ValueError:
            messagebox.showerror("Invalid", "Enter numeric values.")

    def set_speed_limit(self):
        try:
            self.speed_limit = float(self.limit_entry.get())
            self.status_var.set(f"Speed limit → {self.speed_limit} km/h")
        except ValueError:
            messagebox.showerror("Invalid", "Enter a numeric speed limit.")

    def set_confidence(self):
        self.conf_threshold = self.conf_scale.get()
        self.status_var.set(f"Confidence → {self.conf_threshold:.2f}")

    def apply_zone(self):
        """Read the zone point entries, rebuild the polygon and homography."""
        try:
            pts = []
            for ex, ey in self.zone_entries:
                pts.append([int(ex.get()), int(ey.get())])
            self.zone_pts = np.array(pts, dtype=np.int32)
            self.update_homography()
            self.status_var.set("Zone updated.")
        except ValueError:
            messagebox.showerror("Invalid", "Zone coordinates must be integers.")
        except cv2.error:
            messagebox.showerror("Invalid", "Zone points must form a valid quad.")

    def log_violation(self, track_id, speed, vehicle_type, crop=None):
        ts  = time.strftime("%H:%M:%S")
        msg = (f"[{ts}] ⚠️  {vehicle_type.upper()} "
               f"ID {track_id} | {speed:.1f} km/h "
               f"(limit {self.speed_limit})\n")
        self.log_window.insert(tk.END, msg)
        self.log_window.see(tk.END)
        self.status_var.set(f"Violation: ID {track_id} at {speed:.1f} km/h")

        # Persist to CSV + save an evidence snapshot
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [time.strftime("%Y-%m-%d %H:%M:%S"), track_id,
                 vehicle_type, f"{speed:.1f}", self.speed_limit])
        if crop is not None and crop.size:
            fname = f"{time.strftime('%Y%m%d_%H%M%S')}_id{track_id}_{speed:.0f}kmh.jpg"
            cv2.imwrite(os.path.join(self.evidence_dir, fname), crop)

    def load_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if path:
            self.video_path = path
            self.status_var.set(f"Loaded: {path}")

    def start_tracking(self):
        if not self.video_path:
            messagebox.showerror("Error", "Load a video first.")
            return
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open video.")
            return

        orig_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps               = orig_fps if orig_fps > 0 else 30
        self.frame_interval_ms = int(1000 / self.fps)

        self.is_tracking      = True
        self.history.clear()
        self.last_seen.clear()
        self.over_count.clear()
        self.logged_violators = set()
        self.log_window.delete("1.0", tk.END)
        self.last_frame_time  = time.perf_counter()
        self.status_var.set(f"Processing at {self.fps:.1f} FPS")
        self.process_frame()

    def stop_tracking(self):
        self.is_tracking = False
        if self.cap:
            self.cap.release()
        self.status_var.set("Tracking stopped.")

    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _det_class(track, default="vehicle"):
        """Robustly fetch the detection class from a deep_sort_realtime Track."""
        getter = getattr(track, "get_det_class", None)
        if callable(getter):
            val = getter()
            if val:
                return val
        return getattr(track, "det_class", default) or default

    def _prune_stale(self, now):
        for tid in [t for t, ts in self.last_seen.items()
                    if now - ts > STALE_SECONDS]:
            self.last_seen.pop(tid, None)
            self.history.pop(tid, None)
            self.over_count.pop(tid, None)

    # ──────────────────────────────────────────────────────────────────────────
    #  Main processing loop
    # ──────────────────────────────────────────────────────────────────────────
    def process_frame(self):
        if not self.is_tracking:
            return

        # Throttle to video FPS
        now     = time.perf_counter()
        elapsed = (now - self.last_frame_time) * 1000
        if elapsed < self.frame_interval_ms:
            self.root.after(int(self.frame_interval_ms - elapsed),
                            self.process_frame)
            return
        self.last_frame_time = now

        ret, frame = self.cap.read()
        if not ret:
            self.stop_tracking()
            messagebox.showinfo("Done", "Video processing complete.")
            return

        frame = cv2.resize(frame, (640, 360))

        # Use the *video's own timestamp* for dt — robust to processing lag.
        msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        vtime = msec / 1000.0 if msec > 0 else time.time()

        # ── Draw zone overlay (semi-transparent green) ────────────────────────
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.zone_pts], (0, 200, 0))
        cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, frame)
        cv2.polylines(frame, [self.zone_pts], isClosed=True,
                      color=(0, 255, 0), thickness=2)

        corner_labels = ["P1", "P2", "P3", "P4"]
        for i, pt in enumerate(self.zone_pts):
            cv2.circle(frame, tuple(pt), 5, (0, 255, 255), -1)
            cv2.putText(frame, corner_labels[i], (pt[0] + 6, pt[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # ── YOLO detection ────────────────────────────────────────────────────
        results = self.model(frame,
                             classes=self.target_classes,
                             conf=self.conf_threshold,
                             device=self.device,
                             half=self.cuda,
                             verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf  = float(box.conf[0])
                cls   = int(box.cls[0])
                label = self.class_names.get(cls, "vehicle")
                detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label))

        tracks = self.tracker.update_tracks(detections, frame=frame)

        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            track_id   = track.track_id
            l, t, r, b = map(int, track.to_ltrb())
            # Ground-contact point: bottom-centre of the box (stable on the road)
            gx, gy     = (l + r) // 2, b

            self.last_seen[track_id] = now
            in_zone      = point_in_zone(gx, gy, self.zone_pts)
            vehicle_type = self._det_class(track)

            speed = 0.0
            if in_zone:
                mx, my = self.to_metres(gx, gy)
                hist = self.history[track_id]
                hist.append((mx, my, vtime))
                # Speed over the smoothing window (first → last sample)
                if len(hist) >= 2:
                    x0, y0, t0 = hist[0]
                    x1, y1, t1 = hist[-1]
                    dt = t1 - t0
                    if dt > 0:
                        dist_m = np.hypot(x1 - x0, y1 - y0)
                        speed = (dist_m / dt) * 3.6
                        if speed > MAX_PLAUSIBLE_KMH:
                            speed = 0.0   # discard noise spike
            else:
                self.history.pop(track_id, None)
                self.over_count[track_id] = 0

            # ── Colour coding ─────────────────────────────────────────────────
            if not in_zone:
                box_color = (128, 128, 128)            # grey  – outside zone
            elif speed > self.speed_limit:
                box_color = (0, 0, 255)                # red   – speeding
                self.over_count[track_id] += 1
                if (self.over_count[track_id] >= VIOLATION_HITS
                        and track_id not in self.logged_violators):
                    crop = frame[max(t, 0):b, max(l, 0):r].copy()
                    self.log_violation(track_id, speed, vehicle_type, crop)
                    self.logged_violators.add(track_id)
            else:
                box_color = (0, 255, 0)                # green – normal
                self.over_count[track_id] = 0

            cv2.rectangle(frame, (l, t), (r, b), box_color, 2)
            tag = f"ID:{track_id} {vehicle_type}"
            if in_zone:
                tag += f" {speed:.1f}km/h"
            cv2.putText(frame, tag, (l, t - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)

        self._prune_stale(now)

        # ── Display ───────────────────────────────────────────────────────────
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        self.canvas.image = imgtk

        self.root.after(self.frame_interval_ms, self.process_frame)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = SmartTrafficApp(root)
    root.mainloop()
