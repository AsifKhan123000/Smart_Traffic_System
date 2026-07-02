import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pkg_resources")

import os
import csv
import time
from collections import deque, defaultdict

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from ultralytics import YOLO
from PIL import Image, ImageTk
from deep_sort_realtime.deepsort_tracker import DeepSort

import challan


# ─────────────────────────────────────────────────────────────────────────────
#  Calibration / tuning constants  (processed frame is 640×360)
# ─────────────────────────────────────────────────────────────────────────────
ZONE_POLYGON = np.array([
    [209, 131],   # P1 – top-left   (far end of road segment)
    [383, 134],   # P2 – top-right
    [840, 360],   # P3 – bottom-right (near end, off-frame edge)
    [-92, 360],   # P4 – bottom-left
], dtype=np.int32)

ZONE_WIDTH_M  = 25.0
ZONE_LENGTH_M = 250.0

WARP_SCALE        = 12
SPEED_WINDOW      = 6
VIOLATION_HITS    = 3
STALE_SECONDS     = 2.0
MAX_PLAUSIBLE_KMH = 200.0

PROC_W, PROC_H = 640, 360          # processing resolution (calibration space)

# Theme colours
BG     = "#0d1117"
CARD   = "#161b22"
CARD2  = "#21262d"
ACCENT = "#1f6feb"
GREEN  = "#2ea043"
RED    = "#f85149"
AMBER  = "#d29922"
CYAN   = "#39c5cf"
MUTED  = "#8b949e"

CLASS_ICON = {"car": "🚗", "truck": "🚚", "bus": "🚌", "motorcycle": "🏍"}


def point_in_zone(cx, cy, polygon):
    return cv2.pointPolygonTest(polygon, (float(cx), float(cy)), False) >= 0


class Tooltip:
    """Lightweight hover tooltip for any Tk/CTk widget (no extra dependency)."""
    def __init__(self, widget, text, delay=350):
        self.widget, self.text, self.delay = widget, text, delay
        self.tip = None
        self._after = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _=None):
        self._cancel()
        self._after = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self._after:
            self.widget.after_cancel(self._after)
            self._after = None

    def _show(self):
        if self.tip:
            return
        x = self.widget.winfo_pointerx() + 16
        y = self.widget.winfo_pointery() + 18
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        self.tip.configure(bg="#3d444d")
        tk.Label(self.tip, text=self.text, justify="left", bg="#21262d",
                 fg="#e6edf3", font=("Segoe UI", 9), wraplength=230,
                 padx=9, pady=7, bd=0).pack(padx=1, pady=1)

    def _hide(self, _=None):
        self._cancel()
        if self.tip:
            self.tip.destroy()
            self.tip = None


class SmartTrafficDashboard:
    def __init__(self, root):
        self.root = root
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        self.root.title("Smart Traffic AI – Surveillance Dashboard")
        self.root.geometry("1560x920")
        self.root.configure(fg_color=BG)
        self.root.minsize(1300, 780)

        # ── State / calibration ──────────────────────────────────────────────
        self.zone_width_m  = ZONE_WIDTH_M
        self.zone_length_m = ZONE_LENGTH_M
        self.speed_limit   = 130.0
        self.conf_threshold = 0.35
        self.zone_pts = ZONE_POLYGON.copy()
        self.homography = None
        self.update_homography()

        self.target_classes = [2, 3, 5, 7]
        self.class_names    = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

        # ── Device selection (GPU if available) ──────────────────────────────
        try:
            import torch
            self.cuda = torch.cuda.is_available()
            self.gpu_name = torch.cuda.get_device_name(0) if self.cuda else "CPU"
        except Exception:
            self.cuda, self.gpu_name = False, "CPU"
        self.device = 0 if self.cuda else "cpu"          # 0 = first CUDA GPU
        print(f"[device] Inference on: {self.gpu_name}"
              f"{' (FP16)' if self.cuda else ''}")

        # ── Models ───────────────────────────────────────────────────────────
        self.model = YOLO("yolov5nu.pt")
        self.model.fuse()
        if self.cuda:
            self.model.to("cuda")                        # move weights to GPU
        # DeepSORT appearance embedder also runs on GPU when available
        self.tracker = DeepSort(max_age=60, n_init=2,
                                max_iou_distance=0.8, max_cosine_distance=0.4,
                                embedder_gpu=self.cuda)

        # ── Runtime state ────────────────────────────────────────────────────
        self.cap = None
        self.video_path = None
        self.is_tracking = False
        self.is_paused = False
        self.history   = defaultdict(lambda: deque(maxlen=SPEED_WINDOW))
        self.last_seen = {}
        self.over_count = defaultdict(int)
        self.logged_violators = set()
        self.fps = 30.0
        self.frame_interval_ms = 33
        self.last_frame_time = 0
        self._fps_ema = None
        self.thumb_refs = []
        self.throughput = deque(maxlen=160)     # vehicles-in-zone history
        self.total_frames = 0
        self.detect_every = 1                   # run detection every Nth frame
        self.frame_idx = 0
        self.draw_items = []                    # last boxes to redraw between detections

        # ── Evidence output ──────────────────────────────────────────────────
        base = os.path.dirname(os.path.abspath(__file__))
        self.evidence_dir = os.path.join(base, "violations")
        os.makedirs(self.evidence_dir, exist_ok=True)
        self.csv_path = os.path.join(self.evidence_dir, "violations.csv")
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp", "track_id", "vehicle_type", "speed_kmh", "limit"])

        # ── Challan output ───────────────────────────────────────────────────
        self.challan_dir = os.path.join(base, "challans")
        os.makedirs(self.challan_dir, exist_ok=True)
        self.challans_csv = os.path.join(self.challan_dir, "challans.csv")
        if not os.path.exists(self.challans_csv):
            with open(self.challans_csv, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["challan_id", "plate", "vehicle_type", "speed_kmh", "limit",
                     "fine", "location", "officer", "violation_time", "pdf_path"])
        self.pending = {}          # track_id -> challan record
        self._challan_seq = 0
        self.default_location = "Zone A - Main Highway"
        self.default_officer  = "Officer #A-102"

        self.build_ui()
        self._tick_clock()

    # ──────────────────────────────────────────────────────────────────────────
    def update_homography(self):
        src = self.zone_pts.astype(np.float32)
        w = self.zone_width_m * WARP_SCALE
        h = self.zone_length_m * WARP_SCALE
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        self.homography = cv2.getPerspectiveTransform(src, dst)

    def to_metres(self, px, py):
        pt = np.array([[[float(px), float(py)]]], np.float32)
        wx, wy = cv2.perspectiveTransform(pt, self.homography)[0][0]
        return wx / WARP_SCALE, wy / WARP_SCALE

    # ══════════════════════════════════════════════════════════════════════════
    #  UI construction
    # ══════════════════════════════════════════════════════════════════════════
    def build_ui(self):
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_sidebar()
        self._build_center()
        self._build_feed()

    # ───────────────────────────── Header ────────────────────────────────────
    def _build_header(self):
        hdr = ctk.CTkFrame(self.root, height=60, fg_color=CARD, corner_radius=0)
        hdr.grid(row=0, column=0, columnspan=3, sticky="ew")
        hdr.grid_propagate(False)
        hdr.grid_columnconfigure(1, weight=1)

        left = ctk.CTkFrame(hdr, fg_color="transparent")
        left.grid(row=0, column=0, padx=18, pady=8, sticky="w")
        ctk.CTkLabel(left, text="🚦  Smart Traffic AI",
                     font=("Segoe UI", 20, "bold")).pack(side="left")
        ctk.CTkLabel(left, text="   Surveillance Dashboard", text_color=MUTED,
                     font=("Segoe UI", 13)).pack(side="left")

        right = ctk.CTkFrame(hdr, fg_color="transparent")
        right.grid(row=0, column=2, padx=18, sticky="e")
        dev_color = GREEN if self.cuda else MUTED
        dev_text = ("⚡ GPU: " + self.gpu_name.replace("NVIDIA GeForce ", "")
                    if self.cuda else "CPU mode")
        self.device_chip = ctk.CTkLabel(right, text=dev_text, text_color=dev_color,
                                        fg_color=CARD2, corner_radius=12,
                                        font=("Segoe UI", 12, "bold"), height=28)
        self.device_chip.pack(side="left", padx=(0, 14))
        self.status_pill = ctk.CTkLabel(right, text="●  IDLE", text_color=MUTED,
                                        fg_color=CARD2, corner_radius=12,
                                        font=("Segoe UI", 12, "bold"),
                                        width=110, height=28)
        self.status_pill.pack(side="left", padx=(0, 14))
        self.clock_lbl = ctk.CTkLabel(right, text="--:--:--", text_color="#c9d1d9",
                                      font=("Consolas", 15))
        self.clock_lbl.pack(side="left", padx=(0, 14))
        self.mode_switch = ctk.CTkSegmentedButton(
            right, values=["Dark", "Light"], command=self._set_mode, width=120)
        self.mode_switch.set("Dark")
        self.mode_switch.pack(side="left")

    # ───────────────────────────── Sidebar ───────────────────────────────────
    def _build_sidebar(self):
        side = ctk.CTkScrollableFrame(self.root, width=270, fg_color=CARD,
                                      corner_radius=0)
        side.grid(row=1, column=0, sticky="nsw")

        self.btn_load = ctk.CTkButton(side, text="📂  Load Video",
                                      command=self.load_video, height=40,
                                      font=("Segoe UI", 13, "bold"))
        self.btn_load.pack(fill="x", pady=(8, 4))
        Tooltip(self.btn_load, "Open a traffic video (mp4, avi, mov, mkv) to analyze.")
        row = ctk.CTkFrame(side, fg_color="transparent"); row.pack(fill="x", pady=4)
        row.grid_columnconfigure((0, 1), weight=1)
        self.btn_start = ctk.CTkButton(row, text="▶  Start", command=self.start_tracking,
                                       fg_color=GREEN, hover_color="#3fb950", height=38)
        self.btn_start.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        Tooltip(self.btn_start, "Start detecting, tracking, and measuring vehicle "
                                "speeds in the loaded video.")
        self.btn_pause = ctk.CTkButton(row, text="⏸  Pause", command=self.toggle_pause,
                                       fg_color=AMBER, hover_color="#e3b341",
                                       height=38, state="disabled")
        self.btn_pause.grid(row=0, column=1, padx=(4, 0), sticky="ew")
        Tooltip(self.btn_pause, "Pause or resume processing without losing progress.")
        self.btn_stop = ctk.CTkButton(side, text="⏹  Stop", command=self.stop_tracking,
                                      fg_color=RED, hover_color="#ff6b61", height=34,
                                      state="disabled")
        self.btn_stop.pack(fill="x", pady=4)
        Tooltip(self.btn_stop, "Stop processing and release the video file.")

        self._section(side, "Speed Limit",
                      "The speed threshold in km/h. Vehicles exceeding it inside the "
                      "zone are flagged as violations and can be issued a challan.")
        self.limit_slider = ctk.CTkSlider(side, from_=20, to=160,
                                          number_of_steps=28, command=self._on_limit)
        self.limit_slider.set(self.speed_limit); self.limit_slider.pack(fill="x")
        Tooltip(self.limit_slider, "Drag to set the speed limit (20–160 km/h).")
        self.limit_lbl = ctk.CTkLabel(side, text=f"{self.speed_limit:.0f} km/h",
                                      font=("Segoe UI", 13, "bold"))
        self.limit_lbl.pack(anchor="e", pady=(0, 4))

        self._section(side, "Detection Confidence",
                      "Minimum YOLO confidence (0.1–0.8) to accept a detection. "
                      "Higher = fewer false detections but may miss vehicles.")
        self.conf_slider = ctk.CTkSlider(side, from_=0.1, to=0.8,
                                         number_of_steps=14, command=self._on_conf)
        self.conf_slider.set(self.conf_threshold); self.conf_slider.pack(fill="x")
        Tooltip(self.conf_slider, "Lower catches more vehicles; higher rejects "
                                  "weak/false detections.")
        self.conf_lbl = ctk.CTkLabel(side, text=f"{self.conf_threshold:.2f}",
                                     font=("Segoe UI", 13, "bold"))
        self.conf_lbl.pack(anchor="e", pady=(0, 4))

        self._section(side, "Performance (frame skip)",
                      "Run detection every 1st/2nd/3rd frame. Higher = more FPS with "
                      "slightly less smooth boxes. Speed stays accurate (timed from "
                      "the video). 2× is the recommended sweet spot.")
        self.skip_slider = ctk.CTkSlider(side, from_=1, to=3, number_of_steps=2,
                                         command=self._on_skip)
        self.skip_slider.set(self.detect_every); self.skip_slider.pack(fill="x")
        Tooltip(self.skip_slider, "1× = best accuracy, 2× ≈ double FPS, 3× = fastest.")
        self.skip_lbl = ctk.CTkLabel(side, text="Detect every frame (best accuracy)",
                                     text_color=MUTED, font=("Segoe UI", 11))
        self.skip_lbl.pack(anchor="e", pady=(0, 4))

        self._section(side, "Zone Calibration (m)",
                      "The real-world size of the detection zone in metres. This is "
                      "what converts pixel motion into true km/h — set it to match "
                      "the actual road stretch your zone covers.")
        cal = ctk.CTkFrame(side, fg_color="transparent"); cal.pack(fill="x")
        cal.grid_columnconfigure((0, 1), weight=1)
        self.width_entry  = self._labeled_entry(cal, "Width",  self.zone_width_m,  0)
        self.length_entry = self._labeled_entry(cal, "Length", self.zone_length_m, 1)
        Tooltip(self.width_entry, "Real width of the zone across the road (metres).")
        Tooltip(self.length_entry, "Real length of the zone along the road (metres).")
        btn_cal = ctk.CTkButton(side, text="Apply Calibration",
                                command=self.apply_calibration, fg_color="transparent",
                                border_width=1, border_color=ACCENT, height=30)
        btn_cal.pack(fill="x", pady=6)
        Tooltip(btn_cal, "Apply the width/length to recompute speed calibration.")

        self._section(side, "Zone Points  (640×360)",
                      "The four corner points (x, y) of the speed-measurement zone on "
                      "the 640×360 frame. Adjust them so the green zone lines up with "
                      "your road/lane.")
        self.zone_entries = []
        labels = ["P1 ◤", "P2 ◥", "P3 ◢", "P4 ◣"]
        zb = ctk.CTkFrame(side, fg_color="transparent"); zb.pack(fill="x")
        zb.grid_columnconfigure((1, 2), weight=1)
        for i, lbl in enumerate(labels):
            ctk.CTkLabel(zb, text=lbl, width=34, text_color=MUTED,
                         font=("Segoe UI", 11)).grid(row=i, column=0, pady=2)
            ex = ctk.CTkEntry(zb, width=58, height=26); ex.insert(0, str(self.zone_pts[i][0]))
            ex.grid(row=i, column=1, padx=2, pady=2, sticky="ew")
            ey = ctk.CTkEntry(zb, width=58, height=26); ey.insert(0, str(self.zone_pts[i][1]))
            ey.grid(row=i, column=2, padx=2, pady=2, sticky="ew")
            self.zone_entries.append((ex, ey))
        btn_zone = ctk.CTkButton(side, text="Apply Zone", command=self.apply_zone,
                                 fg_color="transparent", border_width=1,
                                 border_color=ACCENT, height=30)
        btn_zone.pack(fill="x", pady=6)
        Tooltip(btn_zone, "Rebuild the detection zone from the four corner points.")

        self._section(side, "Evidence",
                      "Open the saved records — violation snapshots, the CSV log, and "
                      "the generated challan PDFs.")
        btn_ev = ctk.CTkButton(side, text="📁  Open Evidence Folder",
                               command=lambda: self._open_path(self.evidence_dir),
                               fg_color=CARD2, hover_color="#30363d", height=32)
        btn_ev.pack(fill="x", pady=3)
        Tooltip(btn_ev, "Folder of saved violation snapshot images.")
        btn_csv = ctk.CTkButton(side, text="📄  Open Violations CSV",
                                command=lambda: self._open_path(self.csv_path),
                                fg_color=CARD2, hover_color="#30363d", height=32)
        btn_csv.pack(fill="x", pady=3)
        Tooltip(btn_csv, "Spreadsheet log of every violation (time, ID, speed).")
        btn_ch = ctk.CTkButton(side, text="🧾  Open Challans Folder",
                               command=lambda: self._open_path(self.challan_dir),
                               fg_color=CARD2, hover_color="#30363d", height=32)
        btn_ch.pack(fill="x", pady=3)
        Tooltip(btn_ch, "Folder of generated challan PDFs and the challans CSV.")
        btn_sum = ctk.CTkButton(side, text="📊  Challan Summary",
                                command=self.open_challan_summary,
                                fg_color=ACCENT, hover_color="#3b82f6", height=34)
        btn_sum.pack(fill="x", pady=3)
        Tooltip(btn_sum, "View all issued challans and the total fines collected.")

    def _section(self, parent, text, tip=None):
        lbl = ctk.CTkLabel(parent, text=text.upper(), text_color=MUTED,
                           font=("Segoe UI", 11, "bold"))
        lbl.pack(anchor="w", pady=(14, 4))
        if tip:
            Tooltip(lbl, tip)

    def _labeled_entry(self, parent, label, value, col):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.grid(row=0, column=col, padx=2, sticky="ew")
        ctk.CTkLabel(box, text=label, text_color=MUTED,
                     font=("Segoe UI", 11)).pack(anchor="w")
        e = ctk.CTkEntry(box, height=28); e.insert(0, str(value)); e.pack(fill="x")
        return e

    # ───────────────────────────── Center ────────────────────────────────────
    def _build_center(self):
        center = ctk.CTkFrame(self.root, fg_color=BG, corner_radius=0)
        center.grid(row=1, column=1, sticky="nsew", padx=16, pady=12)
        center.grid_columnconfigure(0, weight=1)
        center.grid_rowconfigure(2, weight=1)

        # KPI cards
        kpi = ctk.CTkFrame(center, fg_color="transparent")
        kpi.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        kpi.grid_columnconfigure((0, 1, 2, 3), weight=1)
        self.kpi_vehicles = self._kpi(kpi, 0, "VEHICLES IN ZONE", "0", ACCENT)
        self.kpi_avgspeed = self._kpi(kpi, 1, "AVG SPEED", "– km/h", GREEN)
        self.kpi_viol     = self._kpi(kpi, 2, "VIOLATIONS", "0", RED)
        self.kpi_fps      = self._kpi(kpi, 3, "PROCESSING", "0 FPS", AMBER)

        # Analytics strip: type chips (left) + throughput sparkline (right)
        strip = ctk.CTkFrame(center, fg_color=CARD, corner_radius=12)
        strip.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        strip.grid_columnconfigure(0, weight=1)
        strip.grid_columnconfigure(1, weight=1)

        chips = ctk.CTkFrame(strip, fg_color="transparent")
        chips.grid(row=0, column=0, sticky="w", padx=12, pady=10)
        self.type_chips = {}
        for cls in ["car", "truck", "bus", "motorcycle"]:
            chip = ctk.CTkLabel(chips, text=f"{CLASS_ICON[cls]} 0",
                                fg_color=CARD2, corner_radius=10,
                                font=("Segoe UI", 13), width=64, height=30)
            chip.pack(side="left", padx=4)
            self.type_chips[cls] = chip

        spark_wrap = ctk.CTkFrame(strip, fg_color="transparent")
        spark_wrap.grid(row=0, column=1, sticky="e", padx=12, pady=6)
        ctk.CTkLabel(spark_wrap, text="THROUGHPUT", text_color=MUTED,
                     font=("Segoe UI", 10, "bold")).pack(anchor="e")
        self.spark = tk.Canvas(spark_wrap, width=320, height=40, bg=CARD,
                               highlightthickness=0)
        self.spark.pack()

        # Video pane (responsive)
        vid_wrap = ctk.CTkFrame(center, fg_color=CARD, corner_radius=12)
        vid_wrap.grid(row=2, column=0, sticky="nsew")
        self.video_label = tk.Label(vid_wrap, bg=CARD, bd=0,
                                    text="Load a video to begin",
                                    fg=MUTED, font=("Segoe UI", 16))
        self.video_label.pack(expand=True, fill="both", padx=8, pady=8)

        # Progress + status
        bar = ctk.CTkFrame(center, fg_color="transparent")
        bar.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        bar.grid_columnconfigure(0, weight=1)
        self.progress = ctk.CTkProgressBar(bar, height=8); self.progress.set(0)
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        self.status_lbl = ctk.CTkLabel(bar, text="Ready", text_color=MUTED,
                                       font=("Segoe UI", 12))
        self.status_lbl.grid(row=0, column=1, sticky="e")

    def _kpi(self, parent, col, title, value, color):
        card = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=12)
        card.grid(row=0, column=col, padx=6, sticky="ew", ipady=6)
        val = ctk.CTkLabel(card, text=value, font=("Segoe UI", 26, "bold"),
                           text_color=color)
        val.pack(pady=(12, 0))
        ctk.CTkLabel(card, text=title, text_color=MUTED,
                     font=("Segoe UI", 11)).pack(pady=(0, 10))
        return val

    # ───────────────────────────── Feed ──────────────────────────────────────
    def _build_feed(self):
        feed_wrap = ctk.CTkFrame(self.root, width=340, fg_color=CARD, corner_radius=0)
        feed_wrap.grid(row=1, column=2, sticky="nse")
        feed_wrap.grid_propagate(False)
        top = ctk.CTkFrame(feed_wrap, fg_color="transparent"); top.pack(fill="x")
        ctk.CTkLabel(top, text="⚠  Violation Feed",
                     font=("Segoe UI", 16, "bold")).pack(side="left", pady=14, padx=16)
        self.feed_count = ctk.CTkLabel(top, text="0", fg_color=RED, corner_radius=10,
                                       width=30, height=24, font=("Segoe UI", 12, "bold"))
        self.feed_count.pack(side="right", padx=16)
        self.feed = ctk.CTkScrollableFrame(feed_wrap, width=310, fg_color="transparent")
        self.feed.pack(fill="both", expand=True, padx=8, pady=(0, 10))
        self.feed_empty = ctk.CTkLabel(self.feed, text="No violations yet.",
                                       text_color=MUTED, font=("Segoe UI", 12))
        self.feed_empty.pack(pady=20)

    # ══════════════════════════════════════════════════════════════════════════
    #  Callbacks
    # ══════════════════════════════════════════════════════════════════════════
    def _set_mode(self, value):
        ctk.set_appearance_mode(value.lower())

    def _tick_clock(self):
        self.clock_lbl.configure(text=time.strftime("%H:%M:%S"))
        self.root.after(1000, self._tick_clock)

    def _set_pill(self, text, color):
        self.status_pill.configure(text=f"●  {text}", text_color=color)

    def _open_path(self, path):
        try:
            os.startfile(path)                       # Windows
        except Exception as e:
            self._error(f"Could not open:\n{path}\n\n{e}")

    def _on_limit(self, v):
        self.speed_limit = float(v); self.limit_lbl.configure(text=f"{v:.0f} km/h")

    def _on_conf(self, v):
        self.conf_threshold = float(v); self.conf_lbl.configure(text=f"{v:.2f}")

    def _on_skip(self, v):
        self.detect_every = int(round(float(v)))
        labels = {1: "Detect every frame (best accuracy)",
                  2: "Detect every 2nd frame (~2x FPS)",
                  3: "Detect every 3rd frame (~3x FPS)"}
        self.skip_lbl.configure(text=labels[self.detect_every])

    def apply_calibration(self):
        try:
            w = float(self.width_entry.get()); h = float(self.length_entry.get())
            if w <= 0 or h <= 0:
                return self._error("Zone dimensions must be positive.")
            self.zone_width_m, self.zone_length_m = w, h
            self.update_homography()
            self._status(f"Calibrated: zone {w:g}m × {h:g}m")
        except ValueError:
            self._error("Enter numeric values.")

    def apply_zone(self):
        try:
            pts = [[int(ex.get()), int(ey.get())] for ex, ey in self.zone_entries]
            self.zone_pts = np.array(pts, dtype=np.int32)
            self.update_homography()
            self._status("Zone updated.")
        except (ValueError, cv2.error):
            self._error("Zone points must be integers forming a valid quad.")

    def load_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if path:
            self.video_path = path
            self._status(f"Loaded: {os.path.basename(path)}")
            self.video_label.configure(text=f"▶  {os.path.basename(path)}\nready",
                                       image="")

    def start_tracking(self):
        if not self.video_path:
            return self._error("Load a video first.")
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            return self._error("Cannot open video.")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps > 0 else 30
        self.frame_interval_ms = int(1000 / self.fps)
        self.total_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        self.is_tracking, self.is_paused = True, False
        self.history.clear(); self.last_seen.clear(); self.over_count.clear()
        self.logged_violators = set(); self.throughput.clear()
        self.frame_idx = 0; self.draw_items = []
        self._clear_feed()
        self.last_frame_time = time.perf_counter()
        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(state="normal", text="⏸  Pause")
        self.btn_stop.configure(state="normal")
        self._set_pill("RUNNING", GREEN)
        self._status(f"Processing @ {self.fps:.0f} FPS")
        self.process_frame()

    def toggle_pause(self):
        if not self.is_tracking:
            return
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.btn_pause.configure(text="▶  Resume"); self._set_pill("PAUSED", AMBER)
            self._status("Paused")
        else:
            self.btn_pause.configure(text="⏸  Pause"); self._set_pill("RUNNING", GREEN)
            self.last_frame_time = time.perf_counter()
            self.process_frame()

    def stop_tracking(self):
        self.is_tracking = False
        if self.cap:
            self.cap.release()
        self.btn_start.configure(state="normal")
        self.btn_pause.configure(state="disabled", text="⏸  Pause")
        self.btn_stop.configure(state="disabled")
        self._set_pill("IDLE", MUTED)
        self._status("Stopped")

    # ══════════════════════════════════════════════════════════════════════════
    #  Helpers
    # ══════════════════════════════════════════════════════════════════════════
    def _status(self, text):
        self.status_lbl.configure(text=text)

    def _error(self, text):
        messagebox.showerror("Error", text)

    def _clear_feed(self):
        for w in self.feed.winfo_children():
            w.destroy()
        self.thumb_refs.clear()
        self.feed_count.configure(text="0")

    @staticmethod
    def _det_class(track, default="vehicle"):
        getter = getattr(track, "get_det_class", None)
        if callable(getter):
            v = getter()
            if v:
                return v
        return getattr(track, "det_class", default) or default

    def _prune_stale(self, now):
        for tid in [t for t, ts in self.last_seen.items()
                    if now - ts > STALE_SECONDS]:
            self.last_seen.pop(tid, None)
            self.history.pop(tid, None)
            self.over_count.pop(tid, None)

    def _draw_spark(self):
        c = self.spark; c.delete("all")
        w = int(c["width"]); h = int(c["height"])
        data = list(self.throughput)
        if len(data) < 2:
            return
        mx = max(max(data), 1)
        step = w / max(len(data) - 1, 1)
        pts = [(i * step, h - 3 - (v / mx) * (h - 6)) for i, v in enumerate(data)]
        # area fill
        poly = [(0, h)] + pts + [((len(data) - 1) * step, h)]
        c.create_polygon(poly, fill="#12324d", outline="")
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            c.create_line(x0, y0, x1, y1, fill=CYAN, width=2)

    def add_violation_card(self, record, crop_bgr):
        kids = self.feed.winfo_children()
        if kids and isinstance(kids[0], ctk.CTkLabel):
            kids[0].destroy()
        card = ctk.CTkFrame(self.feed, fg_color=CARD2, corner_radius=8)
        card.pack(fill="x", pady=4, padx=2)
        top = ctk.CTkFrame(card, fg_color="transparent"); top.pack(fill="x")
        if crop_bgr is not None and crop_bgr.size:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            thumb = ctk.CTkImage(light_image=pil, dark_image=pil, size=(76, 56))
            self.thumb_refs.append(thumb)
            ctk.CTkLabel(top, image=thumb, text="").pack(side="left", padx=6, pady=6)
        info = ctk.CTkFrame(top, fg_color="transparent")
        info.pack(side="left", fill="x", expand=True, padx=(2, 6))
        ctk.CTkLabel(info, text=f"{record['speed']:.0f} km/h", text_color=RED,
                     font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ctk.CTkLabel(info,
                     text=f"{CLASS_ICON.get(record['vehicle_type'],'🚗')} "
                          f"{record['vehicle_type']}  ·  ID {record['track_id']}",
                     text_color="#c9d1d9", font=("Segoe UI", 12)).pack(anchor="w")
        ctk.CTkLabel(info, text=f"Fine: {challan.CURRENCY} {record['fine']:,}",
                     text_color=AMBER, font=("Segoe UI", 11)).pack(anchor="w")
        issue_btn = ctk.CTkButton(card, text="🧾  Issue Challan", height=28,
                                  fg_color=ACCENT, hover_color="#3b82f6",
                                  font=("Segoe UI", 12))
        issue_btn.configure(command=lambda: self.open_challan_dialog(record, issue_btn))
        issue_btn.pack(fill="x", padx=6, pady=(0, 6))

    def log_violation(self, track_id, speed, vtype, crop):
        vtime = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([vtime, track_id, vtype, f"{speed:.1f}",
                                    self.speed_limit])
        snap_path = None
        if crop is not None and crop.size:
            fname = f"{time.strftime('%Y%m%d_%H%M%S')}_id{track_id}_{speed:.0f}kmh.jpg"
            snap_path = os.path.join(self.evidence_dir, fname)
            cv2.imwrite(snap_path, crop)

        self._challan_seq += 1
        record = {
            "challan_id": challan.make_challan_id(self._challan_seq),
            "track_id": track_id,
            "plate": "",
            "vehicle_type": vtype,
            "speed": speed,
            "limit": self.speed_limit,
            "fine": challan.calculate_fine(speed, self.speed_limit, vtype),
            "location": self.default_location,
            "officer": self.default_officer,
            "violation_time": vtime,
            "snapshot_path": snap_path,
            "issued": False,
        }
        self.pending[track_id] = record
        self.add_violation_card(record, crop)
        self.feed_count.configure(text=str(len(self.logged_violators) + 1))
        self._status(f"⚠ Violation: ID {track_id} at {speed:.0f} km/h")

    # ─────────────────────────── Challan summary ─────────────────────────────
    def open_challan_summary(self):
        rows = []
        try:
            with open(self.challans_csv, newline="") as f:
                reader = csv.reader(f); next(reader, None)
                rows = [r for r in reader if r]
        except FileNotFoundError:
            pass

        dlg = ctk.CTkToplevel(self.root)
        dlg.title("Challan Summary"); dlg.geometry("720x560")
        dlg.configure(fg_color=BG); dlg.transient(self.root)

        ctk.CTkLabel(dlg, text="📊  Issued Challans",
                     font=("Segoe UI", 18, "bold")).pack(pady=(14, 6))

        total_fine = sum(int(float(r[5])) for r in rows if len(r) > 5 and r[5])
        stat = ctk.CTkFrame(dlg, fg_color="transparent"); stat.pack(fill="x", padx=16)
        stat.grid_columnconfigure((0, 1), weight=1)
        c1 = ctk.CTkFrame(stat, fg_color=CARD, corner_radius=10)
        c1.grid(row=0, column=0, padx=6, sticky="ew", ipady=6)
        ctk.CTkLabel(c1, text=str(len(rows)), font=("Segoe UI", 26, "bold"),
                     text_color=ACCENT).pack(pady=(10, 0))
        ctk.CTkLabel(c1, text="TOTAL CHALLANS", text_color=MUTED,
                     font=("Segoe UI", 11)).pack(pady=(0, 10))
        c2 = ctk.CTkFrame(stat, fg_color=CARD, corner_radius=10)
        c2.grid(row=0, column=1, padx=6, sticky="ew", ipady=6)
        ctk.CTkLabel(c2, text=f"{challan.CURRENCY} {total_fine:,}",
                     font=("Segoe UI", 26, "bold"), text_color=GREEN).pack(pady=(10, 0))
        ctk.CTkLabel(c2, text="TOTAL FINES", text_color=MUTED,
                     font=("Segoe UI", 11)).pack(pady=(0, 10))

        # Header row
        head = ctk.CTkFrame(dlg, fg_color=CARD2, corner_radius=6)
        head.pack(fill="x", padx=16, pady=(12, 0))
        cols = [("Challan ID", 200), ("Plate", 90), ("Vehicle", 90),
                ("Speed", 80), ("Fine", 90)]
        for name, w in cols:
            ctk.CTkLabel(head, text=name, width=w, anchor="w", text_color=MUTED,
                         font=("Segoe UI", 12, "bold")).pack(side="left", padx=4, pady=6)

        lst = ctk.CTkScrollableFrame(dlg, fg_color="transparent")
        lst.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        if not rows:
            ctk.CTkLabel(lst, text="No challans issued yet.", text_color=MUTED,
                         font=("Segoe UI", 13)).pack(pady=30)
        for r in reversed(rows):                       # newest first
            cid, plate, vtype, spd, lim, fine = (r + [""] * 6)[:6]
            line = ctk.CTkFrame(lst, fg_color=CARD, corner_radius=6)
            line.pack(fill="x", pady=2)
            vals = [(cid, 200), (plate, 90), (vtype, 90),
                    (f"{float(spd):.0f} km/h" if spd else "-", 80),
                    (f"{challan.CURRENCY} {int(float(fine)):,}" if fine else "-", 90)]
            for i, (val, w) in enumerate(vals):
                ctk.CTkLabel(line, text=val, width=w, anchor="w",
                             text_color=RED if i == 4 else "#c9d1d9",
                             font=("Segoe UI", 12)).pack(side="left", padx=4, pady=6)

        ctk.CTkButton(dlg, text="Open Challans Folder",
                      command=lambda: self._open_path(self.challan_dir),
                      fg_color=CARD2, hover_color="#30363d").pack(pady=(0, 12))

    # ─────────────────────────── Challan dialog ──────────────────────────────
    def open_challan_dialog(self, record, issue_btn):
        was_paused = self.is_paused
        self.is_paused = True                     # pause processing while issuing
        dlg = ctk.CTkToplevel(self.root)
        dlg.title(f"Issue Challan – {record['challan_id']}")
        dlg.geometry("460x620"); dlg.configure(fg_color=BG)
        dlg.transient(self.root); dlg.grab_set()

        ctk.CTkLabel(dlg, text="🧾  Issue Traffic Challan",
                     font=("Segoe UI", 18, "bold")).pack(pady=(14, 2))
        ctk.CTkLabel(dlg, text=record["challan_id"], text_color=MUTED,
                     font=("Consolas", 12)).pack()

        # Evidence photo
        if record.get("snapshot_path") and os.path.exists(record["snapshot_path"]):
            pil = Image.open(record["snapshot_path"])
            w, h = pil.size; scale = min(300 / w, 180 / h, 3.0)
            img = ctk.CTkImage(light_image=pil, dark_image=pil,
                               size=(int(w * scale), int(h * scale)))
            self.thumb_refs.append(img)
            ctk.CTkLabel(dlg, image=img, text="").pack(pady=10)

        form = ctk.CTkFrame(dlg, fg_color=CARD, corner_radius=10)
        form.pack(fill="x", padx=16, pady=6)

        def field(label, value, editable=True):
            row = ctk.CTkFrame(form, fg_color="transparent"); row.pack(fill="x", padx=12, pady=4)
            ctk.CTkLabel(row, text=label, width=110, anchor="w",
                         text_color=MUTED, font=("Segoe UI", 12)).pack(side="left")
            if editable:
                e = ctk.CTkEntry(row); e.insert(0, value); e.pack(side="left", fill="x", expand=True)
                return e
            ctk.CTkLabel(row, text=value, anchor="w", font=("Segoe UI", 13, "bold")
                         ).pack(side="left", fill="x", expand=True)
            return None

        plate_e = field("Number Plate", "")
        plate_e.configure(placeholder_text="Read from photo, e.g. ABC-123")
        field("Vehicle", record["vehicle_type"].title(), editable=False)
        field("Speed / Limit", f"{record['speed']:.0f} / {record['limit']:.0f} km/h",
              editable=False)
        field("Fine", f"{challan.CURRENCY} {record['fine']:,}", editable=False)
        loc_e = field("Location", record["location"])
        off_e = field("Officer", record["officer"])

        status = ctk.CTkLabel(dlg, text="", text_color=GREEN, font=("Segoe UI", 12))
        status.pack(pady=4)

        def generate():
            plate = plate_e.get().strip()
            if not plate:
                status.configure(text="Enter the number plate first.", text_color=RED)
                return
            record.update(plate=plate, location=loc_e.get().strip(),
                          officer=off_e.get().strip())
            try:
                pdf = challan.generate_challan_pdf(record, self.challan_dir)
            except Exception as e:
                status.configure(text=f"PDF error: {e}", text_color=RED); return
            with open(self.challans_csv, "a", newline="") as f:
                csv.writer(f).writerow(
                    [record["challan_id"], plate, record["vehicle_type"],
                     f"{record['speed']:.1f}", record["limit"], record["fine"],
                     record["location"], record["officer"],
                     record["violation_time"], pdf])
            record["issued"] = True
            issue_btn.configure(text="✓  Challan Issued", fg_color=GREEN, state="disabled")
            status.configure(text="Challan issued. Opening PDF…", text_color=GREEN)
            self._open_path(pdf)
            dlg.after(600, close)

        def close():
            self.is_paused = was_paused
            dlg.grab_release(); dlg.destroy()
            if self.is_tracking and not self.is_paused:
                self.last_frame_time = time.perf_counter(); self.process_frame()

        btns = ctk.CTkFrame(dlg, fg_color="transparent"); btns.pack(fill="x", padx=16, pady=10)
        btns.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(btns, text="Cancel", command=close, fg_color=CARD2,
                      hover_color="#30363d").grid(row=0, column=0, padx=(0, 6), sticky="ew")
        ctk.CTkButton(btns, text="Generate Challan PDF", command=generate,
                      fg_color=GREEN, hover_color="#3fb950").grid(row=0, column=1,
                      padx=(6, 0), sticky="ew")
        dlg.protocol("WM_DELETE_WINDOW", close)

    # ══════════════════════════════════════════════════════════════════════════
    #  Main loop
    # ══════════════════════════════════════════════════════════════════════════
    def _fit_size(self):
        """Compute a 16:9 display size that fills the video pane."""
        w = self.video_label.winfo_width()
        h = self.video_label.winfo_height()
        if w < 60 or h < 60:
            return 820, 461
        if w / h > PROC_W / PROC_H:
            h2 = h; w2 = int(h * PROC_W / PROC_H)
        else:
            w2 = w; h2 = int(w * PROC_H / PROC_W)
        return max(w2, 60), max(h2, 60)

    def process_frame(self):
        if not self.is_tracking or self.is_paused:
            return
        now = time.perf_counter()
        elapsed = (now - self.last_frame_time) * 1000
        if elapsed < self.frame_interval_ms:
            self.root.after(int(self.frame_interval_ms - elapsed), self.process_frame)
            return
        inst = 1000.0 / max(elapsed, 1e-3)
        self._fps_ema = inst if self._fps_ema is None else 0.9 * self._fps_ema + 0.1 * inst
        self.last_frame_time = now

        ret, frame = self.cap.read()
        if not ret:
            self.stop_tracking(); self._status("✓ Video complete"); return
        frame = cv2.resize(frame, (PROC_W, PROC_H))
        msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        vtime = msec / 1000.0 if msec > 0 else time.time()

        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.zone_pts], (40, 110, 30))
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        cv2.polylines(frame, [self.zone_pts], True, (0, 220, 90), 2)

        # Heavy detection/tracking runs every Nth frame; in-between frames just
        # redraw the last boxes. Speed stays accurate because dt uses the video
        # timestamp (vtime), not a frame count.
        self.frame_idx += 1
        do_detect = (self.frame_idx % self.detect_every == 0)

        if do_detect:
            results = self.model(frame, classes=self.target_classes,
                                 conf=self.conf_threshold, device=self.device,
                                 half=self.cuda, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append(([x1, y1, x2 - x1, y2 - y1],
                                       float(box.conf[0]),
                                       self.class_names.get(int(box.cls[0]), "vehicle")))
            tracks = self.tracker.update_tracks(detections, frame=frame)

            in_zone_count, speed_sum, speed_n = 0, 0.0, 0
            type_counts = defaultdict(int)
            self.draw_items = []
            for track in tracks:
                if not track.is_confirmed() or track.time_since_update > 1:
                    continue
                tid = track.track_id
                l, t, r, b = map(int, track.to_ltrb())
                gx, gy = (l + r) // 2, b
                self.last_seen[tid] = now
                in_zone = point_in_zone(gx, gy, self.zone_pts)
                vtype = self._det_class(track)

                speed = 0.0
                if in_zone:
                    in_zone_count += 1
                    type_counts[vtype] += 1
                    mx, my = self.to_metres(gx, gy)
                    h = self.history[tid]; h.append((mx, my, vtime))
                    if len(h) >= 2:
                        x0, y0, t0 = h[0]; x1, y1, t1 = h[-1]
                        dt = t1 - t0
                        if dt > 0:
                            d = np.hypot(x1 - x0, y1 - y0)
                            speed = d / dt * 3.6
                            if speed > MAX_PLAUSIBLE_KMH:
                                speed = 0.0
                    if speed > 0:
                        speed_sum += speed; speed_n += 1
                else:
                    self.history.pop(tid, None); self.over_count[tid] = 0

                if not in_zone:
                    color = (130, 130, 130)
                elif speed > self.speed_limit:
                    color = (80, 80, 255)
                    self.over_count[tid] += 1
                    if self.over_count[tid] >= VIOLATION_HITS and tid not in self.logged_violators:
                        crop = frame[max(t, 0):b, max(l, 0):r].copy()
                        self.log_violation(tid, speed, vtype, crop)
                        self.logged_violators.add(tid)
                else:
                    color = (90, 220, 90); self.over_count[tid] = 0

                tag = f"{vtype} #{tid}" + (f"  {speed:.0f}km/h" if in_zone else "")
                self.draw_items.append((l, t, r, b, color, tag))

            self._prune_stale(now)
            self.throughput.append(in_zone_count)

            # KPIs + chips + sparkline (only refreshed on detection frames)
            self.kpi_vehicles.configure(text=str(in_zone_count))
            avg = (speed_sum / speed_n) if speed_n else 0
            self.kpi_avgspeed.configure(text=f"{avg:.0f} km/h" if speed_n else "– km/h")
            self.kpi_viol.configure(text=str(len(self.logged_violators)))
            for cls, chip in self.type_chips.items():
                chip.configure(text=f"{CLASS_ICON[cls]} {type_counts.get(cls, 0)}")
            self._draw_spark()

        # Redraw the most recent boxes on every frame (static between detections)
        for (l, t, r, b, color, tag) in self.draw_items:
            cv2.rectangle(frame, (l, t), (r, b), color, 2)
            cv2.rectangle(frame, (l, t - 18), (l + 9 * len(tag), t), color, -1)
            cv2.putText(frame, tag, (l + 2, t - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 1)

        # Cheap per-frame UI updates
        self.kpi_fps.configure(text=f"{self._fps_ema:.0f} FPS")
        if self.total_frames:
            self.progress.set(self.cap.get(cv2.CAP_PROP_POS_FRAMES) / self.total_frames)

        # Responsive render
        dw, dh = self._fit_size()
        disp = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.configure(image=imgtk, text="")
        self.video_label.image = imgtk

        self.root.after(self.frame_interval_ms, self.process_frame)


if __name__ == "__main__":
    root = ctk.CTk()
    app = SmartTrafficDashboard(root)
    root.mainloop()
