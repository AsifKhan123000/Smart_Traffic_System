# Smart Traffic AI — Zone-Based Speed Detection & Challan System

An AI-powered traffic surveillance desktop application that detects vehicles in a
video feed, estimates their speed inside a calibrated road zone, flags speeding
violations, captures photographic evidence, and issues official **PDF challans**
(traffic fines) through an operator-verified workflow.

Built with YOLO object detection, DeepSORT tracking, perspective-correct speed
estimation, and GPU acceleration. It ships with **two front ends** that share the
same pipeline: a modern **web dashboard** (FastAPI + Tailwind + Chart.js) and a
**CustomTkinter desktop app**.

![Smart Traffic AI web dashboard](web/dashboard.png)

---

## Features

- **Vehicle detection** — YOLOv5n detects cars, motorcycles, buses, and trucks.
- **Multi-object tracking** — DeepSORT assigns a stable ID to each vehicle across
  frames, so speed and violations are tracked per vehicle.
- **Perspective-correct speed estimation** — a homography maps the road zone to a
  flat top-down plane, so speed is measured in real metres regardless of camera
  angle (not a naive pixel ratio).
- **Zone-based enforcement** — only vehicles inside a user-defined road zone are
  measured, matching how real speed-check corridors work.
- **Violation detection** — vehicles exceeding the speed limit are flagged, with
  a noise guard and a consecutive-frame requirement to avoid false positives.
- **Evidence capture** — every violation is saved as a snapshot image plus a row
  in `violations/violations.csv`.
- **Challan system** — generates a professional PDF challan with a unique ID, the
  evidence photo, a **progressive fine**, and a verification **QR code**.
- **Two front ends** — a premium web dashboard (glassmorphism UI, live charts,
  streamed video) and a CustomTkinter desktop app, both driving the same pipeline.
- **Live dashboard** — KPI cards, vehicle-type breakdown, a live throughput chart,
  a thumbnail violation feed, and playback controls.
- **Challan summary** — totals of all issued challans and fines collected.
- **GPU acceleration** — auto-detects a CUDA GPU; runs real-time with a frame-skip
  option (see the Performance section).

---

## How it works (pipeline)

```
 Video frame
     │
     ▼
 YOLOv5n detection ──► DeepSORT tracking ──► Is vehicle inside the zone?
                                                   │ yes
                                                   ▼
                            Homography → speed in km/h (smoothed)
                                                   │
                                                   ▼
                            Speed > limit for N frames?  ──► Violation
                                                   │
                                                   ▼
                    Save snapshot + CSV ──► Operator issues challan (PDF + QR)
                                                   │
                                                   ▼
                                        Challan summary / totals
```

### Speed estimation

The four corners of the on-screen zone are mapped, via a perspective transform
(`cv2.getPerspectiveTransform`), to a rectangle of known real-world size
(default **25 m wide × 250 m long**). Each vehicle's ground-contact point
(bottom-centre of its box) is projected into this flat space, so pixel distances
become real metres. Speed is computed over a short sliding window of positions
and converted to km/h. A plausibility cap discards perspective-jitter spikes.

### The challan design decision (important)

An overhead speed camera **cannot physically resolve number plates** — at the
distance and angle required to measure speed, a plate is only a few pixels wide.
Real enforcement systems solve this with a dedicated ANPR (plate) camera or a
**human-in-the-loop** step. This project implements the human-in-the-loop
workflow: the system automates everything (evidence, speed, fine, challan draft),
and an operator reads the plate from the captured photo and confirms it before
the challan is issued. This is a deliberate, defensible engineering choice, not a
limitation of the implementation.

### Fine model (progressive)

Fines scale with how far over the limit a vehicle is, using escalating brackets
so reckless speeding costs far more than being marginally over:

```
Fine = BASE_FINE + (progressive per-km/h charge) × heavy-vehicle multiplier
```

| Over limit | Example (limit 130) | Fine (car) |
|-----------|---------------------|------------|
| +5 km/h   | 135 km/h            | PKR 1,000  |
| +11 km/h  | 141 km/h            | PKR 1,700  |
| +20 km/h  | 150 km/h            | PKR 3,500  |
| +35 km/h  | 165 km/h            | PKR 8,750  |
| +60 km/h  | 190 km/h            | PKR 22,500 |

Trucks and buses receive a ×1.5 multiplier. All values are configurable at the
top of `challan.py`.

---

## Tech stack

| Component | Library |
|-----------|---------|
| Object detection | Ultralytics YOLO (`yolov5nu.pt`) |
| Tracking | `deep-sort-realtime` |
| Computer vision | OpenCV (`opencv-python`) |
| Deep learning backend | PyTorch (CPU or CUDA) |
| Web front end | FastAPI, Uvicorn, Tailwind CSS, Chart.js |
| Desktop front end | CustomTkinter |
| PDF / QR | `fpdf2`, `qrcode` |
| Imaging | Pillow, NumPy |

---

## Project structure

```
web_app.py                   Web dashboard backend (FastAPI) — recommended
web/index.html               Web dashboard UI (Tailwind + Chart.js)
run_web.bat                  One-click launcher for the web dashboard
smart_traffic_dashboard.py   Desktop app — CustomTkinter dashboard + pipeline
smart_traffic_zone.py        Simpler Tkinter version (fallback / reference)
run_traffic.bat              One-click launcher for the desktop app
challan.py                   Fine calculation + PDF challan generation (shared)
requirements.txt             Dependencies
traffic-demo.mp4             Sample highway clip (pre-calibrated)
yolov5nu.pt                  YOLO weights (auto-downloads on first run)
violations/                  Saved evidence snapshots + violations.csv
challans/                    Generated challan PDFs + challans.csv
test_smoke.py                Headless pipeline test
test_dashboard.py            Headless dashboard + challan test
benchmark_fps.py             FPS benchmark (CPU vs GPU)
```

---

## Installation

Requires **Python 3.10+** (developed on 3.12).

**Step 1 — install everything except torch:**

```bash
pip install -r requirements.txt
```

**Step 2 — install PyTorch for your hardware** (kept separate so it isn't
accidentally downgraded):

```bash
# NVIDIA GPU (recommended — e.g. GTX 1660 Ti, RTX):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# CPU only:
pip install torch torchvision
```

The app auto-detects the GPU on launch — no code changes needed. The header
shows a green “⚡ GPU” chip when CUDA is active, or “CPU mode” otherwise.

The YOLO weights (`yolov5nu.pt`) download automatically the first time you run it.

---

## Usage

### Web dashboard (recommended)

Double-click **`run_web.bat`** (or run `python web_app.py`), then open
**http://127.0.0.1:8000** in a browser. In the UI:

1. Pick a **video source** (e.g. `traffic-demo.mp4`) and click **Start**.
2. Adjust the **Speed limit**, **Confidence**, and **Performance** (frame-skip)
   sliders live — they update the running pipeline.
3. Speeders appear in the **Violation Feed**. Click **Challan** on a card, type
   the plate read from the photo, and **Generate PDF**.
4. Click **Challan Summary** for the running totals.

The web UI shows live KPI cards, an annotated video feed, a throughput chart, and
a vehicle-mix doughnut, and auto-detects the GPU.

### Desktop app (fallback)

Double-click **`run_traffic.bat`** (or run `python smart_traffic_dashboard.py`),
then: **Load Video** → set zone/limit → **Start** → **Issue Challan** on a
violation → **Challan Summary**. Same pipeline, self-contained desktop window —
handy as a reliable backup.

### Calibration note

Speed accuracy depends entirely on the zone being calibrated to the real road.
The bundled `traffic-demo.mp4` is pre-calibrated (25 m × 250 m). For your own
footage, set the zone corner points and the real-world width/length in the
sidebar.

---

## Performance (GPU acceleration)

The pipeline runs on GPU automatically when a CUDA-capable NVIDIA card is
present. YOLO inference and the DeepSORT appearance embedder both move to the
GPU. A **frame-skip slider** (1–3×) in the sidebar trades a little tracking
smoothness for higher throughput by running detection every Nth frame — speed
readings stay accurate because timing is taken from the video's own timestamps,
not a frame count.

Measured full-pipeline throughput (YOLOv5n, 640×360, GTX 1660 Ti Max-Q):

| Configuration | FPS |
|---------------|-----|
| CPU (baseline) | ~3.2 |
| GPU, detect every frame | 6.4 |
| GPU, detect every 2nd frame (recommended) | 11.8 |
| GPU, detect every 3rd frame | 12.7 |

About a 3.7× speedup end to end. Beyond 2× the bottleneck shifts to video
decoding, so 2× is the sweet spot. Note: GTX 16-series cards have limited FP16
throughput, so FP16 and FP32 perform similarly on them (FP16 is still used as it
saves VRAM). The app throttles playback to the video's native FPS, so a higher
pipeline FPS means smoother, stutter-free playback rather than faster-than-real
time.

---

## Configuration

Key tunables:

- **`smart_traffic_dashboard.py`** — `ZONE_POLYGON`, `ZONE_WIDTH_M`,
  `ZONE_LENGTH_M`, `SPEED_WINDOW`, `VIOLATION_HITS`, `MAX_PLAUSIBLE_KMH`.
- **Frame skip** — the sidebar "Performance" slider (1–3×), or the
  `detect_every` attribute.
- **`challan.py`** — `BASE_FINE`, `RATE_BRACKETS`, `HEAVY_MULTIPLIER`, `CURRENCY`.

---

## Limitations & future work

- **Number plates** — not read automatically (see the design decision above);
  the plate is operator-verified. Future work: a dedicated ANPR camera + OCR
  (EasyOCR / PaddleOCR) on a full-resolution plate crop to pre-fill the plate.
- **Calibration** — assumes a flat road plane; each new camera position needs the
  zone re-calibrated.
- **Performance** — real-time on a modern GPU; on CPU it runs at a few FPS. See
  the Performance section for numbers and the frame-skip option.
- **Two-camera architecture** — production speed enforcement pairs the speed
  camera with a close-up plate camera; this project models the speed side.
- **Online submission** — challans are generated as PDFs; a future version could
  submit them to a traffic-authority API.

---

## Notes

This project was developed for educational purposes as a university semester
project. The fine amounts and enforcement logic are illustrative and should be
adapted to local traffic regulations before any real-world use.
