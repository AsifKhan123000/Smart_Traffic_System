"""Challan (traffic-fine) generation for the Smart Traffic AI system.

Because an overhead speed camera cannot resolve number plates, the plate is
supplied by a human operator at issue time. This module handles the parts that
CAN be automated: fine calculation and generating an official PDF challan with
a verification QR code and the captured evidence photo.
"""
import os
import time

import qrcode
from fpdf import FPDF


# ── Progressive fine model (PKR).  Tune to your local traffic regulations. ───
# A flat base fine for any violation, plus a per-km/h charge that ESCALATES the
# further over the limit you are — so speed directly drives the fine, and reckless
# speeding costs far more than being marginally over.
BASE_FINE = 500
RATE_BRACKETS = [                 # (width in km/h over, rate PKR per km/h)
    (10, 100),                    # first 10 km/h over  -> 100 / km/h
    (10, 200),                    # next 10 (10–20)     -> 200 / km/h
    (20, 350),                    # next 20 (20–40)     -> 350 / km/h
    (float("inf"), 600),          # 40+ km/h over       -> 600 / km/h
]
HEAVY_MULTIPLIER = 1.5            # trucks / buses
HEAVY_TYPES = {"truck", "bus"}
CURRENCY = "PKR"


def calculate_fine(speed, limit, vehicle_type):
    """Progressive fine (int): base + escalating per-km/h charge, ×heavy mult."""
    over = speed - limit
    if over <= 0:
        return 0
    fine = BASE_FINE
    remaining = over
    for width, rate in RATE_BRACKETS:
        take = min(remaining, width)
        fine += take * rate
        remaining -= take
        if remaining <= 0:
            break
    mult = HEAVY_MULTIPLIER if vehicle_type in HEAVY_TYPES else 1.0
    return int(round(fine * mult))


def fine_breakdown(speed, limit, vehicle_type):
    """One-line explanation of how the fine was computed (for the challan)."""
    over = speed - limit
    if over <= 0:
        return "No violation"
    heavy = vehicle_type in HEAVY_TYPES
    txt = f"Base {CURRENCY} {BASE_FINE} + {over:.0f} km/h over (progressive)"
    if heavy:
        txt += f" x{HEAVY_MULTIPLIER} heavy vehicle"
    return txt


def make_challan_id(seq=None):
    """CH-YYYYMMDD-HHMMSS  (unique enough for a session; add seq if needed)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"CH-{stamp}" + (f"-{seq:03d}" if seq is not None else "")


class ChallanPDF(FPDF):
    def header(self):
        self.set_fill_color(13, 71, 161)
        self.rect(0, 0, 210, 26, "F")
        self.set_xy(10, 6)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 8, "TRAFFIC VIOLATION CHALLAN", 0, 1, "L")
        self.set_x(10)
        self.set_font("Helvetica", "", 10)
        self.cell(0, 6, "Smart Traffic AI - Automated Enforcement System", 0, 1, "L")
        self.ln(6)

    def footer(self):
        self.set_y(-18)
        self.set_text_color(120, 120, 120)
        self.set_font("Helvetica", "I", 8)
        self.multi_cell(0, 4,
            "This is a computer-generated challan. Plate number verified by the "
            "issuing officer from captured evidence. Pay within 14 days to avoid "
            "additional penalty.", 0, "C")


def generate_challan_pdf(record, out_dir):
    """record: dict with keys challan_id, plate, vehicle_type, speed, limit,
    fine, location, violation_time, officer, snapshot_path.
    Returns the path to the written PDF."""
    os.makedirs(out_dir, exist_ok=True)
    cid = record["challan_id"]

    # QR encodes a verifiable summary of the challan
    qr_data = (f"CHALLAN:{cid}|PLATE:{record.get('plate','-')}|"
               f"SPEED:{record['speed']:.0f}|LIMIT:{record['limit']:.0f}|"
               f"FINE:{CURRENCY} {record['fine']}|TIME:{record['violation_time']}")
    qr_img = qrcode.make(qr_data)
    qr_path = os.path.join(out_dir, f"{cid}_qr.png")
    qr_img.save(qr_path)

    pdf = ChallanPDF()
    pdf.add_page()
    pdf.set_text_color(20, 20, 20)

    # Challan id + issue date row
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(130, 7, f"Challan No:  {cid}", 0, 0)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, f"Issued: {time.strftime('%Y-%m-%d %H:%M')}", 0, 1, "R")
    pdf.ln(2)

    # Details table
    rows = [
        ("Number Plate",     record.get("plate") or "________________"),
        ("Vehicle Type",     record["vehicle_type"].title()),
        ("Recorded Speed",   f"{record['speed']:.0f} km/h"),
        ("Speed Limit",      f"{record['limit']:.0f} km/h"),
        ("Exceeded By",      f"{max(record['speed'] - record['limit'], 0):.0f} km/h"),
        ("Location",         record.get("location", "-")),
        ("Date / Time",      record["violation_time"]),
        ("Issuing Officer",  record.get("officer", "-")),
    ]
    pdf.set_font("Helvetica", "", 11)
    for i, (k, v) in enumerate(rows):
        pdf.set_fill_color(240, 243, 248) if i % 2 == 0 else pdf.set_fill_color(255, 255, 255)
        pdf.cell(55, 9, f"  {k}", 1, 0, "L", True)
        pdf.cell(95, 9, f"  {v}", 1, 1, "L", True)

    pdf.ln(4)

    # Fine amount – highlighted
    pdf.set_fill_color(248, 81, 73)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(150, 12, f"  FINE PAYABLE:   {CURRENCY} {record['fine']:,}", 1, 1, "L", True)
    pdf.set_text_color(90, 90, 90)
    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(150, 6, "  " + fine_breakdown(record["speed"], record["limit"],
                                           record["vehicle_type"]), 0, 1)
    pdf.set_text_color(20, 20, 20)
    pdf.ln(3)

    # Evidence photo (left) + QR (right)
    y0 = pdf.get_y()
    snap = record.get("snapshot_path")
    if snap and os.path.exists(snap):
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_xy(10, y0)
        pdf.cell(90, 6, "Evidence Snapshot", 0, 2)
        try:
            pdf.image(snap, x=10, y=pdf.get_y(), w=90)
        except Exception:
            pdf.cell(90, 40, "[snapshot unavailable]", 1, 0, "C")

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_xy(150, y0)
    pdf.cell(50, 6, "Scan to verify", 0, 2, "C")
    pdf.image(qr_path, x=158, y=pdf.get_y(), w=34)

    out_path = os.path.join(out_dir, f"{cid}.pdf")
    pdf.output(out_path)
    return out_path


# ── Self-test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    vdir = os.path.join(base, "violations")
    snap = None
    if os.path.isdir(vdir):
        jpgs = [f for f in os.listdir(vdir) if f.endswith(".jpg")]
        if jpgs:
            snap = os.path.join(vdir, sorted(jpgs)[-1])

    rec = {
        "challan_id": make_challan_id(1),
        "plate": "ABC-123",
        "vehicle_type": "car",
        "speed": 141.0,
        "limit": 130.0,
        "fine": calculate_fine(141, 130, "car"),
        "location": "Zone A - Main Highway",
        "violation_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "officer": "Officer #A-102",
        "snapshot_path": snap,
    }
    out = generate_challan_pdf(rec, os.path.join(base, "challans"))
    print(f"[OK] sample challan written: {out}")
    print("[info] progressive fine examples (limit 130, car):")
    for s in (135, 141, 150, 165, 190):
        print(f"        {s} km/h  (+{s-130:>2}):  {CURRENCY} {calculate_fine(s,130,'car'):>6,}")
    print(f"[info] 165 km/h truck (heavy x1.5): {CURRENCY} {calculate_fine(165,130,'truck'):,}")
    print(f"[info] snapshot used: {snap}")
