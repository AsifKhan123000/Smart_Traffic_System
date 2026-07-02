"""Launch the dashboard, process some real frames, grab a screenshot, exit."""
import os
import customtkinter as ctk
from PIL import ImageGrab
import smart_traffic_dashboard as d

import time
root = ctk.CTk()
root.geometry("1500x880+0+0")
app = d.SmartTrafficDashboard(root)
root.deiconify(); root.lift(); root.attributes("-topmost", True)
root.focus_force()
# Let the window manager map + paint the window before we touch frames
for _ in range(10):
    root.update(); time.sleep(0.05)

app.video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "traffic-demo.mp4")
app.speed_limit = 110.0
app.start_tracking()

# Pump ~70 frames so vehicles are tracked and a few violations populate the feed
for _ in range(70):
    if not app.is_tracking:
        break
    app.last_frame_time = 0
    app.process_frame()
    root.update()

# Settle: give the compositor time to paint the final state
for _ in range(12):
    root.update_idletasks(); root.update(); time.sleep(0.05)
x, y = root.winfo_rootx(), root.winfo_rooty()
w, h = root.winfo_width(), root.winfo_height()
img = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
out = r"C:\coding\4\dashboard_preview.png"
img.save(out)
print(f"[OK] saved screenshot: {out}  ({img.size[0]}x{img.size[1]})")
print(f"[info] violations in feed: {len(app.logged_violators)}")
root.destroy()
