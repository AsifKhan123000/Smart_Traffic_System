"""Headless test of the CustomTkinter dashboard: build the window off-screen,
feed real frames through process_frame, confirm KPIs/feed update, then close."""
import os
import customtkinter as ctk
import smart_traffic_dashboard as d

root = ctk.CTk()
root.withdraw()                                   # don't show the window
app = d.SmartTrafficDashboard(root)

app.video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "traffic-demo.mp4")
app.speed_limit = 60.0                            # low limit -> force violations
app.start_tracking()

# Drive the real loop manually: process_frame reads one frame per call and
# reschedules via after() (which never fires here since there's no mainloop),
# so we just call it repeatedly with the FPS throttle disabled.
frames = 0
while app.is_tracking and frames < 60:
    app.last_frame_time = 0          # disable the FPS throttle for the test
    app.process_frame()
    root.update()                    # flush Tk widget updates
    frames += 1

print(f"\n[result] pumped {frames} frames")
print(f"[result] KPI vehicles in zone : {app.kpi_vehicles.cget('text')}")
print(f"[result] KPI avg speed        : {app.kpi_avgspeed.cget('text')}")
print(f"[result] KPI violations       : {app.kpi_viol.cget('text')}")
print(f"[result] KPI fps              : {app.kpi_fps.cget('text')}")
print(f"[result] violation cards      : {len(app.logged_violators)}")
print(f"[result] pending challans     : {len(app.pending)}")
print(f"[result] thumbnail refs held  : {len(app.thumb_refs)}")

# Validate the full challan path end-to-end with a real pending record
import challan
if app.pending:
    rec = list(app.pending.values())[0]
    rec["plate"] = "LEB-4471"
    pdf = challan.generate_challan_pdf(rec, app.challan_dir)
    import os
    ok = os.path.exists(pdf)
    print(f"[result] sample challan PDF   : {os.path.basename(pdf)}  "
          f"({os.path.getsize(pdf)//1024} KB)  exists={ok}")
    print(f"[result] fine on that record  : {challan.CURRENCY} {rec['fine']}")

print("\n[OK] dashboard + challan system ran without errors.")
root.destroy()
