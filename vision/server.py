"""Live view + tuning for the navigation vision, optionally driving the motors.

Run on the Pi:   python3 vision/server.py --drive gpio
Open in browser: http://<pi-ip>:8000   (motors stay stopped until you press START)
"""
import argparse
import atexit
import signal
import sys
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

from camera import Camera
from floor_nav import FloorNav, NavParams
from motors import Drive, DryRunMotors, MotorParams
from pilot import Pilot

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="0", help="camera index or video file")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--record", help="also save raw frames to this .avi file (replay with --src)")
ap.add_argument("--log", choices=["change", "all", "off"], default="change",
                help="print nav decisions: on change (default), every 0.5 s, or never")
ap.add_argument("--drive", choices=["off", "gpio", "dry"], default="off",
                help="gpio = drive the L298N from the Pi, dry = simulate (no GPIO)")
ap.add_argument("--pins", default="12,5,6,13,20,26", help="BCM pins ENA,IN1,IN2,ENB,IN3,IN4")
ap.add_argument("--bumpers", default="virtual",
                help="virtual (camera-based), off, or BCM pins of left,center,right limit switches e.g. 17,27,22")
args = ap.parse_args()

CMD_TEXT = {"F": "FORWARD   ^", "L": "TURN LEFT <", "R": "TURN RIGHT>", "B": "BACK UP   v"}


def log_decision(r, fps):
    print(f"{time.strftime('%H:%M:%S')}  {CMD_TEXT[r.cmd]}   "
          f"free floor  L={r.left:5.0f}  C={r.center:5.0f}  R={r.right:5.0f}   "
          f"raw {r.raw_cmd}   {fps:4.1f} fps",
          flush=True)

cam = Camera(int(args.src) if args.src.isdigit() else args.src)
nav = FloorNav(NavParams())
state = {"jpeg": None, "result": None, "fps": 0.0, "raw": None}
lock = threading.Lock()

drive = pilot = vbump = None
if args.drive != "off":
    if args.drive == "gpio":
        from motors import L298N
        motors = L298N(tuple(int(x) for x in args.pins.split(",")))
    else:
        motors = DryRunMotors()
    drive = Drive(motors, MotorParams())
    if args.bumpers == "virtual":
        from bumpers import VirtualBumpers
        vbump = drive.bumpers = VirtualBumpers()
    elif args.bumpers != "off" and args.drive == "gpio":
        from bumpers import Bumpers
        drive.bumpers = Bumpers(tuple(int(x) for x in args.bumpers.split(",")))
    pilot = Pilot(drive, nav.p)
    atexit.register(drive.close)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

power = {"undervolt_now": False, "undervolt_seen": False}


def power_monitor():
    """Pi only: poll the firmware's under-voltage flags (bit 0 = now, bit 16 = since boot)."""
    import subprocess
    while True:
        try:
            out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout
            bits = int(out.strip().split("=")[1], 16)
        except (OSError, ValueError, IndexError):
            return
        now, seen = bool(bits & 0x1), bool(bits & 0x10000)
        if now and not power["undervolt_now"]:
            print(f"{time.strftime('%H:%M:%S')}  WARNING: Pi UNDER-VOLTAGE (power supply sagging)", flush=True)
        power["undervolt_now"], power["undervolt_seen"] = now, seen
        time.sleep(1)


def update_drive(r, h, now):
    if not drive.enabled:
        pilot.reset()
        return
    bump = drive.bump
    if vbump:
        vbump.update(r, drive.duty[0] > 0 and drive.duty[1] > 0, now)
        bump = vbump.hit()
        if bump and pilot.state not in ("BUMP_BACK", "BUMP_TURN"):
            print(f"{time.strftime('%H:%M:%S')}  VIRTUAL BUMP: {vbump.reason}", flush=True)
        if vbump.want_relearn:
            vbump.want_relearn = False
            nav.learn_floor()
            print(f"{time.strftime('%H:%M:%S')}  FLOOR re-learned (repeated contact: floor probably changed)", flush=True)
    before = pilot.state
    left, right = pilot.update(r, h, now, bump)
    drive.command(left, right, now)
    if pilot.state != before:
        print(f"{time.strftime('%H:%M:%S')}  PILOT {before} -> {pilot.state}"
              f"   side {pilot.side}  heading {drive.heading:+.2f}  retries {pilot.retries}", flush=True)


def worker():
    writer = None
    last = None
    avg_dt = None
    fid = 0
    last_cmd, last_log = None, 0.0
    while True:
        frame, fid = cam.read_new(fid)
        if frame is None:
            continue
        r = nav.process(frame)
        now = time.time()
        if drive:
            update_drive(r, frame.shape[0] - nav.p.ignore_bottom, now)
        if last is not None:
            dt = now - last
            avg_dt = dt if avg_dt is None else 0.9 * avg_dt + 0.1 * dt
        last = now
        fps = 1.0 / avg_dt if avg_dt else 0.0
        if (args.log == "change" and r.cmd != last_cmd) or (args.log == "all" and now - last_log >= 0.5):
            log_decision(r, fps)
            last_cmd, last_log = r.cmd, now
        view = nav.draw(frame, r, fps)
        both = np.hstack([view, nav.debug_view(r)])
        if args.record:
            if writer is None:
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"MJPG"),
                                         15, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
        ok, jpg = cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 70])
        with lock:
            if ok:
                state["jpeg"] = jpg.tobytes()
            state["result"] = r
            state["raw"] = frame
            state["fps"] = fps


app = Flask(__name__)

PAGE = """<!doctype html><html><head><title>HTH Nav</title>
<style>body{font-family:sans-serif;background:#111;color:#eee}img{width:100%;max-width:960px}
label{display:inline-block;width:130px}input{width:300px}h3{margin:14px 0 4px}
button{font-size:20px;padding:10px 26px;margin:6px 10px 6px 0;border:0;border-radius:6px;color:#fff}
#go{background:#16a34a}#stop{background:#dc2626;font-weight:bold}#drv{font-family:monospace}</style>
</head><body>
<h2>Floor-nav live view <span id=cmd></span></h2>
<div id=pwr style="color:#f87171;font-weight:bold"></div>
<div id=dbox style=display:none><button id=go onclick="fetch('/drive?on=1',{method:'POST'})">START</button>
<button id=stop onclick="fetch('/drive?on=0',{method:'POST'})">STOP (space)</button>
<span id=drv></span></div>
<button style=background:#2563eb onclick="fetch('/learn_floor',{method:'POST'})">LEARN FLOOR</button>
<img id=view><div id=ctl></div>
<script>
function next(){const i=new Image();i.onload=()=>{view.src=i.src;setTimeout(next,50)};
i.onerror=()=>setTimeout(next,500);i.src='/snapshot.jpg?t='+Date.now()}
next();
document.onkeydown=e=>{if(e.code==='Space'){e.preventDefault();fetch('/drive?on=0',{method:'POST'})}};
const G={Vision:{canny_lo:[0,255],canny_hi:[0,255],blur:[1,21],step:[1,16],ignore_bottom:[0,120],
forward_frac:[0,1],corridor_frac:[0.2,1],corridor_pct:[0,50,1],blocked_frac:[0,1],smooth_alpha:[0,1],hysteresis:[0,0.3],turn_margin:[0,60],
hold_frames:[1,15],use_color:[0,1,1],color_thresh:[1,10],color_adapt:[0,0.2],ref_frac:[0.05,0.4],min_blob:[1,21,1]},
Speed:{max_speed:[0,1],min_auto:[0,1],full_frac:[0,1],turn_speed:[0,1],back_speed:[0,1],
min_duty:[0,1],max_duty:[0,1],accel:[0.2,5],decel:[0.5,15],trim:[-0.3,0.3]},
Bumpers:{near_frac:[0.1,1],still_motion:[0,10],still_time:[0.2,3],arm_time:[0,2]},
Detour:{detour:[0,1,1],max_turn:[0.3,5],bump_turn:[0,3],force_time:[0,4],extra_turn:[0,1],pass_time:[0,3],heading_gain:[0,5],back_time:[0,2],max_retries:[0,10,1],watchdog_s:[0.1,2],
invert_left:[0,1,1],invert_right:[0,1,1]}};
fetch('/params').then(r=>r.json()).then(p=>{for(const g in G){let h='';for(const k in G[g]){
if(!(k in p))continue;const [a,b,st]=G[g][k];const r=b-a;
const s=st||(Number.isInteger(a)&&Number.isInteger(b)&&r>=10?1:r<=2?0.01:r<=5?0.05:0.1);
const v=typeof p[k]==='boolean'?+p[k]:p[k];
h+=`<div><label>${k}</label><input type=range min=${a} max=${b} step=${s} value=${v}
oninput="this.nextElementSibling.textContent=this.value;fetch('/params?${k}='+this.value,{method:'POST'})">
<span>${v}</span></div>`}if(h)ctl.innerHTML+=`<h3>${g}</h3>`+h}});
setInterval(()=>fetch('/status').then(r=>r.json()).then(s=>{cmd.textContent=
`-> ${s.cmd}${s.raw_cmd&&s.raw_cmd!==s.cmd?' (raw '+s.raw_cmd+')':''}  (L ${s.left} C ${s.center} R ${s.right}, ${s.fps} fps)`;
if(s.drive){dbox.style.display='';const d=s.drive;drv.textContent=(d.enabled?'RUNNING':'STOPPED')+
`  ${d.state}  duty L ${d.duty[0]} R ${d.duty[1]}  heading ${d.heading}`+(d.watchdog?'  WATCHDOG: no vision!':'')+(d.bump?'  BUMP '+d.bump+' '+d.bump_reason:'')+`  near ${d.near} motion ${d.motion}`;
drv.style.color=d.watchdog?'#f87171':d.enabled?'#4ade80':'#aaa'}
const pw=s.power||{};pwr.textContent=pw.undervolt_now?'UNDER-VOLTAGE NOW: Pi power is sagging!':
pw.undervolt_seen?'Under-voltage happened since boot (check Pi power supply)':'';}),300);
</script></body></html>"""


@app.route("/")
def index():
    return PAGE


@app.route("/stream")
def stream():
    def gen():
        while True:
            with lock:
                jpg = state["jpeg"]
            if jpg:
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.07)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")


@app.route("/snapshot.jpg")
def snapshot():
    with lock:
        jpg = state["jpeg"]
    return Response(jpg or b"", mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.route("/status")
def status():
    with lock:
        r, fps = state["result"], state["fps"]
    if r is None:
        return jsonify(cmd=None)
    out = dict(cmd=r.cmd, raw_cmd=r.raw_cmd, left=round(r.left), center=round(r.center),
               right=round(r.right), fps=round(fps, 1), power=power)
    if drive:
        out["drive"] = dict(enabled=drive.enabled, state=pilot.state,
                            duty=[round(d, 2) for d in drive.duty],
                            heading=round(drive.heading, 2),
                            watchdog=drive.enabled and drive.watchdog_tripped(),
                            bump=drive.bump, bump_reason=vbump.reason if vbump else "",
                            near=round(r.near, 2), motion=round(r.motion, 1))
    return jsonify(out)


@app.route("/learn_floor", methods=["POST"])
def learn_floor():
    nav.learn_floor()
    print(f"{time.strftime('%H:%M:%S')}  FLOOR model re-learned", flush=True)
    return jsonify(ok=True)


@app.route("/raw.jpg")
def raw_jpg():
    with lock:
        f = state["raw"]
    ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92]) if f is not None else (False, None)
    return Response(jpg.tobytes() if ok else b"", mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/drive", methods=["POST"])
def drive_ctl():
    if not drive:
        return jsonify(error="start the server with --drive gpio or --drive dry"), 400
    on = request.args.get("on") == "1"
    if on:
        nav.learn_floor()
    drive.enable(on)
    print(f"{time.strftime('%H:%M:%S')}  DRIVE {'START' if on else 'STOP'}", flush=True)
    return jsonify(enabled=drive.enabled)


def param_groups():
    return [nav.p] + ([pilot.p, drive.p] if drive else []) + ([vbump.p] if vbump else [])


@app.route("/params", methods=["GET", "POST"])
def params():
    for k, v in request.args.items():
        for p in param_groups():
            if hasattr(p, k):
                setattr(p, k, type(getattr(p, k))(float(v)))
    out = {}
    for p in param_groups():
        out.update(vars(p))
    return jsonify(out)


if __name__ == "__main__":
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print(f"Live view: http://localhost:{args.port}   (Ctrl+C to stop)", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=power_monitor, daemon=True).start()
    app.run(host="0.0.0.0", port=args.port, threaded=True)
