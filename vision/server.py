"""Live view + tuning for the navigation vision, optionally driving the motors.

Run on the Pi:   python3 vision/server.py --drive gpio
Open in browser: http://<pi-ip>:8000   (motors stay stopped until you press START)
"""
import argparse
import atexit
import os
import signal
import sys
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

from camera import Camera
from floor_nav import FloorNav, NavParams
from motors import Drive, DryRunMotors, Fan, MotorParams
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
ap.add_argument("--fan-pin", default="18", help="BCM pin driving the fan board (L298N #2 ENA/ENB), or off")
ap.add_argument("--air", choices=["auto", "on", "off"], default="auto",
                help="SEN63C air sensor on I2C bus 1: auto = use it if /dev/i2c-1 exists")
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

drive = pilot = vbump = fan = None
last_halt = ""
# Manual driving from the web page. The page re-sends the held direction every 120 ms;
# if it stops (button released, tab closed, Wi-Fi drop) the robot stops after MANUAL_TIMEOUT.
manual = {"on": False, "l": 0.0, "r": 0.0, "t": 0.0, "speed": 0.5}
MANUAL_TIMEOUT = 0.6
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
    if args.fan_pin != "off":
        fan = Fan(int(args.fan_pin), dry=args.drive != "gpio")
        atexit.register(fan.close)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

power = {"undervolt_now": False, "undervolt_seen": False}

air = None
if args.air == "on" or (args.air == "auto" and os.path.exists("/dev/i2c-1")):
    from sen63c import AirMonitor
    air = AirMonitor()


def air_logger():
    last_err = None
    while True:
        time.sleep(30)
        st = air.status()
        v = st["values"]
        if v:
            fmt = lambda x, d=1: "--" if x is None else f"{x:.{d}f}"
            print(f"{time.strftime('%H:%M:%S')}  AIR  PM2.5 {fmt(v['pm2_5'])}  PM10 {fmt(v['pm10'])} ug/m3  "
                  f"CO2 {v['co2'] if v['co2'] is not None else '--'} ppm  RH {fmt(v['rh'])}%  T {fmt(v['temp'])}C",
                  flush=True)
        if st["error"] != last_err and st["error"]:
            print(f"{time.strftime('%H:%M:%S')}  AIR  {st['error']}", flush=True)
        last_err = st["error"]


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
    # Peek-and-go: the floor model only learns while the robot stands still.
    nav.adapt_enabled = not drive.enabled or not pilot.p.step_mode or pilot.phase != "MOVE"
    if not drive.enabled:
        pilot.reset()
        return
    if manual["on"]:
        if vbump:
            vbump.update(r, False, now)     # keep contact detection live; no "stuck" check
        fresh = now - manual["t"] < MANUAL_TIMEOUT
        drive.command(manual["l"] if fresh else 0.0, manual["r"] if fresh else 0.0, now)
        return
    bump = drive.bump
    if vbump:
        # Continuous "image frozen while driving forward" check; in peek-and-go only during a forward drive.
        driving_fwd = drive.duty[0] > 0 and drive.duty[1] > 0 and (
            not pilot.p.step_mode or (pilot.phase == "MOVE" and pilot.state == "FWD"))
        vbump.update(r, driving_fwd, now)
        bump = bump or vbump.hit()
    before = pilot.state
    left, right = pilot.update(r, h, now, bump)
    drive.command(left, right, now)
    if pilot.just_settled:
        nav.reset()     # decide from settled (sharp) frames only
    if pilot.state != before or (pilot.state == "PEEK" and pilot.scan_note != update_drive.note):
        why = ""
        if pilot.state in ("BACK", "BACKUP"):
            why = pilot.stuck_reason or (vbump.reason if vbump and vbump.hit() else f"bumper {bump}")
            if before == "PEEK" and not pilot.stuck_reason:
                why = pilot.scan_note
        elif before == "PEEK":
            why = pilot.scan_note
        print(f"{time.strftime('%H:%M:%S')}  PILOT {before} -> {pilot.state}   side {pilot.side}"
              f"  C={r.center:.0f}  {why}", flush=True)
    update_drive.note = pilot.scan_note
    if power["undervolt_now"] and pilot.state != "HALT":
        pilot._halt("Pi under-voltage (power supply sagging)")
    if pilot.state == "HALT":
        global last_halt
        last_halt = pilot.halt_reason
        drive.enable(False)
        print(f"{time.strftime('%H:%M:%S')}  HALT: {pilot.halt_reason}. Reposition the robot and press START.",
              flush=True)


update_drive.note = ""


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
        now = time.monotonic()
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
<div id=air style="font-size:20px;margin:4px 0;font-family:monospace"></div>
<div id=dbox style=display:none><button id=go onclick="fetch('/drive?on=1',{method:'POST'})">START</button>
<button id=stop onclick="fetch('/drive?on=0',{method:'POST'})">STOP (space)</button>
<button id=man style=background:#9333ea onclick="fetch('/manual?on='+(manualOn?0:1),{method:'POST'})">MANUAL</button>
<span id=drv></span>
<div id=pad style="display:none;margin:6px 0">
<div><span style="display:inline-block;width:78px"></span><button class=d data-d=F>&#9650;</button></div>
<div><button class=d data-d=L>&#9664;</button><button class=d data-d=B>&#9660;</button><button class=d data-d=R>&#9654;</button>
<label style="width:auto;margin-left:16px">manual speed</label>
<input type=range min=0.1 max=1 step=0.05 value=0.5 style=width:160px
oninput="this.nextElementSibling.textContent=this.value;fetch('/manual?speed='+this.value,{method:'POST'})"><span>0.5</span></div>
<div style=color:#aaa>Hold a button or arrow keys / WASD to drive. Release = stop.</div></div></div>
<button style=background:#2563eb onclick="fetch('/learn_floor',{method:'POST'})">LEARN FLOOR</button>
<span id=fanbox style=display:none>FAN <span id=fanlvl></span>
<button style=background:#0891b2 onclick="fetch('/fan?level=0',{method:'POST'})">OFF</button>
<button style=background:#0891b2 onclick="fetch('/fan?level=50',{method:'POST'})">50%</button>
<button style=background:#0891b2 onclick="fetch('/fan?level=100',{method:'POST'})">100%</button></span>
<img id=view><div id=ctl></div>
<script>
function next(){const i=new Image();i.onload=()=>{view.src=i.src;setTimeout(next,50)};
i.onerror=()=>setTimeout(next,500);i.src='/snapshot.jpg?t='+Date.now()}
next();
document.onkeydown=e=>{if(e.code==='Space'){e.preventDefault();fetch('/drive?on=0',{method:'POST'})}};
let manualOn=false,held=null,timer=null;
function send(d){fetch('/manual?dir='+d,{method:'POST'})}
function hold(d){if(!manualOn||held===d)return;release();held=d;send(d);timer=setInterval(()=>send(d),120)}
function release(){if(timer)clearInterval(timer);timer=null;if(held)send('S');held=null}
document.querySelectorAll('button.d').forEach(b=>{b.style.background='#475569';b.style.width='70px';
b.onpointerdown=e=>{e.preventDefault();hold(b.dataset.d)};b.onpointerup=b.onpointerleave=release});
const KEYS={ArrowUp:'F',KeyW:'F',ArrowDown:'B',KeyS:'B',ArrowLeft:'L',KeyA:'L',ArrowRight:'R',KeyD:'R'};
document.addEventListener('keydown',e=>{const d=KEYS[e.code];if(d&&manualOn){e.preventDefault();hold(d)}});
document.addEventListener('keyup',e=>{if(KEYS[e.code]===held)release()});
window.addEventListener('blur',release);
const G={Vision:{canny_lo:[0,255],canny_hi:[0,255],blur:[1,21],step:[1,16],ignore_bottom:[0,120],ignore_top:[0,160],
forward_frac:[0,1],corridor_frac:[0.2,1],corridor_top:[0,1],corridor_min_cols:[1,8,1],blocked_frac:[0,1],smooth_alpha:[0,1],hysteresis:[0,0.3],turn_margin:[0,60],
hold_frames:[1,15],use_color:[0,1,1],color_thresh:[1,10],color_adapt:[0,0.2],ref_frac:[0.05,0.4],min_blob:[1,21,1],blank_std:[0,40]},
Speed:{max_speed:[0,1],min_auto:[0,1],full_frac:[0,1],turn_speed:[0,1],back_speed:[0,1],
min_duty:[0,1],max_duty:[0,1],accel:[0.2,5],decel:[0.5,15],trim:[-0.3,0.3]},
Bumpers:{near_frac:[0.1,1],still_motion:[0,10,0.1],still_time:[0.2,3],arm_time:[0,2]},
Step:{step_mode:[0,1,1],forward_max:[0.5,15],stop_frac:[0.5,1.2],peek_time:[0.1,2],peek_wide:[1,4],peek_far:[1,6],peek_good:[1,1.6],peek_blur:[0,1],fwd_aborts:[1,8,1],
back_step:[0.1,1.5],settle_time:[0.1,2],settle_discard:[0,1],step_still:[0,15],stuck_steps:[1,6,1],
max_peeks:[1,8,1],max_recoveries:[1,10,1]},
Safety:{watchdog_s:[0.1,2],reverse_dwell:[0,1],max_turn:[0.3,5],back_time:[0,2],extra_turn:[0,1],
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
if(s.drive){dbox.style.display='';const d=s.drive;manualOn=d.manual;pad.style.display=manualOn?'':'none';
man.textContent=manualOn?'EXIT MANUAL':'MANUAL';if(!manualOn)release();
drv.textContent=(d.manual?'MANUAL':d.enabled?'RUNNING':'STOPPED')+
`  ${d.state} ${d.phase}  duty L ${d.duty[0]} R ${d.duty[1]}`+(d.watchdog?'  WATCHDOG: no vision!':'')+(d.bump?'  BUMP '+d.bump+' '+d.bump_reason:'')+`  near ${d.near} motion ${d.motion} step-change ${d.step_change}`+(d.halt?'  HALTED: '+d.halt:'');
drv.style.color=d.watchdog?'#f87171':d.enabled?'#4ade80':'#aaa'}
if(s.fan!=null){fanbox.style.display='';fanlvl.textContent=s.fan+'%'}
const pw=s.power||{};pwr.textContent=pw.undervolt_now?'UNDER-VOLTAGE NOW: Pi power is sagging!':
pw.undervolt_seen?'Under-voltage happened since boot (check Pi power supply)':'';
if(s.air){const v=s.air.values,f=(x,u,d=1)=>x==null?'--':x.toFixed(d)+u;
air.textContent='AIR  '+(v?`PM2.5 ${f(v.pm2_5,' ug/m3')}  PM10 ${f(v.pm10,' ug/m3')}  CO2 ${v.co2==null?'--':v.co2+' ppm'}  `+
`RH ${f(v.rh,'%')}  T ${f(v.temp,' C')}  (PM1 ${f(v.pm1,'')} PM4 ${f(v.pm4,'')})`:'')+(s.air.error?'  ['+s.air.error+']':'');
air.style.color=!v?'#aaa':v.pm2_5>35||v.co2>1500?'#f87171':v.pm2_5>12||v.co2>1000?'#facc15':'#4ade80'}}),300);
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
    if fan:
        out["fan"] = fan.level
    if air:
        out["air"] = air.status()
    if drive:
        out["drive"] = dict(enabled=drive.enabled, state=pilot.state,
                             duty=[round(d, 2) for d in drive.duty],
                            heading=round(drive.heading, 2),
                            watchdog=drive.enabled and drive.watchdog_tripped(),
                            bump=drive.bump, bump_reason=vbump.reason if vbump else "",
                            near=round(r.near, 2), motion=round(r.motion, 1), phase=pilot.phase,
                            step_change=None if pilot.step_change is None else round(pilot.step_change, 1),
                            halt=last_halt, manual=manual["on"])
    return jsonify(out)


@app.route("/learn_floor", methods=["POST"])
def learn_floor():
    nav.learn_floor()
    print(f"{time.strftime('%H:%M:%S')}  FLOOR model re-learned", flush=True)
    return jsonify(ok=True)


@app.route("/photo.jpg")
def photo_jpg():
    """Full-resolution camera frame (no overlays), for the BeeBreezy backend's PURIFY photos."""
    f = cam.read_full()
    ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90]) if f is not None else (False, None)
    return Response(jpg.tobytes() if ok else b"", mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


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
    manual["on"] = False
    drive.bump_guard = True
    if on:
        global last_halt
        last_halt = ""
        nav.learn_floor()
    drive.enable(on)
    print(f"{time.strftime('%H:%M:%S')}  DRIVE {'START' if on else 'STOP'}", flush=True)
    return jsonify(enabled=drive.enabled)


@app.route("/fan", methods=["POST"])
def fan_ctl():
    """?level=0..100 (0 = off)."""
    if not fan:
        return jsonify(error="no fan (start with --drive gpio, or --fan-pin was off)"), 400
    try:
        level = float(request.args.get("level", ""))
    except ValueError:
        return jsonify(error="level must be a number 0-100"), 400
    if not 0 <= level <= 100:
        return jsonify(error="level must be 0-100"), 400
    applied = fan.set(level)
    print(f"{time.strftime('%H:%M:%S')}  FAN {applied}%", flush=True)
    return jsonify(fan=applied)


@app.route("/manual", methods=["POST"])
def manual_ctl():
    """?on=1|0 enter/leave manual mode, ?dir=F|B|L|R|S drive while held, ?speed=0..1."""
    if not drive:
        return jsonify(error="start the server with --drive gpio or --drive dry"), 400
    if "speed" in request.args:
        try:
            manual["speed"] = min(1.0, max(0.0, float(request.args["speed"])))
        except ValueError:
            return jsonify(error="speed: not a number"), 400
    if "on" in request.args:
        on = request.args["on"] == "1"
        manual.update(on=on, l=0.0, r=0.0)
        drive.bump_guard = not on     # manual driving overrides the bumpers
        pilot.reset()
        drive.enable(on)
        print(f"{time.strftime('%H:%M:%S')}  MANUAL {'ON' if on else 'OFF'}", flush=True)
    d = request.args.get("dir")
    if d and manual["on"]:
        s = manual["speed"]
        manual["l"], manual["r"] = {"F": (s, s), "B": (-s, -s), "L": (-s, s), "R": (s, -s)}.get(d, (0.0, 0.0))
        manual["t"] = time.monotonic()
    return jsonify(manual=manual["on"], speed=manual["speed"], enabled=drive.enabled,
                   left=manual["l"], right=manual["r"])


def param_groups():
    return [nav.p] + ([pilot.p, drive.p] if drive else []) + ([vbump.p] if vbump else [])


# Hard limits for safety-relevant parameters; anything else must just be a finite number.
LIMITS = {"min_duty": (0.0, 0.8), "max_duty": (0.0, 0.8), "accel": (0.2, 5.0), "decel": (0.5, 15.0),
          "watchdog_s": (0.1, 2.0), "reverse_dwell": (0.0, 1.0), "trim": (-0.3, 0.3),
          "max_speed": (0.0, 1.0), "turn_speed": (0.0, 1.0), "back_speed": (0.0, 1.0)}


@app.route("/params", methods=["GET", "POST"])
def params():
    import math
    for k, v in request.args.items():
        try:
            val = float(v)
        except ValueError:
            return jsonify(error=f"{k}: not a number"), 400
        if not math.isfinite(val):
            return jsonify(error=f"{k}: not finite"), 400
        lo, hi = LIMITS.get(k, (-1e9, 1e9))
        val = min(hi, max(lo, val))
        for p in param_groups():
            if hasattr(p, k):
                setattr(p, k, type(getattr(p, k))(val))
    if drive and drive.p.min_duty > drive.p.max_duty:
        drive.p.min_duty = drive.p.max_duty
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
    if air:
        threading.Thread(target=air_logger, daemon=True).start()
    app.run(host="0.0.0.0", port=args.port, threaded=True)
