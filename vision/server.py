"""Live view + tuning for the navigation vision.

Run on the Pi:   python3 vision/server.py
Open in browser: http://<pi-ip>:8000
"""
import argparse
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

from camera import Camera
from floor_nav import FloorNav, NavParams

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="0", help="camera index or video file")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--record", help="also save raw frames to this .avi file (replay with --src)")
ap.add_argument("--log", choices=["change", "all", "off"], default="change",
                help="print nav decisions: on change (default), every 0.5 s, or never")
args = ap.parse_args()

CMD_TEXT = {"F": "FORWARD   ^", "L": "TURN LEFT <", "R": "TURN RIGHT>", "B": "BACK UP   v"}


def log_decision(r, fps):
    print(f"{time.strftime('%H:%M:%S')}  {CMD_TEXT[r.cmd]}   "
          f"free floor  L={r.left:5.0f}  C={r.center:5.0f}  R={r.right:5.0f}   "
          f"raw {r.raw_cmd}   {fps:4.1f} fps",
          flush=True)

cam = Camera(int(args.src) if args.src.isdigit() else args.src)
nav = FloorNav(NavParams())
state = {"jpeg": None, "result": None, "fps": 0.0}
lock = threading.Lock()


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
        if last is not None:
            dt = now - last
            avg_dt = dt if avg_dt is None else 0.9 * avg_dt + 0.1 * dt
        last = now
        fps = 1.0 / avg_dt if avg_dt else 0.0
        if (args.log == "change" and r.cmd != last_cmd) or (args.log == "all" and now - last_log >= 0.5):
            log_decision(r, fps)
            last_cmd, last_log = r.cmd, now
        view = nav.draw(frame, r, fps)
        both = np.hstack([view, cv2.cvtColor(r.edges, cv2.COLOR_GRAY2BGR)])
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
            state["fps"] = fps


app = Flask(__name__)

PAGE = """<!doctype html><html><head><title>HTH Nav</title>
<style>body{font-family:sans-serif;background:#111;color:#eee}img{width:100%;max-width:960px}
label{display:inline-block;width:130px}input{width:300px}</style></head><body>
<h2>Floor-nav live view <span id=cmd></span></h2>
<img id=view><div id=ctl></div>
<script>
function next(){const i=new Image();i.onload=()=>{view.src=i.src;setTimeout(next,50)};
i.onerror=()=>setTimeout(next,500);i.src='/snapshot.jpg?t='+Date.now()}
next();
const P={canny_lo:[0,255],canny_hi:[0,255],blur:[1,21],step:[1,16],ignore_bottom:[0,120],
forward_frac:[0,1],blocked_frac:[0,1],smooth_alpha:[0,1],hysteresis:[0,0.3],turn_margin:[0,60],
hold_frames:[1,15]};
fetch('/params').then(r=>r.json()).then(p=>{for(const k in P){const [a,b]=P[k];
const s=(b<=1)?0.01:1;ctl.innerHTML+=`<div><label>${k}</label><input type=range min=${a} max=${b}
step=${s} value=${p[k]} oninput="this.nextElementSibling.textContent=this.value;
fetch('/params?${k}='+this.value,{method:'POST'})"><span>${p[k]}</span></div>`}});
setInterval(()=>fetch('/status').then(r=>r.json()).then(s=>cmd.textContent=
`-> ${s.cmd}${s.raw_cmd&&s.raw_cmd!==s.cmd?' (raw '+s.raw_cmd+')':''}  (L ${s.left} C ${s.center} R ${s.right}, ${s.fps} fps)`),300);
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
    return jsonify(cmd=r.cmd, raw_cmd=r.raw_cmd, left=round(r.left), center=round(r.center),
                   right=round(r.right), fps=round(fps, 1))


@app.route("/params", methods=["GET", "POST"])
def params():
    p = nav.p
    for k, v in request.args.items():
        if hasattr(p, k):
            setattr(p, k, type(getattr(p, k))(float(v)))
    return jsonify(vars(p))


if __name__ == "__main__":
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print(f"Live view: http://localhost:{args.port}   (Ctrl+C to stop)", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    app.run(host="0.0.0.0", port=args.port, threaded=True)
