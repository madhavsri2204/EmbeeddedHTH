"""Bridge: lets the BeeBreezy backend (github.com/ecobee/hth-bee-breezy) run this robot.

The backend loads an "embedded module" with this contract (its README section 6):
    on_reading(callback)                              # callback(reading: dict), >= 1/s
    send_command(mode, fan=0, left=0, right=0) -> bool
This module implements it on top of our nav server (vision/server.py) over HTTP, because
the nav server already owns the camera, motors and SEN63C air sensor.

Run the backend with, in its .env:
    SERIAL_MODE=real
    REAL_SERIAL_MODULE=beebreezy_bridge
    SENSOR_PROFILE=pm
and PYTHONPATH including this folder (EmbeeddedHTH/vision).

Mapping:
    PATROL / SEEK  -> nav server autonomous driving (START)
    STOP           -> nav server STOP
    PURIFY         -> robot stops, fan at the requested level (100 by default)
    MANUAL l, r    -> nav server manual mode; the held direction is re-sent every 120 ms
    send_setting   -> fan level, speed (slow/normal/fast), auto-purify settings, learn floor
State is reported back as PATROL / PURIFY / STOP / MANUAL, also when someone uses the
nav server's own web page. While patrolling, the robot enters PURIFY on its own as soon as
ANY reading reaches its trigger (BRIDGE_PURIFY_PM1 / _PM25 / _PM4 / _PM10 / _CO2; 0 = off):
it stops, runs the fan at 100%, the backend takes a photo and asks the AI. Patrol resumes
once every reading has stayed below PURIFY_CLEAR x its trigger for BRIDGE_PURIFY_CLEAR_S
(and the purify ran at least BRIDGE_PURIFY_MIN_S).

Photos: the nav server holds the only camera handle, so on import this module makes the
backend's Camera fetch full-resolution frames from the nav server's /photo.jpg instead.
"""
import json
import logging
import os
import tempfile
import threading
import time
import urllib.request

log = logging.getLogger(__name__)

NAV_URL = os.environ.get("NAV_URL", "http://127.0.0.1:8000")
# Auto-purify triggers per reading (same defaults as the backend's air alerts); 0 = off.
PURIFY_TRIGGERS = {
    "pm1": float(os.environ.get("BRIDGE_PURIFY_PM1", "25")),      # ug/m3
    "pm2_5": float(os.environ.get("BRIDGE_PURIFY_PM25", "25")),
    "pm4": float(os.environ.get("BRIDGE_PURIFY_PM4", "40")),
    "pm10": float(os.environ.get("BRIDGE_PURIFY_PM10", "50")),
    "co2": float(os.environ.get("BRIDGE_PURIFY_CO2", "2000")),    # ppm
}
PURIFY_MIN_S = float(os.environ.get("BRIDGE_PURIFY_MIN_S", "20"))     # shortest auto-purify
PURIFY_CLEAR_S = float(os.environ.get("BRIDGE_PURIFY_CLEAR_S", "10"))  # air clear this long -> patrol
PURIFY_CLEAR = 0.6      # "clear" = every reading below this fraction of its trigger
SPEEDS = {"slow": 0.25, "normal": 0.3, "fast": 0.45}     # SET_SPEED -> nav server max_speed
POLL_S = 1.0
MANUAL_RESEND_S = 0.12


def _http(path, method="GET", timeout=2.0):
    req = urllib.request.Request(NAV_URL + path, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _post(path):
    try:
        _http(path, "POST")
        return True
    except OSError as e:
        log.warning("nav server %s failed: %s", path, e)
        return False


class Bridge:
    def __init__(self):
        self._cb = None
        self._lock = threading.Lock()
        self._seq = 0
        self.mode = "STOP"            # what we report to the backend
        self.auto_purify = False      # PURIFY entered on our own (vs commanded)
        self.purify_since = 0.0
        self.clear_since = None
        self.manual_dir = None
        self._was_bumped = False
        self.fan = 0                  # fan level we last set
        self.fan_before_purify = 0
        self.speed_level = "normal"
        self.auto_enabled = True
        self.triggers = dict(PURIFY_TRIGGERS)
        self.purify_reason = ""
        self.purify_keys = set()      # readings that must come back down before patrol resumes
        self._stop = threading.Event()
        self._threads = []

    # ---- contract ----

    def on_reading(self, callback):
        self._cb = callback

    def send_command(self, mode, fan=0, left=0, right=0):
        with self._lock:
            if mode != "MANUAL":
                self.manual_dir = None
            if mode in ("PATROL", "SEEK"):
                if self.mode == "PURIFY":
                    self._set_fan(self.fan_before_purify)
                ok = _post("/drive?on=1")
                self.mode, self.auto_purify = "PATROL", False
            elif mode == "STOP":
                ok = _post("/drive?on=0")
                self._set_fan(0)                                     # STOP = stop moving, fan off
                self.mode, self.auto_purify = "STOP", False
            elif mode == "PURIFY":
                ok = _post("/drive?on=0")
                if self.mode != "PURIFY":
                    self.fan_before_purify = self.fan
                self._set_fan(fan or 100)
                self.mode, self.auto_purify, self.purify_since = "PURIFY", False, time.monotonic()
            elif mode == "MANUAL":
                ok = True
                if self.mode != "MANUAL":
                    ok = _post("/manual?on=1")
                speed = min(100, max(abs(left), abs(right))) / 100.0
                if speed > 0:
                    ok = _post(f"/manual?speed={speed:.2f}") and ok
                self.manual_dir = ("S" if left == 0 and right == 0 else "F" if left > 0 and right > 0 else
                                   "B" if left < 0 and right < 0 else "L" if left < right else "R")
                _post(f"/manual?dir={self.manual_dir}")
                self.mode, self.auto_purify = "MANUAL", False
            else:
                return False
            return ok

    def send_setting(self, name, value):
        """Setting commands from the backend (FAN, SET_SPEED, AUTO_PURIFY, LEARN_FLOOR)."""
        with self._lock:
            if name == "fan":
                return self._set_fan(value)
            if name == "speed":
                if value not in SPEEDS or not _post(f"/params?max_speed={SPEEDS[value]}"):
                    return False
                self.speed_level = value
                return True
            if name == "auto_purify":
                self.auto_enabled = value.get("enabled", self.auto_enabled)
                if "pm25" in value:
                    self.triggers["pm2_5"] = float(value["pm25"])
                log.info("auto-purify enabled=%s triggers=%s", self.auto_enabled, self.triggers)
                return True
            if name == "learn_floor":
                return _post("/learn_floor")
            return False

    def _set_fan(self, level):
        try:
            out = json.loads(_http(f"/fan?level={max(0, min(100, int(level)))}", "POST"))
        except (OSError, ValueError) as e:
            log.warning("fan command failed: %s", e)
            return False
        self.fan = out.get("fan", level)
        return True

    def start(self):
        self._stop.clear()
        for target in (self._poll_loop, self._manual_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self):
        self._stop.set()
        _post("/drive?on=0")
        self._set_fan(0)

    # ---- internals ----

    def _manual_loop(self):
        while not self._stop.is_set():
            d = self.manual_dir
            if d and d != "S":
                _post(f"/manual?dir={d}")
            self._stop.wait(MANUAL_RESEND_S)

    def _over(self, v, factor=1.0, keys=None):
        """Readings at or above factor x their trigger: {key: 'pm2_5 180>=25'}; {} = air OK."""
        if not v:
            return {}
        return {k: f"{k} {v[k]:g}>={t * factor:g}" for k, t in self.triggers.items()
                if t > 0 and (keys is None or k in keys) and v.get(k) is not None and v[k] >= t * factor}

    def _reconcile(self, st):
        """Follow changes made outside the backend (web page buttons, HALT) and auto-purify."""
        d = st.get("drive") or {}
        air = (st.get("air") or {}).get("values")
        now = time.monotonic()
        with self._lock:
            if d.get("manual"):
                if self.mode != "MANUAL":
                    self.mode, self.auto_purify = "MANUAL", False
            elif self.mode == "MANUAL":
                self.mode, self.manual_dir = ("PATROL" if d.get("enabled") else "STOP"), None
            elif self.mode == "PATROL" and not d.get("enabled"):
                self.mode = "STOP"                                   # stopped / halted on the robot
            elif self.mode == "STOP" and d.get("enabled"):
                self.mode = "PATROL"                                 # START pressed on the robot page
            elif self.mode == "PURIFY" and d.get("enabled"):
                self.mode, self.auto_purify = "PATROL", False        # someone restarted driving

            bad = self._over(air)
            if self.mode == "PATROL" and self.auto_enabled and bad:
                _post("/drive?on=0")
                self.fan_before_purify = self.fan
                self._set_fan(100)
                self.mode, self.auto_purify, self.purify_since, self.clear_since = "PURIFY", True, now, None
                self.purify_reason = ", ".join(bad.values())
                self.purify_keys = set(bad)
                log.info("Air is bad (%s): stopping to PURIFY", self.purify_reason)
            elif self.mode == "PURIFY" and self.auto_purify:
                # Clear = the readings that went bad are back below PURIFY_CLEAR x trigger (the others
                # may sit anywhere under their trigger, e.g. office CO2 at 1250 with a 2000 trigger).
                self.purify_keys |= set(bad)
                if self._over(air, PURIFY_CLEAR, self.purify_keys):
                    self.clear_since = None
                elif self.clear_since is None:
                    self.clear_since = now
                elif now - self.purify_since >= PURIFY_MIN_S and now - self.clear_since >= PURIFY_CLEAR_S:
                    _post("/drive?on=1")
                    self._set_fan(self.fan_before_purify)
                    self.mode, self.auto_purify, self.purify_reason = "PATROL", False, ""
                    log.info("Air is clear again (%.0f s of purifying): back to PATROL", now - self.purify_since)

    def _reading(self, st):
        d = st.get("drive") or {}
        v = (st.get("air") or {}).get("values") or {}
        bumped = d.get("bump") is not None
        bump_edge = bumped and not self._was_bumped
        self._was_bumped = bumped
        self._seq += 1
        reading = {"seq": self._seq, "state": self.mode, "bump": bump_edge,
                   "temp_c": v.get("temp"), "hum_pct": v.get("rh"),
                   "pm1_0": v.get("pm1"), "pm2_5": v.get("pm2_5"), "pm4_0": v.get("pm4"),
                   "pm10": v.get("pm10"), "co2_ppm": v.get("co2"),
                   "nav_state": d.get("state"), "nav_halt": d.get("halt") or None,
                   "fan": st.get("fan", self.fan), "speed_level": self.speed_level,
                   "auto_purify_enabled": self.auto_enabled, "auto_purify_pm25": self.triggers["pm2_5"],
                   "purify_reason": self.purify_reason or None,
                   "fw": "nav-bridge-1"}
        return {k: val for k, val in reading.items() if val is not None or k in ("nav_halt",)}

    def _poll_loop(self):
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                st = json.loads(_http("/status"))
            except (OSError, ValueError) as e:
                log.warning("nav server unreachable: %s", e)   # no reading -> backend marks robot offline
            else:
                if st.get("drive"):
                    self._reconcile(st)
                    if self._cb:
                        try:
                            self._cb(self._reading(st))
                        except Exception:
                            log.exception("reading callback raised")
            self._stop.wait(max(0.0, POLL_S - (time.monotonic() - t0)))


def _patch_backend_camera():
    """Make the backend's Camera take photos from the nav server instead of opening the device."""
    try:
        from backend import camera as bc
    except ImportError:
        return

    def capture_sharpest(self):
        import cv2
        import numpy as np
        frames = []
        for _ in range(bc.CAPTURE_FRAMES):
            try:
                buf = np.frombuffer(_http("/photo.jpg", timeout=3.0), np.uint8)
                f = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
            except OSError as e:
                raise bc.CameraError(f"nav server photo failed: {e}") from e
            if f is not None:
                frames.append(f)
            time.sleep(0.12)
        best, score = bc.pick_sharpest(frames)
        h, w = best.shape[:2]
        if w > self._max_width:
            best = cv2.resize(best, (self._max_width, int(round(h * self._max_width / w))),
                              interpolation=cv2.INTER_AREA)
        fd, path = tempfile.mkstemp(prefix="beebreezy-", suffix=".jpg")
        os.close(fd)
        if not cv2.imwrite(path, best, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise bc.CameraError("Failed to encode JPEG")
        return path, score

    bc.Camera.capture_sharpest = capture_sharpest
    bc.Camera.close = lambda self: None
    log.info("Backend camera now uses %s/photo.jpg", NAV_URL)


_patch_backend_camera()
_bridge = Bridge()
on_reading = _bridge.on_reading
send_command = _bridge.send_command
send_setting = _bridge.send_setting
start = _bridge.start
stop = _bridge.stop
