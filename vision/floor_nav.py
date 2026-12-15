"""Edge-based free-floor navigation.

For each image column, scan up from the bottom until the first edge is hit.
That height approximates how much free floor lies ahead in that direction.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class NavParams:
    canny_lo: int = 50
    canny_hi: int = 150
    blur: int = 7               # odd kernel size
    step: int = 4               # column sampling step (px)
    ignore_bottom: int = 0      # px at bottom to skip (robot body / bumper in view)
    forward_frac: float = 0.45  # center free height above this -> go forward
    blocked_frac: float = 0.20  # all sides below this -> back up
    # Smoothing (see FloorNav.process)
    smooth_alpha: float = 0.4   # EMA weight of the newest frame for L/C/R (1 = no smoothing)
    hysteresis: float = 0.05    # extra fraction of height needed to enter/leave F or B
    turn_margin: int = 15       # px the other side must win by to flip L <-> R
    hold_frames: int = 3        # frames a new command must persist before it is output


@dataclass
class NavResult:
    cmd: str                    # smoothed command (use this to drive)
    left: float                 # smoothed free heights
    center: float
    right: float
    free: np.ndarray = field(repr=False)
    edges: np.ndarray = field(repr=False)
    raw_cmd: str = ""           # this frame's decision before debounce


class FloorNav:
    def __init__(self, params: NavParams | None = None):
        self.p = params or NavParams()
        self.reset()

    def reset(self):
        self._lcr = None
        self._cmd = None
        self._pending, self._pending_n = None, 0

    def _decide(self, left, center, right, h):
        """Threshold rules with hysteresis around the currently active command."""
        p, cur = self.p, self._cmd
        hy = h * p.hysteresis
        fwd = h * p.forward_frac - (hy if cur == "F" else -hy if cur is not None else 0)
        blk = h * p.blocked_frac + (hy if cur == "B" else -hy if cur is not None else 0)
        if center > fwd:
            return "F"
        if max(left, right) < blk:
            return "B"
        if cur == "L" and right <= left + p.turn_margin:
            return "L"
        if cur == "R" and left <= right + p.turn_margin:
            return "R"
        return "L" if left > right else "R"

    def process(self, frame: np.ndarray) -> NavResult:
        p = self.p
        k = max(1, p.blur | 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (k, k), 0)
        edges = cv2.Canny(gray, p.canny_lo, p.canny_hi)
        edges = cv2.dilate(edges, None)

        h = edges.shape[0] - p.ignore_bottom
        cols = edges[:h, ::max(1, p.step)][::-1] > 0  # flipped: row 0 = bottom
        has_edge = cols.any(axis=0)
        free = np.where(has_edge, cols.argmax(axis=0), h).astype(np.float32)

        n = len(free) // 3
        raw = np.array([free[:n].mean(), free[n:2 * n].mean(), free[2 * n:].mean()])

        a = min(1.0, max(0.01, p.smooth_alpha))
        self._lcr = raw if self._lcr is None else a * raw + (1 - a) * self._lcr
        left, center, right = (float(v) for v in self._lcr)

        raw_cmd = self._decide(left, center, right, h)
        if self._cmd is None:
            self._cmd = raw_cmd
        elif raw_cmd == self._cmd:
            self._pending, self._pending_n = None, 0
        else:
            if raw_cmd == self._pending:
                self._pending_n += 1
            else:
                self._pending, self._pending_n = raw_cmd, 1
            if self._pending_n >= max(1, p.hold_frames):
                self._cmd = raw_cmd
                self._pending, self._pending_n = None, 0
        return NavResult(self._cmd, left, center, right, free, edges, raw_cmd)

    def draw(self, frame: np.ndarray, r: NavResult, fps: float = 0.0) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        step = max(1, self.p.step)
        base = h - 1 - self.p.ignore_bottom
        for i, f in enumerate(r.free):
            x = i * step
            cv2.line(out, (x, base), (x, base - int(f)), (0, 255, 0), 1)
        third = w // 3
        cv2.line(out, (third, 0), (third, h), (255, 255, 0), 1)
        cv2.line(out, (2 * third, 0), (2 * third, h), (255, 255, 0), 1)
        if self.p.ignore_bottom:
            cv2.line(out, (0, base), (w, base), (0, 0, 255), 1)
        raw = "" if r.raw_cmd in ("", r.cmd) else f" (raw {r.raw_cmd})"
        cv2.putText(out, f"{r.cmd}{raw}  L{r.left:.0f} C{r.center:.0f} R{r.right:.0f}  {fps:.0f}fps",
                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return out
