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


@dataclass
class NavResult:
    cmd: str
    left: float
    center: float
    right: float
    free: np.ndarray = field(repr=False)
    edges: np.ndarray = field(repr=False)


class FloorNav:
    def __init__(self, params: NavParams | None = None):
        self.p = params or NavParams()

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
        left, center, right = (float(free[:n].mean()),
                               float(free[n:2 * n].mean()),
                               float(free[2 * n:].mean()))

        if center > h * p.forward_frac:
            cmd = "F"
        elif max(left, right) < h * p.blocked_frac:
            cmd = "B"
        elif left > right:
            cmd = "L"
        else:
            cmd = "R"
        return NavResult(cmd, left, center, right, free, edges)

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
        cv2.putText(out, f"{r.cmd}  L{r.left:.0f} C{r.center:.0f} R{r.right:.0f}  {fps:.0f}fps",
                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return out
