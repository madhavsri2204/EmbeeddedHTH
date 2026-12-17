"""Free-floor navigation from edges + floor appearance.

For each image column, scan up from the bottom until the first obstacle pixel.
That height approximates how much free floor lies ahead in that direction.

Obstacle pixels are edges (outlines) OR pixels whose color doesn't match the floor.
Edges alone miss large plain surfaces (a box or wall right in front of the robot has no
edges inside it), so the floor's color is learned from the strip just in front of the
robot and anything that looks different counts as an obstacle.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class NavParams:
    canny_lo: int = 11         # sensitive edges catch soft wall/floor lines; blur hides floor speckle
    canny_hi: int = 56
    blur: int = 11              # odd kernel size
    step: int = 3               # column sampling step (px)
    ignore_bottom: int = 0      # px at bottom to skip (robot body / bumper in view)
    ignore_top: int = 60        # px at the top to ignore: obstacles that far away don't matter yet
                                #   (a column clear up to this line counts as fully clear)
    forward_frac: float = 0.35  # corridor free height above this -> go forward. Perspective squeezes
                                #   distance near the horizon: with a level camera the far wall sits
                                #   near mid-image, so 0.5 would demand the whole room be clear
    corridor_frac: float = 0.5  # width of the robot's path at the bottom of the image (centered)
    corridor_top: float = 0.2   # path width at the top of the image: the path narrows with
                                #   distance (perspective), so far-away side objects don't block
    corridor_min_cols: int = 2  # obstacles at least this many sampled columns wide block the path
    blocked_frac: float = 0.20  # all sides below this -> back up
    # Smoothing (see FloorNav.process)
    smooth_alpha: float = 0.4   # EMA weight of the newest frame for L/C/R (1 = no smoothing)
    hysteresis: float = 0.05    # extra fraction of height needed to enter/leave F or B
    turn_margin: int = 15       # px the other side must win by to flip L <-> R
    hold_frames: int = 3        # frames a new command must persist before it is output
    # Floor appearance
    use_color: bool = True
    color_thresh: float = 4.0   # color distance (in floor std-devs) above which it's not floor
    color_adapt: float = 0.03   # how fast the floor model follows slow lighting changes
    ref_frac: float = 0.15      # height of the reference strip (fraction of usable image)
    min_blob: int = 7           # ignore non-floor specks smaller than this (px)
    blank_std: float = 16.0     # image brightness spread below this = camera right against a plain
                                #   surface (open views measured 26+, pressed against a wall 8-11)


@dataclass
class NavResult:
    cmd: str                    # smoothed command (use this to drive)
    left: float                 # smoothed free heights
    center: float
    right: float
    free: np.ndarray = field(repr=False)
    edges: np.ndarray = field(repr=False)
    raw_cmd: str = ""           # this frame's decision before debounce
    nonfloor: np.ndarray | None = field(default=None, repr=False)
    near: float = 0.0           # fraction of the strip right in front of the robot that is not floor
    motion: float = 0.0         # mean change vs the previous frame (0 = image frozen)
    tiny: np.ndarray | None = field(default=None, repr=False)  # 80x60 blurred gray of this frame
    blank: bool = False         # view is featureless: treat as blocked right in front
    raw_center: float = 0.0     # this frame's corridor free height, before smoothing
    sharp: float = 0.0          # image sharpness (Laplacian variance); drops a lot with motion blur


class FloorNav:
    def __init__(self, params: NavParams | None = None):
        self.p = params or NavParams()
        self._floor = None
        self._near = 0.0
        self._prev_tiny = None
        self.adapt_enabled = True   # set False while moving so the floor model only learns when still
        self.reset()

    def reset(self):
        self._lcr = None
        self._cmd = None
        self._pending, self._pending_n = None, 0

    def learn_floor(self):
        """Forget the floor model; the next frame's reference strip becomes the floor."""
        self._floor = None

    # Lab variance floor. Carpet gets much brighter (and shifts hue a little) with distance because
    # of sheen at low viewing angles: real turf went L 82 -> 136, a/b +-8 from the near strip to
    # 1.5 m away. Edges still catch obstacles that happen to have floor-like colors.
    _MIN_VAR = np.array([1600.0, 16.0, 16.0], np.float32)

    def _fit(self, px):
        mean = px.mean(axis=0)
        cov = np.cov(px, rowvar=False) + np.diag(self._MIN_VAR)
        return mean, cov

    def _nonfloor(self, frame, usable_h, adapt=True):
        """Mask (full size) of pixels that don't look like the learned floor."""
        p = self.p
        small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        hs, ws = usable_h // 2, lab.shape[1]
        rh = max(2, int(hs * p.ref_frac))
        ref = lab[hs - rh:hs, int(ws * 0.3):int(ws * 0.7)].reshape(-1, 3)

        if self._floor is None:
            self._floor = self._fit(ref)
        mean, cov = self._floor
        icov = np.linalg.inv(cov)
        d = lab - mean
        dist2 = np.einsum("...i,ij,...j->...", d, icov, d)

        # Follow slow lighting changes, but only while the reference strip still looks like floor,
        # so an obstacle right in front of the robot can't be learned as floor.
        dref = ref - mean
        ref_dist2 = np.einsum("...i,ij,...j->...", dref, icov, dref)
        if adapt and np.median(ref_dist2) < (0.5 * p.color_thresh) ** 2:
            a = p.color_adapt
            m2, c2 = self._fit(ref)
            self._floor = ((1 - a) * mean + a * m2, (1 - a) * cov + a * c2)

        c0 = int(ws * (1 - p.corridor_frac) / 2)
        self._near = float((dist2[hs - rh:hs, c0:ws - c0] > p.color_thresh ** 2).mean())

        mask = (dist2 > p.color_thresh ** 2).astype(np.uint8) * 255
        k = max(1, p.min_blob // 2)
        if k > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)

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
        tiny = cv2.resize(gray, (80, 60), interpolation=cv2.INTER_AREA).astype(np.int16)
        motion = 0.0 if self._prev_tiny is None else float(np.abs(tiny - self._prev_tiny).mean())
        self._prev_tiny = tiny
        edges = cv2.Canny(gray, p.canny_lo, p.canny_hi)
        edges = cv2.dilate(edges, None)

        h = edges.shape[0] - p.ignore_bottom
        blank = float(tiny.std()) < p.blank_std
        nonfloor = self._nonfloor(frame, h, adapt=self.adapt_enabled and not blank) if p.use_color else None
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(small, cv2.CV_32F).var())
        obstacle = edges if nonfloor is None else cv2.bitwise_or(edges, nonfloor)
        top = max(0, min(h - 1, p.ignore_top))
        cols = obstacle[top:h, ::max(1, p.step)][::-1] > 0  # flipped: row 0 = bottom
        has_edge = cols.any(axis=0)
        free = np.where(has_edge, cols.argmax(axis=0), h).astype(np.float32)
        if blank:
            free[:] = 0.0       # no evidence of open floor: the camera is against something

        n = len(free) // 3
        # Center = how far the robot's whole path is clear, not the average of the middle third,
        # so an obstacle covering part of the path still counts.
        # Trapezoid path: an obstacle only counts if it lies inside the path at its height.
        W = edges.shape[1]
        dx = np.abs(np.arange(len(free)) * max(1, p.step) - W / 2)
        half = W / 2 * (p.corridor_frac + (p.corridor_top - p.corridor_frac) * free / max(1, h))
        in_path = dx <= W * p.corridor_frac / 2
        corridor = np.where(dx <= half, free, float(h))[in_path]
        if len(corridor) == 0:
            corridor = free[len(free) // 2:len(free) // 2 + 1]
        # Nearest obstacle that is at least corridor_min_cols wide (narrower dips are noise).
        k = max(1, min(p.corridor_min_cols, len(corridor)))
        widths = np.lib.stride_tricks.sliding_window_view(corridor, k).max(axis=1)
        center = float(widths.min())
        raw = np.array([free[:n].mean(), center, free[2 * n:].mean()])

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
        near = 1.0 if blank else (self._near if p.use_color else 0.0)
        return NavResult(self._cmd, left, center, right, free, edges, raw_cmd, nonfloor, near, motion, tiny, blank,
                         float(raw[1]), sharp)

    def debug_view(self, r: NavResult) -> np.ndarray:
        """Edges in white, not-floor pixels in red, reference strip outlined in yellow."""
        out = cv2.cvtColor(r.edges, cv2.COLOR_GRAY2BGR)
        if r.nonfloor is not None:
            out[r.nonfloor > 0] = np.maximum(out[r.nonfloor > 0], (0, 0, 200))
            h, w = out.shape[:2]
            uh = h - self.p.ignore_bottom
            rh = max(4, int(uh * self.p.ref_frac))
            cv2.rectangle(out, (int(w * 0.3), uh - rh), (int(w * 0.7), uh - 1), (0, 255, 255), 1)
        return out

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
        b, t = w * self.p.corridor_frac / 2, w * self.p.corridor_top / 2
        for sgn in (-1, 1):
            cv2.line(out, (int(w / 2 + sgn * b), base), (int(w / 2 + sgn * t), base - (h - self.p.ignore_bottom)),
                     (255, 0, 255), 1)
        if self.p.ignore_bottom:
            cv2.line(out, (0, base), (w, base), (0, 0, 255), 1)
        if self.p.ignore_top:
            cv2.line(out, (0, self.p.ignore_top), (w, self.p.ignore_top), (0, 165, 255), 1)
        raw = "" if r.raw_cmd in ("", r.cmd) else f" (raw {r.raw_cmd})"
        cv2.putText(out, f"{r.cmd}{raw}  L{r.left:.0f} C{r.center:.0f} R{r.right:.0f}  {fps:.0f}fps",
                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return out
