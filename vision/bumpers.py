"""Front bumpers: real limit switches, or virtual ones inferred from the camera.

Limit switch wiring (optional): COM -> GND, NO -> GPIO. Pressed reads low.
    Left = GPIO17 (pin 11), Center = GPIO27 (pin 13), Right = GPIO22 (pin 15)
Unwired pins read high (not pressed), so this is safe to enable before wiring.
"""
from collections import deque
from dataclasses import dataclass


class Bumpers:
    NAMES = ("L", "C", "R")

    def __init__(self, pins=(17, 27, 22), chip=0):
        import lgpio
        self.lg = lgpio
        self.h = lgpio.gpiochip_open(chip)
        self.pins = pins
        for p in pins:
            lgpio.gpio_claim_input(self.h, p, lgpio.SET_PULL_UP)

    def pressed(self):
        return tuple(self.lg.gpio_read(self.h, p) == 0 for p in self.pins)

    def hit(self):
        """'C', 'L' or 'R' for the pressed bumper (center wins), else None."""
        l, c, r = self.pressed()
        return "C" if c or (l and r) else "L" if l else "R" if r else None

    def close(self):
        for p in self.pins:
            self.lg.gpio_free(self.h, p)
        self.lg.gpiochip_close(self.h)


@dataclass
class VirtualBumperParams:
    near_frac: float = 0.5      # bump if this much of the strip in front of the robot isn't floor
    still_motion: float = 2.5   # median image change below this counts as "not moving"
    still_time: float = 0.6     # s of driving forward with a frozen image = stuck
    arm_time: float = 0.5       # s of forward driving before the stuck check starts (ramp-up)


class VirtualBumpers:
    """Bumpers without switches: infer a collision from the camera.

    - Contact: the strip right in front of the robot stops looking like floor.
    - Stuck: the motors drive forward but the image hasn't changed for still_time s.
    Call update() once per vision frame; Drive reads hit() like real bumpers.
    """

    def __init__(self, params=None):
        self.p = params or VirtualBumperParams()
        self._hit = None
        self.reason = ""
        self._fwd_since = None
        self._still_since = None
        self._contacts = []
        self._motion = deque(maxlen=9)  # ~0.5 s of frames; median ignores single noisy frames
        self.want_relearn = False

    def update(self, r, forward, now):
        p = self.p
        self._fwd_since = (self._fwd_since or now) if forward else None
        self._motion.append(r.motion)
        moving = sorted(self._motion)[len(self._motion) // 2] >= p.still_motion
        self._still_since = None if moving or not forward else (self._still_since or now)
        armed = forward and now - self._fwd_since >= p.arm_time
        if r.near >= p.near_frac:
            if self._hit is None:
                # 3 contacts in 8 s usually means the floor itself changed (rug, tile), not 3 obstacles.
                self._contacts = [t for t in self._contacts if now - t < 8] + [now]
                if len(self._contacts) >= 3:
                    self.want_relearn, self._contacts = True, []
            self._hit, self.reason = "C", f"contact ({r.near:.0%} of the strip in front is not floor)"
        elif armed and self._still_since is not None and now - self._still_since >= p.still_time:
            self._hit, self.reason = "C", f"stuck (image frozen, motion {r.motion:.1f})"
            self._still_since = None
        else:
            self._hit, self.reason = None, ""

    def hit(self):
        return self._hit

    def close(self):
        pass
