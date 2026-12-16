"""Turns vision results into wheel speeds: auto speed + timed detour around obstacles.

There is no gyro, so turning is measured by Drive.heading (integrated wheel speeds,
+ = turned left of the original path). Detour:
    CRUISE  --blocked-->  AVOID   pivot toward the more open side until the center has
                                  been clear for extra_turn s (margin for the robot's width)
    AVOID   --clear---->  PASS    drive forward for pass_time (obstacle depth is unknown)
    PASS    --timeout-->  RETURN  pivot back toward the original heading
    RETURN  --heading 0-> CRUISE  drive on, steering gently to hold the original heading
    RETURN  --blocked-->  AVOID   obstacle reappeared while turning back: not past it yet,
                                  so turn away again and drive further (up to max_retries,
                                  then accept the current heading as the new path)
    any     --boxed in--> BACKUP  reverse for back_time, then AVOID
    any     --bumper---> BUMP_BACK reverse, then BUMP_TURN: pivot away from the hit side for
                                  bump_turn s regardless of vision (it missed this obstacle)
AVOID is capped at max_turn s: if vision keeps seeing obstacles everywhere (false alarms),
the robot drives on and relies on the bumpers instead of spinning in place.
"""
import time
from dataclasses import dataclass


@dataclass
class PilotParams:
    max_speed: float = 0.6      # forward speed cap, 0..1 (1 = MotorParams.max_duty)
    min_auto: float = 0.35      # slowest auto speed, as a fraction of max_speed
    full_frac: float = 0.65     # center free height (fraction of image) for full speed
    turn_speed: float = 0.6     # pivot speed, 0..1
    back_speed: float = 0.5
    back_time: float = 0.6      # s
    extra_turn: float = 0.4     # s to keep turning after the center looks clear
    pass_time: float = 0.8      # s forward after avoiding, before turning back
    max_retries: int = 1        # re-avoid attempts before accepting the new heading
    max_turn: float = 1.5       # s: longest single AVOID pivot before driving on anyway
    bump_turn: float = 0.7      # s to pivot away after a bumper hit
    force_time: float = 1.2     # s to drive on (ignoring vision) after max_turn was hit
    heading_gain: float = 1.5   # how hard CRUISE steers back to the original heading
    detour: bool = True         # False = only avoid, never turn back


class Pilot:
    def __init__(self, drive, nav_params, params=None):
        self.drive = drive
        self.np = nav_params
        self.p = params or PilotParams()
        self.reset()

    def reset(self):
        """Back to CRUISE; the current direction becomes the path to hold."""
        self.state = "CRUISE"
        self.side = "L"
        self.t0 = 0.0
        self.clear_since = None
        self.retries = 0
        self.return_sign = 1
        self.forced = False
        self.drive.reset_heading()

    def _go(self, state, now, forced=False):
        self.state, self.t0, self.clear_since, self.forced = state, now, None, forced

    def auto_speed(self, center, h):
        lo, hi = h * self.np.forward_frac, h * self.p.full_frac
        k = 0.0 if hi <= lo else max(0.0, min(1.0, (center - lo) / (hi - lo)))
        return self.p.max_speed * (self.p.min_auto + (1 - self.p.min_auto) * k)

    def _transition(self, r, now, bump):
        p, heading = self.p, self.drive.heading
        clear, s = r.cmd == "F", self.state

        if bump and s not in ("BUMP_BACK", "BUMP_TURN"):
            self.side = {"L": "R", "R": "L"}.get(bump, "L" if r.left > r.right else "R")
            self._go("BUMP_BACK", now)
        elif s == "BUMP_BACK":
            if now - self.t0 >= p.back_time:
                self._go("BUMP_TURN", now)
        elif s == "BUMP_TURN":
            if now - self.t0 >= p.bump_turn:
                self.drive.reset_heading()
                self._go("CRUISE", now)
        elif r.cmd == "B" and s != "BACKUP":
            self._go("BACKUP", now)
        elif s == "CRUISE":
            if not clear:
                self.side, self.retries = r.cmd, 0
                self._go("AVOID", now)
        elif s == "AVOID":
            if now - self.t0 >= p.max_turn:
                self.drive.reset_heading()
                self._go("PASS", now, forced=True)
            elif not clear:
                self.clear_since = None
            elif self.clear_since is None:
                self.clear_since = now
            elif now - self.clear_since >= p.extra_turn:
                self._go("PASS", now)
        elif s == "PASS" and self.forced:
            if now - self.t0 >= p.force_time:
                self._go("CRUISE", now)
        elif s == "PASS":
            if not clear:
                self._go("AVOID", now)
            elif now - self.t0 >= p.pass_time:
                if p.detour and abs(heading) > 0.02:
                    self.return_sign = 1 if heading > 0 else -1
                    self._go("RETURN", now)
                else:
                    self._go("CRUISE", now)
        elif s == "RETURN":
            # Stop turning early by the distance the ramp needs to slow the pivot down.
            stop_ahead = 0.02 + p.turn_speed ** 2 / (2 * max(0.1, self.drive.p.decel))
            if heading * self.return_sign <= stop_ahead:
                self.retries = 0
                self._go("CRUISE", now)
            elif not clear:
                self.retries += 1
                if self.retries > p.max_retries:
                    self.drive.reset_heading()
                    self._go("CRUISE", now)
                else:
                    self.side = "L" if self.return_sign > 0 else "R"
                    self._go("AVOID", now)
        elif s == "BACKUP":
            if now - self.t0 >= p.back_time:
                self.side = "L" if r.left > r.right else "R"
                self._go("AVOID", now)

    def update(self, r, h, now=None, bump=None):
        """r: NavResult, h: usable image height, bump: bumper hit. Returns (left, right) speeds."""
        now = time.time() if now is None else now
        self._transition(r, now, bump)
        p, s = self.p, self.state
        t = p.turn_speed
        if s == "CRUISE":
            v = self.auto_speed(r.center, h)
            corr = 0.0
            if p.detour:
                corr = max(-0.4 * v, min(0.4 * v, p.heading_gain * self.drive.heading))
            return v + corr, v - corr
        if s == "PASS":
            v = self.auto_speed(r.center, h)
            return v, v
        if s in ("AVOID", "BUMP_TURN"):
            return (-t, t) if self.side == "L" else (t, -t)
        if s == "RETURN":
            return (t, -t) if self.return_sign > 0 else (-t, t)
        if s in ("BACKUP", "BUMP_BACK"):
            return -p.back_speed, -p.back_speed
        return 0.0, 0.0
