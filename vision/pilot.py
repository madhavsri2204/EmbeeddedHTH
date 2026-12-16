"""Turns vision results into wheel speeds.

Default: cautious stop-and-go (step_mode). Each cycle the robot stands still for settle_time
so the camera gets sharp frames and the smoothing settles, then makes ONE decision and moves
for one short step:
    path clear (fresh, settled)     -> FWD   one forward step; stops mid-step the moment the
                                             path stops looking clear or contact is seen
    path blocked                    -> TURN  one pivot step toward the more open side; the side
                                             is kept for the episode and flipped after flip_after
                                             steps; HALT after max_turn_steps
    contact (bumper) or stuck       -> BACK  one reverse step, then bump_turn_steps TURN steps away;
                                             HALT after max_recoveries without a good forward step
    HALT                            -> motors off until START is pressed again
"Stuck" = the settled image barely changed over two forward steps in a row.

The older continuous mode (step_mode = False) is kept for comparison: it drives while looking,
AVOID pivots toward the open side (flipping side after max_turn s), BACKUP when boxed in.
"""
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class PilotParams:
    max_speed: float = 0.3      # forward speed cap, 0..1 (1 = MotorParams.max_duty)
    min_auto: float = 0.35      # slowest auto speed, as a fraction of max_speed
    full_frac: float = 0.8      # center free height (fraction of image) for full speed
    turn_speed: float = 0.45    # pivot speed, 0..1
    back_speed: float = 0.4
    # Stop-and-go (default)
    step_mode: bool = True
    step_time: float = 0.4      # s per forward step
    turn_step: float = 0.3      # s per pivot step
    back_step: float = 0.35     # s per reverse step
    settle_time: float = 0.6    # s standing still before each decision
    settle_discard: float = 0.2  # s of the settle ignored by vision (wheels still stopping)
    step_still: float = 3.0     # settled-image change below this after a forward step = no progress
    bump_turn_steps: int = 2    # pivot steps away after a contact
    flip_after: int = 8         # pivot steps before trying the other side
    max_turn_steps: int = 16    # pivot steps in one episode before HALT
    max_recoveries: int = 4     # contacts/stuck in a row before HALT
    # Continuous mode only
    back_time: float = 0.6      # s
    extra_turn: float = 0.4     # s to keep turning after the center looks clear
    max_turn: float = 1.5       # s of AVOID before trying the other side


class Pilot:
    def __init__(self, drive, nav_params, params=None):
        self.drive = drive
        self.np = nav_params
        self.p = params or PilotParams()
        self.reset()

    def reset(self):
        self.state = "FWD" if self.p.step_mode else "CRUISE"
        self.side = "L"
        self.t0 = 0.0
        self.clear_since = None
        self.phase = "SETTLE"
        self.phase_t = None
        self.move_len = 0.0
        self.last_out = (0.0, 0.0)
        self.ref_tiny = None
        self.moved_fwd = False
        self.low_change = 0
        self.step_change = None     # image change over the last forward step (for tuning)
        self.turn_steps = 0
        self.pending_turn = 0
        self.recoveries = 0
        self.halt_reason = ""
        self.stuck_reason = ""
        self.just_settled = False
        self._reset_pending = False
        self.drive.reset_heading()

    def auto_speed(self, center, h):
        lo, hi = h * self.np.forward_frac, h * self.p.full_frac
        k = 0.0 if hi <= lo else max(0.0, min(1.0, (center - lo) / (hi - lo)))
        return self.p.max_speed * (self.p.min_auto + (1 - self.p.min_auto) * k)

    def update(self, r, h, now=None, bump=None):
        """r: NavResult, h: usable image height, bump: contact 'L'/'C'/'R' or None.
        Returns (left, right) wheel speeds."""
        now = time.monotonic() if now is None else now
        if self.p.step_mode:
            return self._step_update(r, h, now, bump)
        return self._continuous_update(r, h, now, bump)

    # ---------------- stop-and-go ----------------

    def _pivot(self, side):
        t = self.p.turn_speed
        return (-t, t) if side == "L" else (t, -t)

    def _halt(self, reason):
        self.state, self.halt_reason = "HALT", reason

    def _step_update(self, r, h, now, bump):
        p = self.p
        self.just_settled = False
        if self.state == "HALT":
            return 0.0, 0.0
        if self.phase_t is None:
            self.phase_t = now

        if self.phase == "MOVE":
            forward = self.last_out[0] > 0 and self.last_out[1] > 0
            veto = forward and (bump is not None or r.raw_cmd != "F")
            if veto or now - self.phase_t >= self.move_len:
                self.phase, self.phase_t, self._reset_pending = "SETTLE", now, True
                return 0.0, 0.0
            return self.last_out

        elapsed = now - self.phase_t
        if self._reset_pending and elapsed >= p.settle_discard:
            self.just_settled, self._reset_pending = True, False   # caller resets vision smoothing
        if elapsed < p.settle_time:
            return 0.0, 0.0

        out, length = self._decide(r, h, bump)
        self.moved_fwd = out[0] > 0 and out[1] > 0
        self.ref_tiny = r.tiny
        self.last_out, self.move_len = out, length
        self.phase, self.phase_t = "MOVE", now
        return out

    def _decide(self, r, h, bump):
        p = self.p
        self.stuck_reason = ""
        stuck = False
        if self.moved_fwd and self.ref_tiny is not None and r.tiny is not None:
            self.step_change = float(np.abs(r.tiny - self.ref_tiny).mean())
            self.low_change = self.low_change + 1 if self.step_change < p.step_still else 0
            stuck = self.low_change >= 2
            if stuck:
                self.stuck_reason = f"stuck (image changed only {self.step_change:.1f} over 2 forward steps)"
            elif bump is None and self.step_change >= p.step_still:
                self.recoveries = 0             # a forward step that really moved: recovered

        if bump is not None or stuck:
            self.recoveries += 1
            self.low_change = 0
            if self.recoveries > p.max_recoveries:
                self._halt(f"{self.recoveries - 1} recoveries in a row failed")
                return (0.0, 0.0), 0.0
            self.side = {"L": "R", "R": "L"}.get(bump, "L" if r.left > r.right else "R")
            self.pending_turn, self.turn_steps = p.bump_turn_steps, 0
            self.state = "BACK"
            return (-p.back_speed, -p.back_speed), p.back_step

        if self.pending_turn > 0:
            self.pending_turn -= 1
            self.state = "TURN"
            return self._pivot(self.side), p.turn_step

        if r.cmd == "F":
            self.turn_steps = 0
            self.state = "FWD"
            v = self.auto_speed(r.center, h)
            return (v, v), p.step_time

        if self.turn_steps == 0:
            self.side = r.cmd if r.cmd in ("L", "R") else ("L" if r.left > r.right else "R")
        self.turn_steps += 1
        if self.turn_steps > p.max_turn_steps:
            self._halt(f"no clear path after {p.max_turn_steps} turning steps")
            return (0.0, 0.0), 0.0
        if self.turn_steps == p.flip_after + 1:
            self.side = "R" if self.side == "L" else "L"
        self.state = "TURN"
        return self._pivot(self.side), p.turn_step

    # ---------------- continuous ----------------

    def _go(self, state, now):
        self.state, self.t0, self.clear_since = state, now, None

    def _continuous_update(self, r, h, now, bump):
        p, s, clear = self.p, self.state, r.cmd == "F"
        if bump and s not in ("BACKUP",):
            self.side = {"L": "R", "R": "L"}.get(bump, "L" if r.left > r.right else "R")
            self._go("BACKUP", now)
        elif s == "BACKUP":
            if now - self.t0 >= p.back_time:
                self._go("AVOID", now)
        elif s == "CRUISE":
            if r.cmd == "B":
                self.side = "L" if r.left > r.right else "R"
                self._go("BACKUP", now)
            elif not clear:
                self.side = r.cmd
                self._go("AVOID", now)
        elif s == "AVOID":
            if now - self.t0 >= p.max_turn:
                self.side = "R" if self.side == "L" else "L"
                self._go("AVOID", now)
            elif not clear:
                self.clear_since = None
            elif self.clear_since is None:
                self.clear_since = now
            elif now - self.clear_since >= p.extra_turn:
                self._go("CRUISE", now)

        s = self.state
        if s == "CRUISE":
            v = self.auto_speed(r.center, h)
            return v, v
        if s == "AVOID":
            return self._pivot(self.side)
        if s == "BACKUP":
            return -p.back_speed, -p.back_speed
        return 0.0, 0.0
