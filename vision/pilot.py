"""Turns vision results into wheel speeds.

Default: peek-and-go (step_mode). Decisions are made while standing still on sharp, settled
frames (settle_time); in between the robot moves continuously:

    path clear      -> FWD    drive forward continuously (auto speed). Stops at once when the raw
                              (unsmoothed) corridor score drops below stop_frac x the forward line
                              on 2 frames in a row, the smoothed command leaves F, something is very
                              close, the view is blank, there is contact, or forward_max s pass
    path blocked    -> PEEK   look left and right in place, nearest angles first: turn peek_time s
                              to the more open side, stop and check on sharp still frames, then
                              the same angle on the other side, then peek_wide x and peek_far x
                              further (better-looking side first). While turning it keeps watching
                              and stops early where the view clearly opens (peek_good). A clearly
                              open direction -> FWD at once; a barely clear one is remembered and
                              used if nothing better shows up.
                   -> BACK   nothing clear: reverse a little along the way it came, then peek
                              again around the most open direction seen
    contact / stuck -> BACK   one short reverse, then PEEK
    HALT                      after max_peeks peek rounds in a row without a good forward drive,
                              or max_recoveries contacts/stuck in a row; motors off until START
"Stuck" = the settled image barely changed over stuck_steps forward drives in a row (drives of
at least 1 s), or a peek turn that didn't change the image (the robot isn't really turning).
Peek angles are in pivot time because there is no gyro: Drive.heading integrates the wheel
speeds, so peek_time s at turn_speed is the same angle every time on the same floor.
The floor model only adapts while standing still (FloorNav.adapt_enabled, set by the server).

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
    full_frac: float = 0.6      # center free height (fraction of image) for full speed
    turn_speed: float = 0.45    # pivot speed, 0..1
    back_speed: float = 0.4
    # Peek-and-go (default)
    step_mode: bool = True
    forward_max: float = 3.0    # s of continuous forward before stopping to re-check
    stop_frac: float = 0.85     # FWD stops when the raw corridor score < this x the forward line
    peek_time: float = 0.5      # s of pivot for the first peek angle (tune to about 40-50 deg)
    peek_wide: float = 2.0      # then peeks this many times further ...
    peek_far: float = 3.0       # ... and this many times further (about 135 deg)
    peek_blur: float = 0.35     # while turning, ignore frames less sharp than this x the still view
    peek_good: float = 1.15     # a peek this far above the forward line goes at once; a barely
                                #   clear one is remembered and used only if nothing better shows up
    back_step: float = 0.35     # s per reverse step
    settle_time: float = 0.6    # s standing still before each decision
    settle_discard: float = 0.2  # s of the settle ignored by vision (wheels still stopping)
    step_still: float = 2.0     # image change below this after a move = no progress
    stuck_steps: int = 3        # forward drives in a row without progress = stuck
    fwd_aborts: int = 3         # forward drives in a row stopped within 0.3 s -> peek instead
    max_peeks: int = 3          # peek rounds in a row without a good forward drive before HALT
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
        self.last_move_s = 0.0
        self.low_change = 0
        self.step_change = None     # image change over the last move (for tuning)
        self.peeks = []             # headings still to look at in this round
        self.peek_base = 0.0        # heading the round is centered on
        self.sharp_ref = 1.0
        self.peek_seen = []         # (heading, score, verified) of the peeks in this round
        self.returning = False      # turning back to the best barely-clear peek
        self.open_frames = 0        # PEEK: consecutive frames that look open while turning
        self.early = False          # PEEK stopped early because the view opened up
        self.early_used = False     # only one early stop per peek
        self.peek_rounds = 0        # rounds in a row without a successful forward drive
        self.target = 0.0           # PEEK target heading
        self.align_dir = 1
        self.align_failed = False
        self.recoveries = 0
        self.aborts = 0             # FWD drives in a row that stopped almost immediately
        self.low_frames = 0         # FWD: consecutive raw frames below the stop line
        self.contact = None         # contact that stopped the last move (latched through SETTLE)
        self.settle_clear = []      # raw "clear" flags of the settled frames (verification)
        self.settle_c = []          # raw corridor heights of the settled frames (peek score)
        self.halt_reason = ""
        self.stuck_reason = ""
        self.scan_note = ""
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

    # ---------------- peek-and-go ----------------

    def _pivot(self, side):
        t = self.p.turn_speed
        return (-t, t) if side == "L" else (t, -t)

    def _halt(self, reason):
        self.state, self.halt_reason = "HALT", reason

    def _raw_clear(self, r, h):
        return not r.blank and r.raw_center >= h * self.np.forward_frac

    def _settle(self, now, contact=None):
        self.last_move_s = now - self.phase_t
        if contact is not None:
            self.contact = contact
        self.phase, self.phase_t, self._reset_pending = "SETTLE", now, True
        self.settle_clear, self.settle_c = [], []
        return 0.0, 0.0

    def _start_move(self, r, state, out, length, now):
        self.state, self.last_out, self.move_len = state, out, length
        self.moved_fwd = out[0] > 0 and out[1] > 0
        self.ref_tiny = r.tiny
        if r.sharp is not None:
            self.sharp_ref = r.sharp                         # sharpness of the still view
        self.low_frames = 0
        self.open_frames = 0
        self.phase, self.phase_t = "MOVE", now
        return out

    def _step_update(self, r, h, now, bump):
        p = self.p
        self.just_settled = False
        if self.state == "HALT":
            return 0.0, 0.0
        if self.phase_t is None:
            self.phase_t = now

        if self.phase == "MOVE":
            return self._moving(r, h, now, bump)

        elapsed = now - self.phase_t
        if self._reset_pending and elapsed >= p.settle_discard:
            self.just_settled, self._reset_pending = True, False   # caller resets vision smoothing
        if elapsed >= p.settle_discard:
            self.settle_clear.append(self._raw_clear(r, h))
            self.settle_c.append(0.0 if r.blank else r.raw_center)
        if bump is not None:
            self.contact = bump
        if elapsed < p.settle_time:
            return 0.0, 0.0
        return self._decide(r, h, now)

    def _moving(self, r, h, now, bump):
        p, s = self.p, self.state
        t = now - self.phase_t
        if bump is not None and s != "BACK":
            return self._settle(now, contact=bump)          # any contact stops every manoeuvre
        if s == "FWD":
            self.low_frames = self.low_frames + 1 if r.raw_center < h * self.np.forward_frac * p.stop_frac else 0
            very_close = r.raw_center < h * self.np.blocked_frac or r.blank
            if self.low_frames >= 2 or r.cmd != "F" or very_close or t >= self.move_len:
                return self._settle(now)
            v = self.auto_speed(r.center, h)
            self.last_out = (v, v)
            return self.last_out
        if s == "PEEK":
            err = (self.target - self.drive.heading) * self.align_dir
            stop_ahead = 0.02 + p.turn_speed ** 2 / (2 * max(0.1, self.drive.p.decel))
            if err <= stop_ahead:                            # reached or crossed the peek angle
                return self._settle(now)
            # watch while turning: stop as soon as the view clearly opens (checked on still frames)
            sharp_ok = r.sharp is None or r.sharp >= p.peek_blur * self.sharp_ref
            wide_open = not r.blank and r.raw_center >= self._go_line(h) * p.peek_good
            self.open_frames = self.open_frames + 1 if (wide_open and sharp_ok) else 0
            if self.open_frames >= 2 and not self.early_used and not self.returning and t > 0.15:
                self.early = self.early_used = True
                return self._settle(now)
            if t >= self.move_len:
                self.align_failed = True
                return self._settle(now)
            return self.last_out
        # BACK
        if t >= self.move_len:
            return self._settle(now)
        return self.last_out

    def _go_line(self, h):
        return h * (self.np.forward_frac + self.np.hysteresis)

    def _start_peeks(self, r, now):
        """New round of peeks around peek_base: nearest angles first, more open side first."""
        p = self.p
        self.peek_rounds += 1
        if self.peek_rounds > p.max_peeks:
            self._halt(f"no clear path after {p.max_peeks} rounds of looking left and right")
            return 0.0, 0.0
        a = p.peek_time * p.turn_speed                       # heading units of one peek
        first = 1 if r.left >= r.right else -1               # + = left
        self.peeks = [self.peek_base + first * a, self.peek_base - first * a]
        self.peek_seen, self.returning = [], False
        return self._next_peek(r, now)

    def _extend_peeks(self):
        """After the two near peeks: go further on the side that looked better, then the other."""
        p = self.p
        a = p.peek_time * p.turn_speed
        (h1, s1, _), (h2, s2, _) = self.peek_seen[:2]
        better = 1 if (h1 if s1 >= s2 else h2) > self.peek_base else -1
        for side in (better, -better):
            for k in (p.peek_wide, p.peek_far):
                self.peeks.append(self.peek_base + side * a * k)

    def _turn_to(self, r, now, target, note):
        self.target = target
        self.align_dir = 1 if self.target > self.drive.heading else -1
        self.align_failed = False
        side = "L" if self.align_dir > 0 else "R"
        self.scan_note = note
        # time cap: generous, in case the floor is slippery
        cap = 3.0 * abs(self.target - self.drive.heading) / max(0.05, self.p.turn_speed) + 0.5
        return self._start_move(r, "PEEK", self._pivot(side), cap, now)

    def _next_peek(self, r, now):
        self.early_used = False
        t = self.peeks.pop(0)
        rel = t - self.peek_base
        return self._turn_to(r, now, t, f"peek {'left' if rel > 0 else 'right'} {rel:+.2f}")

    def _back(self, r, now):
        p = self.p
        return self._start_move(r, "BACK", (-p.back_speed, -p.back_speed), p.back_step, now)

    def _forward(self, r, h, now):
        return self._start_move(r, "FWD", (self.auto_speed(r.center, h),) * 2, self.p.forward_max, now)

    def _decide(self, r, h, now):
        p, prev = self.p, self.state
        self.stuck_reason = ""
        contact, self.contact = self.contact, None
        change = None
        if self.ref_tiny is not None and r.tiny is not None:
            change = self.step_change = float(np.abs(r.tiny - self.ref_tiny).mean())
        verified = (r.cmd == "F" and len(self.settle_clear) >= 3 and all(self.settle_clear[-3:])
                    and self._raw_clear(r, h))

        stuck = False
        if prev == "FWD" and self.moved_fwd:
            self.aborts = self.aborts + 1 if self.last_move_s < 0.3 else 0
            if change is not None and self.last_move_s >= 1.0:
                self.low_change = self.low_change + 1 if change < p.step_still else 0
                if self.low_change >= p.stuck_steps:
                    stuck = True
                    self.stuck_reason = (f"stuck (image changed only {change:.1f} over "
                                         f"{p.stuck_steps} forward drives)")
                elif contact is None and change >= p.step_still:
                    self.recoveries, self.peek_rounds = 0, 0    # a forward drive that really moved
        elif prev == "PEEK" and change is not None and change < p.step_still:
            stuck = True
            self.stuck_reason = f"stuck (turning did not change the image: {change:.1f})"

        if contact is not None or stuck:
            self.recoveries += 1
            self.low_change = 0
            self.peeks, self.returning = [], False
            self.peek_base = self.drive.heading
            if self.recoveries > p.max_recoveries:
                self._halt(f"{self.recoveries - 1} recoveries in a row failed")
                return 0.0, 0.0
            return self._back(r, now)

        if prev == "BACK":
            return self._start_peeks(r, now)

        if prev == "PEEK":
            ok = verified and not self.align_failed
            if self.returning:
                self.returning = False
                if ok:
                    self.scan_note += ": clear"
                    return self._forward(r, h, now)
                self.scan_note = "best direction no longer clear"
                self.peek_base = self.drive.heading
                return self._back(r, now)
            if self.early:
                self.early = False
                if ok:
                    self.scan_note += f": opened up at {self.drive.heading - self.peek_base:+.2f}"
                    return self._forward(r, h, now)
                return self._turn_to(r, now, self.target, self.scan_note + " (continue)")
            score = min(self.settle_c[-3:]) if self.settle_c else 0.0
            if self.align_failed:
                score = 0.0
            if ok and score >= self._go_line(h) * p.peek_good:
                self.scan_note += f": clear ({score:.0f})"
                return self._forward(r, h, now)
            self.peek_seen.append((self.target, score, ok))
            if len(self.peek_seen) == 2 and not self.peeks:
                self._extend_peeks()
            if self.peeks:
                return self._next_peek(r, now)
            okays = [x for x in self.peek_seen if x[2]]
            if okays:
                best = max(okays, key=lambda x: x[1])[0]
                self.returning = True
                return self._turn_to(r, now, best, f"back to best peek {best - self.peek_base:+.2f}")
            # nothing clear: back up, then look around the most open direction seen
            self.peek_base = max(self.peek_seen, key=lambda x: x[1])[0]
            self.scan_note = "nothing clear on either side"
            return self._back(r, now)

        if verified and self.aborts < p.fwd_aborts:
            return self._forward(r, h, now)
        self.aborts = 0
        self.drive.reset_heading()
        self.peek_base = 0.0
        return self._start_peeks(r, now)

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
