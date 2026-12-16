"""Turns vision results into wheel speeds.

Default: scan-and-go (step_mode). Decisions are made while standing still on sharp, settled
frames (settle_time); in between the robot moves continuously:

    path clear      -> FWD    drive forward continuously (auto speed). Stops at once when the raw
                              (unsmoothed) corridor score drops below stop_frac x the forward line
                              on 2 frames in a row, the smoothed command leaves F, something is very
                              close, the view is blank, there is contact, or forward_max s pass
    path blocked    -> SCAN   pivot continuously (up to scan_time s, about one turn) toward the more
                              open side, scoring every frame against the heading estimate; blurred
                              frames count as unknown (score 0). Ends early on an opening that stays
                              clear for a while (only once the image has really changed); otherwise
                              the best openings become candidates
                   -> ALIGN  settle, pivot to the best candidate (stops when it reaches or crosses
                              the target), settle and VERIFY on the last 3 sharp frames: clear -> FWD,
                              else the next candidate; none left -> scan the other way
    contact / stuck -> BACK   one short reverse along the way it came, then SCAN (also after a scan
    / nothing open           that found no opening)
    HALT                      after max_scans scans in a row without a good forward drive, or
                              max_recoveries contacts/stuck in a row; motors off until START
"Stuck" = the settled image barely changed over stuck_steps forward drives in a row (drives of
at least 1 s), or a scan that never changed the image (the robot isn't really turning).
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
    full_frac: float = 0.8      # center free height (fraction of image) for full speed
    turn_speed: float = 0.45    # pivot speed, 0..1 (scan + align)
    back_speed: float = 0.4
    # Scan-and-go (default)
    step_mode: bool = True
    forward_max: float = 3.0    # s of continuous forward before stopping to re-check
    stop_frac: float = 0.85     # FWD stops when the raw corridor score < this x the forward line
    scan_time: float = 4.0      # s of continuous pivot per scan (tune so it is about one turn)
    scan_window: int = 3        # an opening must look clear on this many consecutive frames
    scan_accept: float = 0.8    # candidate needs a score of at least this x the forward line
    scan_good: float = 1.3      # opening this clear (x forward line) for scan_window frames ends the scan
    scan_blur: float = 0.35     # frames sharper than this x the still frame's sharpness are trusted
    candidates: int = 3         # openings to try (verify) per scan
    back_step: float = 0.35     # s per reverse step
    settle_time: float = 0.6    # s standing still before each decision
    settle_discard: float = 0.2  # s of the settle ignored by vision (wheels still stopping)
    step_still: float = 2.0     # image change below this after a move = no progress
    stuck_steps: int = 3        # forward drives in a row without progress = stuck
    fwd_aborts: int = 3         # forward drives in a row stopped within 0.3 s -> scan instead
    max_scans: int = 3          # scans in a row without a good forward drive before HALT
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
        self.samples = []           # SCAN: (heading, score)
        self.raw_samples = []       # SCAN: scores without the blur gate
        self.scan_change = 0.0      # SCAN: largest image change vs the start of the scan
        self.scan_sharp = 0.0       # SCAN: sharpness of the still frame it started from
        self.stuck_scan = False
        self.cands = []             # headings still to try after a scan
        self.target = 0.0           # ALIGN target heading
        self.align_dir = 1
        self.align_failed = False
        self.scans = 0              # scans in a row without a successful forward drive
        self.recoveries = 0
        self.aborts = 0             # FWD drives in a row that stopped almost immediately
        self.low_frames = 0         # FWD: consecutive raw frames below the stop line
        self.contact = None         # contact that stopped the last move (latched through SETTLE)
        self.settle_clear = []      # raw "clear" flags of the settled frames (verification)
        self.halt_reason = ""
        self.stuck_reason = ""
        self.scan_note = ""
        self.just_settled = False
        self._reset_pending = False
        self._prev_heading = 0.0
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

    # ---------------- scan-and-go ----------------

    def _pivot(self, side):
        t = self.p.turn_speed
        return (-t, t) if side == "L" else (t, -t)

    def _halt(self, reason):
        self.state, self.halt_reason = "HALT", reason

    def _go_line(self, h):
        """Free height the vision needs before it says F from a standstill (incl. hysteresis)."""
        return h * (self.np.forward_frac + self.np.hysteresis)

    def _raw_clear(self, r, h):
        return not r.blank and r.raw_center >= h * self.np.forward_frac

    def _settle(self, now, contact=None):
        self.last_move_s = now - self.phase_t
        if contact is not None:
            self.contact = contact
        self.phase, self.phase_t, self._reset_pending = "SETTLE", now, True
        self.settle_clear = []
        return 0.0, 0.0

    def _start_move(self, r, state, out, length, now):
        self.state, self.last_out, self.move_len = state, out, length
        self.moved_fwd = out[0] > 0 and out[1] > 0
        self.ref_tiny = r.tiny
        self.low_frames = 0
        self.phase, self.phase_t = "MOVE", now
        return out

    def _step_update(self, r, h, now, bump):
        p = self.p
        self.just_settled = False
        heading_at_capture, self._prev_heading = self._prev_heading, self.drive.heading
        if self.state == "HALT":
            return 0.0, 0.0
        if self.phase_t is None:
            self.phase_t = now

        if self.phase == "MOVE":
            return self._moving(r, h, now, bump, heading_at_capture)

        elapsed = now - self.phase_t
        if self._reset_pending and elapsed >= p.settle_discard:
            self.just_settled, self._reset_pending = True, False   # caller resets vision smoothing
        if elapsed >= p.settle_discard:
            self.settle_clear.append(self._raw_clear(r, h))
        if bump is not None:
            self.contact = bump
        if elapsed < p.settle_time:
            return 0.0, 0.0
        return self._decide(r, h, now)

    def _moving(self, r, h, now, bump, heading_at_capture):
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
        if s == "SCAN":
            if self.ref_tiny is not None and r.tiny is not None:
                self.scan_change = max(self.scan_change, float(np.abs(r.tiny - self.ref_tiny).mean()))
            sharp_ok = r.sharp >= p.scan_blur * self.scan_sharp
            score = 0.0 if (r.blank or not sharp_ok) else r.raw_center
            self.samples.append((heading_at_capture, score))
            self.raw_samples.append(0.0 if r.blank else r.raw_center)
            k = max(1, p.scan_window)
            line = self._go_line(h)
            turned = self.scan_change >= p.step_still
            recent = [sc for _, sc in self.samples[-2 * k:]]
            if turned and len(self.samples) >= 2 * k and (
                    min(recent[-k:]) >= line * p.scan_good or min(recent) >= line):
                self.cands = [self.samples[-1 - k // 2][0]]          # stable opening: take it now
                self.scan_note = f"opening found after {t:.1f} s of scanning"
                return self._settle(now)
            if t >= self.move_len:
                if not turned:
                    self.cands, self.stuck_scan = [], True
                    self.scan_note = "scan did not change the image"
                else:
                    self._plan_from_scan(h)
                return self._settle(now)
            return self.last_out
        if s == "ALIGN":
            err = (self.target - self.drive.heading) * self.align_dir
            stop_ahead = 0.02 + p.turn_speed ** 2 / (2 * max(0.1, self.drive.p.decel))
            if err <= stop_ahead:                            # reached or crossed the target
                return self._settle(now)
            if t >= self.move_len:
                self.align_failed = True
                return self._settle(now)
            return self.last_out
        # BACK
        if t >= self.move_len:
            return self._settle(now)
        return self.last_out

    def _plan_from_scan(self, h):
        """Pick the clearest headings from the scan: robust score = min over scan_window frames."""
        p = self.p
        self.cands = []
        if len(self.samples) < p.scan_window:
            self.scan_note = "scan too short"
            return
        heads = np.array([s[0] for s in self.samples])
        scores = np.array([s[1] for s in self.samples])
        blurred = float(np.mean([s == 0 and raw > 0 for s, raw in zip(scores, self.raw_samples)]))
        if blurred > 0.6:
            # Nearly every frame was too blurred to trust: rank by the raw scores anyway and
            # rely on the sharp verification after ALIGN to reject a false opening.
            scores = np.array(self.raw_samples)
        k = max(1, p.scan_window)
        robust = np.lib.stride_tricks.sliding_window_view(scores, k).min(axis=1)
        centers = heads[k // 2:k // 2 + len(robust)]
        accept = self._go_line(h) * p.scan_accept
        span = max(0.1, abs(heads[-1] - heads[0]))
        sep = 0.15 * span                                    # candidates 15% of a scan apart
        for i in np.argsort(-robust):
            if robust[i] < accept or len(self.cands) >= p.candidates:
                break
            # The scan is about one full turn, so headings near the end look the same way as
            # headings near the start: treat them as the same opening.
            if all(abs(centers[i] - c) >= sep and span - abs(centers[i] - c) >= sep for c in self.cands):
                self.cands.append(float(centers[i]))
        self.scan_note = (f"scan {len(self.samples)} frames, best {robust.max():.0f} px"
                          f" (need {accept:.0f}), {len(self.cands)} candidate(s)")

    def _align_next(self, r, now):
        self.target = self.cands.pop(0)
        self.align_dir = 1 if self.target > self.drive.heading else -1
        self.align_failed = False
        side = "L" if self.align_dir > 0 else "R"
        return self._start_move(r, "ALIGN", self._pivot(side), self.p.scan_time * 1.2, now)

    def _start_scan(self, r, now, side=None):
        p = self.p
        self.scans += 1
        if self.scans > p.max_scans:
            self._halt(f"no clear path after {p.max_scans} scans")
            return 0.0, 0.0
        self.drive.reset_heading()
        self._prev_heading = 0.0
        self.samples, self.raw_samples, self.cands = [], [], []
        self.scan_change, self.stuck_scan, self.scan_sharp = 0.0, False, r.sharp
        self.side = side or ("L" if r.left >= r.right else "R")
        return self._start_move(r, "SCAN", self._pivot(self.side), p.scan_time, now)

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
                    self.recoveries, self.scans = 0, 0      # a forward drive that really moved
        elif prev == "SCAN" and self.stuck_scan:
            stuck = True
            self.stuck_reason = "stuck (turning did not change the image)"

        if contact is not None or stuck:
            self.recoveries += 1
            self.low_change = 0
            self.cands = []
            if self.recoveries > p.max_recoveries:
                self._halt(f"{self.recoveries - 1} recoveries in a row failed")
                return 0.0, 0.0
            return self._start_move(r, "BACK", (-p.back_speed, -p.back_speed), p.back_step, now)

        if prev == "BACK":
            return self._start_scan(r, now)

        if prev == "SCAN":
            if self.cands:
                return self._align_next(r, now)
            # Nothing open from here: back up a little along the way we came (we just drove
            # forward over it), then scan again from the new spot.
            return self._start_move(r, "BACK", (-p.back_speed, -p.back_speed), p.back_step, now)

        if prev == "ALIGN":
            if verified and not self.align_failed:
                return self._forward(r, h, now)
            if self.cands:
                return self._align_next(r, now)
            return self._start_scan(r, now, side="R" if self.side == "L" else "L")

        if verified and self.aborts < p.fwd_aborts:
            return self._forward(r, h, now)
        self.aborts = 0
        return self._start_scan(r, now)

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
