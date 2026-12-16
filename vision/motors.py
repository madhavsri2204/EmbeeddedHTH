"""L298N motor control with soft start, fast stop and a watchdog.

Wiring (BCM numbers, defaults):
    Left wheels  (2 motors in parallel) -> OUT1/OUT2:  ENA=GPIO12  IN1=GPIO5   IN2=GPIO6
    Right wheels (2 motors in parallel) -> OUT3/OUT4:  ENB=GPIO13  IN3=GPIO20  IN4=GPIO26
Remove the ENA/ENB jumpers on the L298N and connect Pi GND to L298N GND.

Speeds are in [-1, 1] (negative = reverse). They are mapped to PWM duty
[min_duty, max_duty], so any non-zero speed is enough to overcome motor stall.
"""
import threading
import time
from dataclasses import dataclass


@dataclass
class MotorParams:
    min_duty: float = 0.30      # TT motors stall below this
    max_duty: float = 0.60      # duty at speed 1.0 (12 V supply -> ~6-7 V at the motors)
    accel: float = 1.5          # speed units/s when speeding up (0 -> 1 in ~0.7 s)
    decel: float = 5.0          # speed units/s when slowing or reversing (1 -> 0 in 0.2 s)
    trim: float = 0.0           # robot drifts right -> raise (slows left); drifts left -> lower
    watchdog_s: float = 0.3     # stop if no command for this long (vision stalled)
    invert_left: bool = False   # flip if the left side spins the wrong way
    invert_right: bool = False
    reverse_dwell: float = 0.15  # s held at 0 before a side reverses (limits current spikes)


class L298N:
    """Raw GPIO output through lgpio (Raspberry Pi)."""

    def __init__(self, pins=(12, 5, 6, 13, 20, 26), pwm_hz=1000, chip=0):
        import lgpio
        self.lg = lgpio
        self.h = lgpio.gpiochip_open(chip)
        self.ena, self.in1, self.in2, self.enb, self.in3, self.in4 = pins
        self.hz = pwm_hz
        for p in pins:
            lgpio.gpio_claim_output(self.h, p, 0)
        self._last = [None, None]

    def _side(self, i, en, a, b, duty):
        key = round(duty, 3)
        if key == self._last[i]:
            return
        last = self._last[i] or 0.0
        if (last > 0) != (key > 0) or (last < 0) != (key < 0):
            self.lg.tx_pwm(self.h, en, self.hz, 0)      # disable before switching direction pins
        self.lg.gpio_write(self.h, a, 1 if duty > 0 else 0)
        self.lg.gpio_write(self.h, b, 1 if duty < 0 else 0)
        self.lg.tx_pwm(self.h, en, self.hz, abs(duty) * 100.0)
        self._last[i] = key                              # only after the outputs were written

    def set(self, left_duty, right_duty):
        self._side(0, self.ena, self.in1, self.in2, left_duty)
        self._side(1, self.enb, self.in3, self.in4, right_duty)

    def stop(self):
        """Best-effort hardware stop that keeps going even if single writes fail."""
        for p in (self.ena, self.enb):
            try:
                self.lg.tx_pwm(self.h, p, self.hz, 0)
            except Exception:
                pass
        for p in (self.ena, self.in1, self.in2, self.enb, self.in3, self.in4):
            try:
                self.lg.gpio_write(self.h, p, 0)
            except Exception:
                pass
        self._last = [0.0, 0.0]

    def close(self):
        self.stop()
        for p in (self.ena, self.in1, self.in2, self.enb, self.in3, self.in4):
            try:
                self.lg.gpio_free(self.h, p)
            except Exception:
                pass
        self.lg.gpiochip_close(self.h)


class Fan:
    """Purifier fans on L298N #2: GPIO -> ENA (+ENB), IN1/IN3 tied to 5 V, IN2/IN4 to GND.

    level 0-100 is PWM duty; small non-zero levels are raised to min_level so the fans start.
    dry=True just remembers the level (laptops / no fan board).
    """

    def __init__(self, pin=18, chip=0, pwm_hz=1000, min_level=30, dry=False):
        self.pin, self.hz, self.min_level, self.level = pin, pwm_hz, min_level, 0
        self.lg = None
        if not dry:
            import lgpio
            self.lg = lgpio
            self.h = lgpio.gpiochip_open(chip)
            lgpio.gpio_claim_output(self.h, pin, 0)

    def set(self, level):
        level = int(max(0, min(100, round(level))))
        if 0 < level < self.min_level:
            level = self.min_level
        if self.lg:
            if level == 0:
                self.lg.tx_pwm(self.h, self.pin, self.hz, 0)
                self.lg.gpio_write(self.h, self.pin, 0)
            else:
                self.lg.tx_pwm(self.h, self.pin, self.hz, level)
        self.level = level
        return level

    def close(self):
        if self.lg:
            try:
                self.set(0)
                self.lg.gpio_free(self.h, self.pin)
                self.lg.gpiochip_close(self.h)
            except Exception:
                pass


class DryRunMotors:
    """Stand-in for laptops/tests: just remembers the last duties."""

    def __init__(self):
        self.duty = (0.0, 0.0)

    def set(self, left_duty, right_duty):
        self.duty = (left_duty, right_duty)

    def stop(self):
        self.set(0.0, 0.0)

    def close(self):
        self.stop()


def _ramp(cur, tgt, dt, p):
    reversing = cur != 0 and tgt != 0 and (cur > 0) != (tgt > 0)
    if reversing or abs(tgt) < abs(cur):
        goal, step = (0.0 if reversing else tgt), p.decel * dt
    else:
        goal, step = tgt, p.accel * dt
    if abs(goal - cur) <= step:
        return goal
    return cur + step if goal > cur else cur - step


class Drive:
    """Ramps both sides toward their targets in a background loop.

    heading is an estimate of how far the robot has pivoted (+ = left), integrated
    from the applied wheel speeds. Its units are arbitrary but consistent, which is
    enough to turn back by the same amount later.
    """

    def __init__(self, motors, params=None, rate_hz=50, start=True):
        self.m = motors
        self.p = params or MotorParams()
        self.dt = 1.0 / rate_hz
        self.lock = threading.Lock()
        self.enabled = False
        self.target = [0.0, 0.0]
        self.speed = [0.0, 0.0]
        self.duty = (0.0, 0.0)
        self.heading = 0.0
        self.last_cmd = 0.0
        self.bumpers = None     # optional Bumpers; checked every loop tick
        self.bump = None        # last bumper hit: 'L', 'C', 'R' or None
        self.bump_guard = True  # False = bumpers don't block forward (manual driving has full control)
        self._zero_since = [0.0, 0.0]
        self._last_dir = [0, 0]
        self.running = True
        if start:
            threading.Thread(target=self._loop, daemon=True).start()

    def command(self, left, right, now=None):
        with self.lock:
            self.target = [max(-1.0, min(1.0, left)), max(-1.0, min(1.0, right))]
            self.last_cmd = time.monotonic() if now is None else now

    def enable(self, on):
        with self.lock:
            self.enabled = bool(on)
            if not on:
                self._stop_now()

    def estop(self):
        self.enable(False)

    def reset_heading(self):
        with self.lock:
            self.heading = 0.0

    def watchdog_tripped(self, now=None):
        now = time.monotonic() if now is None else now
        return now - self.last_cmd > self.p.watchdog_s

    def _stop_now(self):
        self.target = [0.0, 0.0]
        self.speed = [0.0, 0.0]
        self.duty = (0.0, 0.0)
        self.m.set(0.0, 0.0)

    def _to_duty(self, s, invert):
        if abs(s) < 1e-3:
            return 0.0
        d = self.p.min_duty + abs(s) * (self.p.max_duty - self.p.min_duty)
        d = min(1.0, d) * (1 if s > 0 else -1)
        return -d if invert else d

    def step(self, dt, now=None):
        with self.lock:
            p = self.p
            now = time.monotonic() if now is None else now
            self.bump = self.bumpers.hit() if self.bumpers else None
            if not self.enabled:
                return
            tgt = [0.0, 0.0] if self.watchdog_tripped(now) else list(self.target)
            if self.bump and self.bump_guard:
                # Bumper pressed: no wheel may keep driving forward (whatever was requested), no ramp.
                tgt = [min(0.0, x) for x in tgt]
                self.speed = [min(0.0, s) for s in self.speed]
            for i in (0, 1):
                cur = self.speed[i]
                want = (tgt[i] > 0) - (tgt[i] < 0)
                if cur == 0.0 and want and self._last_dir[i] and want != self._last_dir[i] \
                        and now - self._zero_since[i] < p.reverse_dwell:
                    s = 0.0                         # hold at zero briefly before reversing
                else:
                    s = _ramp(cur, tgt[i], dt, p)
                if s == 0.0 and cur != 0.0:
                    self._zero_since[i] = now
                if s != 0.0:
                    self._last_dir[i] = 1 if s > 0 else -1
                self.speed[i] = s
            gl, gr = 1 - max(0.0, p.trim), 1 - max(0.0, -p.trim)
            self.duty = (self._to_duty(self.speed[0] * gl, p.invert_left),
                         self._to_duty(self.speed[1] * gr, p.invert_right))
            self.m.set(*self.duty)
            self.heading += (self.speed[1] - self.speed[0]) / 2 * dt

    def _loop(self):
        last = time.monotonic()
        try:
            while self.running:
                time.sleep(self.dt)
                now = time.monotonic()
                self.step(now - last, now)
                last = now
        except Exception as e:
            print(f"DRIVE LOOP CRASHED, stopping motors: {e!r}", flush=True)
        finally:
            self.enabled = False
            try:
                self.m.stop()
            except Exception:
                pass

    def close(self):
        self.running = False
        with self.lock:
            self.enabled = False
            self._stop_now()
        self.m.close()
        if self.bumpers:
            self.bumpers.close()
