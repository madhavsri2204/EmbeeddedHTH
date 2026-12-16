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
    watchdog_s: float = 0.5     # stop if no command for this long (vision stalled)
    invert_left: bool = False   # flip if the left side spins the wrong way
    invert_right: bool = False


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
        self._last[i] = key
        self.lg.gpio_write(self.h, a, 1 if duty > 0 else 0)
        self.lg.gpio_write(self.h, b, 1 if duty < 0 else 0)
        self.lg.tx_pwm(self.h, en, self.hz, abs(duty) * 100.0)

    def set(self, left_duty, right_duty):
        self._side(0, self.ena, self.in1, self.in2, left_duty)
        self._side(1, self.enb, self.in3, self.in4, right_duty)

    def close(self):
        self.set(0.0, 0.0)
        for p in (self.ena, self.enb):
            self.lg.tx_pwm(self.h, p, self.hz, 0)
        for p in (self.ena, self.in1, self.in2, self.enb, self.in3, self.in4):
            self.lg.gpio_write(self.h, p, 0)
            self.lg.gpio_free(self.h, p)
        self.lg.gpiochip_close(self.h)


class DryRunMotors:
    """Stand-in for laptops/tests: just remembers the last duties."""

    def __init__(self):
        self.duty = (0.0, 0.0)

    def set(self, left_duty, right_duty):
        self.duty = (left_duty, right_duty)

    def close(self):
        self.set(0.0, 0.0)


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
        self.running = True
        if start:
            threading.Thread(target=self._loop, daemon=True).start()

    def command(self, left, right, now=None):
        with self.lock:
            self.target = [max(-1.0, min(1.0, left)), max(-1.0, min(1.0, right))]
            self.last_cmd = time.time() if now is None else now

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
        now = time.time() if now is None else now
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
            if not self.enabled:
                return
            tgt = [0.0, 0.0] if self.watchdog_tripped(now) else self.target
            self.bump = self.bumpers.hit() if self.bumpers else None
            if self.bump and tgt[0] + tgt[1] > 0:
                # Bumper pressed while going forward: cut forward motion now, no ramp.
                tgt = [0.0, 0.0]
                self.speed = [min(0.0, s) for s in self.speed]
            for i in (0, 1):
                self.speed[i] = _ramp(self.speed[i], tgt[i], dt, p)
            gl, gr = 1 - max(0.0, p.trim), 1 - max(0.0, -p.trim)
            self.duty = (self._to_duty(self.speed[0] * gl, p.invert_left),
                         self._to_duty(self.speed[1] * gr, p.invert_right))
            self.m.set(*self.duty)
            self.heading += (self.speed[1] - self.speed[0]) / 2 * dt

    def _loop(self):
        last = time.time()
        while self.running:
            time.sleep(self.dt)
            now = time.time()
            self.step(now - last, now)
            last = now

    def close(self):
        self.running = False
        with self.lock:
            self.enabled = False
            self._stop_now()
        self.m.close()
        if self.bumpers:
            self.bumpers.close()
