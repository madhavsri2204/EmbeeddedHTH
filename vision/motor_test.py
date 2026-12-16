"""Motor bench test: spins each side in turn with soft start / stop. No camera needed.

    python3 vision/motor_test.py                 # full sequence at 40% speed
    python3 vision/motor_test.py --speed 0.6 --only left
Lift the robot so the wheels are off the ground first.
"""
import argparse
import signal
import sys
import time

from motors import L298N, Drive, MotorParams

ap = argparse.ArgumentParser()
ap.add_argument("--speed", type=float, default=0.4, help="0..1")
ap.add_argument("--time", type=float, default=1.5, help="seconds per step")
ap.add_argument("--only", choices=["left", "right", "both"], default=None)
ap.add_argument("--pins", default="12,5,6,13,20,26", help="BCM pins ENA,IN1,IN2,ENB,IN3,IN4")
ap.add_argument("--max-duty", type=float, default=0.60)
args = ap.parse_args()

s = args.speed
steps = {
    "left":  [("LEFT forward", s, 0), ("LEFT reverse", -s, 0)],
    "right": [("RIGHT forward", 0, s), ("RIGHT reverse", 0, -s)],
    "both":  [("BOTH forward", s, s), ("BOTH reverse", -s, -s),
              ("PIVOT left", -s, s), ("PIVOT right", s, -s)],
}
seq = steps[args.only] if args.only else steps["left"] + steps["right"] + steps["both"]

drive = Drive(L298N(tuple(int(x) for x in args.pins.split(","))), MotorParams(max_duty=args.max_duty))
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
try:
    drive.enable(True)
    for name, left, right in seq:
        print(f"{name:14}  speed L {left:+.2f} R {right:+.2f}", end="", flush=True)
        end = time.time() + args.time
        peak = (0.0, 0.0)
        while time.time() < end:
            drive.command(left, right)
            peak = max(peak, drive.duty, key=lambda d: abs(d[0]) + abs(d[1]))
            time.sleep(0.05)
        print(f"   -> duty L {peak[0]:+.2f} R {peak[1]:+.2f}", flush=True)
        stop_end = time.time() + 0.6
        while time.time() < stop_end:
            drive.command(0, 0)
            time.sleep(0.05)
    print("done")
finally:
    drive.close()
    print("motors stopped, GPIO released")
