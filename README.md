# EmbeddedHTH – Autonomous Air-Filter Robot

4-wheel robot with a carbon-filter fan unit that navigates using a USB camera
(OpenCV edge-based floor detection) and seeks pollution with MQ-135 sensors.

- **Raspberry Pi 4B**: vision + navigation decisions
- **Arduino Due**: MQ-135 ADC, bumpers, motor/fan control (serial link to Pi)

## Pi setup

```bash
sudo apt install -y git python3-opencv python3-numpy python3-serial python3-flask v4l-utils
git clone https://github.com/madhavsri2204/EmbeeddedHTH.git
```

## Laptop setup (for development)

```bash
pip install -r requirements.txt
python vision/server.py            # then open http://localhost:8000
python vision/server.py --src 1    # if the USB camera isn't camera 0
```

Develop on the laptop, then `git pull` on the Pi and run the same command.

## Vision (no robot needed)

```bash
cd EmbeeddedHTH
python3 vision/server.py                       # live camera
python3 vision/server.py --record run1.avi     # also record raw frames
python3 vision/server.py --src run1.avi        # replay a recording
```

Open `http://<pi-ip>:8000` in a browser. The left image shows the free floor
(green) and the decision (`F`/`L`/`R`/`B`), and the right image shows the edges.
Use the sliders to tune live:

- Raise `canny_lo`/`canny_hi` until the floor texture disappears but obstacles remain.
- Set `ignore_bottom` if the robot's own body is visible at the bottom of the frame.
- Smoothing, so single noisy frames don't make it twitch:
  - `smooth_alpha`: lower is smoother but slower to react (1 = off).
  - `hold_frames`: frames a new command must persist before it switches.
  - `hysteresis` / `turn_margin`: how much better a new option must be before switching.

Mount the camera at its final height and angle (about 10–15 cm, tilted slightly
down) before tuning.

## How the navigation works

![Floor-scan navigation explained](docs/nav_explained.png)

## Driving the motors (Pi GPIO -> L298N)

Wiring (BCM numbers): left wheels on OUT1/OUT2 with `ENA=12 IN1=5 IN2=6`, right
wheels on OUT3/OUT4 with `ENB=13 IN3=20 IN4=26`. **Remove the ENA/ENB jumpers** and
connect Pi GND to L298N GND.

```bash
sudo apt install -y python3-lgpio                 # if not already installed
python3 vision/server.py --drive gpio             # real motors (Pi)
python vision\server.py --src 1 --drive dry       # simulate on a laptop
```

The motors stay stopped until you press **START** on the web page. **STOP** or the
space bar stops them immediately. They also stop if vision stalls for 0.5 s
(watchdog) and when the program exits.

- Speed: `max_speed` caps forward speed. Auto speed slows down as the free floor
  ahead shrinks. Speeds map to PWM `min_duty`..`max_duty` (0.30..0.60 for a 12 V
  supply). The motors speed up gently (`accel`) and slow down quickly (`decel`).
- Peek-and-go (default): when the path is clear the robot drives forward continuously and stops
  the moment it isn't. When blocked it peeks left and right instead of spinning around: it turns
  a little to the more open side (`peek_time` s of pivot, tune to about 40-50 degrees), checks on
  sharp still frames, then the same angle on the other side, then both sides again `peek_wide`
  times further, and drives off in the first direction that is clear. If none is, it backs up a
  little along the way it came and peeks again. It **halts** (press START again) after
  `max_peeks` peek rounds without a good forward drive, `max_recoveries` failed recoveries, or Pi
  under-voltage. **Don't run it on a table or near stairs**: the camera can't see drops.
- `ignore_top` (px) masks the top of the image: obstacles far away are ignored until they get
  closer (orange line in the view).
- Bumpers: without limit switches, `--bumpers virtual` (default) infers contact from the
  camera (the strip right in front stops looking like floor) and "stuck" (the image
  doesn't change over forward steps). Real switches: `--bumpers 17,27,22`.
- START re-learns the floor color, so point the robot at clear floor before pressing it.
- Manual driving: press **MANUAL**, then hold the arrow buttons or arrow keys / WASD.
  Releasing stops the robot (it also stops if the page stops sending for 0.6 s).
  **STOP** / space leaves manual mode. Manual driving has full control: the bumpers don't block it, so it can push into things (autonomous driving keeps the bumpers).
- The path checked for obstacles is a trapezoid (`corridor_frac` wide at the bottom,
  `corridor_top` at the top), so far-away objects off to the side don't block it.
- If the robot drifts while driving straight, adjust `trim`. If one side spins the
  wrong way, set `invert_left` or `invert_right`.

**First run:** lift the robot so the wheels are off the ground, and keep a hand on
the power switch.

## Air sensor (SEN63C, e.g. from IKEA ALPSTUGA)

Pure-Python I2C driver in `vision/sen63c.py` (ported from Sensirion's drivers, no extra
packages). Wiring to the Pi header: SDA → pin 3 (GPIO2), SCL → pin 5 (GPIO3),
VDD → 3.3 V (pin 1), GND → pin 6. I2C must be enabled (`dtparam=i2c_arm=on`).

```bash
/usr/sbin/i2cdetect -y 1          # the sensor shows up as 6b
python3 vision/sen63c.py           # print readings once per second
```

The server reads it automatically (`--air auto`) and shows PM2.5, PM10, CO2, humidity and
temperature at the top of the web page, and logs them every 30 s. CO2 needs about a
minute to settle after power-up.

## BeeBreezy backend (Firestore, photos, AI)

The phone-app backend ([ecobee/hth-bee-breezy](https://github.com/ecobee/hth-bee-breezy))
runs next to the nav server on the Pi. `vision/beebreezy_bridge.py` is its "embedded module":
it turns nav-server status into readings (state, PM, CO2, RH, T, bump) and app commands into
nav-server actions, and makes the backend take PURIFY photos from the nav server's
`/photo.jpg` (the nav server owns the camera).

Setup on the Pi (once): clone the backend to `~/hth-bee-breezy`, `python3 -m venv .venv`,
`.venv/bin/pip install -r requirements.txt -r vision/requirements.txt`, copy the service-account
key to `service-account.json`, and create `.env` from `.env.example` with:

```
SERIAL_MODE=real
REAL_SERIAL_MODULE=beebreezy_bridge
SENSOR_PROFILE=pm
BEE_SENSOR=pm
FIRESTORE_DATABASE=hth-bee-breezy
# auto-PURIFY triggers (optional, these are the defaults; 0 = off for that reading)
BRIDGE_PURIFY_PM1=25  BRIDGE_PURIFY_PM25=25  BRIDGE_PURIFY_PM4=40  BRIDGE_PURIFY_PM10=50  # ug/m3
BRIDGE_PURIFY_CO2=2000                                                                # ppm
BRIDGE_PURIFY_MIN_S=20  BRIDGE_PURIFY_CLEAR_S=10
```

Start it (with the nav server already running):

```bash
cd ~/hth-bee-breezy && set -a && . ./.env && set +a
PYTHONPATH=~/EmbeeddedHTH/vision nohup .venv/bin/python -m backend.main > ~/beebreezy.log 2>&1 &
.venv/bin/python scripts/acceptance.py      # PASS = readings are reaching Firestore
```

Patrol -> bad air -> purify -> patrol: while patrolling, the robot enters PURIFY as soon as
ANY reading (PM1, PM2.5, PM4, PM10, CO2) reaches its trigger. It stops, runs the fan at 100%,
and the backend uploads a photo and writes the AI explanation for the app. Patrol resumes
once the readings that went bad are below 60% of their trigger for `BRIDGE_PURIFY_CLEAR_S`
(and it purified at least `BRIDGE_PURIFY_MIN_S`). Smoke (e.g. a blown-out match) sets off the
PM triggers within a second or two, which makes a good demo.

App commands (START, STOP, MANUAL_PURIFY, MANUAL_DRIVE, FAN, SET_SPEED, AUTO_PURIFY,
LEARN_FLOOR, DIAGNOSE) are documented for the app team in the backend repo:
`docs/ROBOT_COMMANDS.md`.

## Fans

Fans run on L298N #2: GPIO18 (pin 12) → ENA and ENB, IN1/IN3 → the board's 5 V, IN2/IN4 → GND,
fans on OUT1/OUT2 and OUT3/OUT4. The nav server drives them (`--fan-pin 18`, default) and the
web page has OFF / 50% / 100% buttons; `POST /fan?level=0..100` does the same. PURIFY runs
them at 100%, STOP turns them off, and they're switched off when the server exits.
