"""Sensirion SEN63C (e.g. inside IKEA ALPSTUGA) over I2C on a Raspberry Pi.

Ported from Sensirion's embedded-i2c-sen63c / arduino-i2c-sen63c drivers. Uses the
Linux i2c-dev interface directly, so it needs no extra Python packages.

Wiring (Pi header): SDA -> pin 3 (GPIO2), SCL -> pin 5 (GPIO3), VDD -> 3.3 V (pin 1),
GND -> pin 6. Enable I2C first (raspi-config, or dtparam=i2c_arm=on in config.txt).

Run standalone to print readings, like the Arduino sketch:
    python3 vision/sen63c.py
"""
import fcntl
import os
import threading
import time

I2C_SLAVE = 0x0703
ADDR = 0x6B

CMD_START = 0x0021
CMD_STOP = 0x0104
CMD_DATA_READY = 0x0202
CMD_READ_VALUES = 0x0471
CMD_SERIAL = 0xD033
CMD_RESET = 0xD304


def crc8(data):
    crc = 0xFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x31) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


class SEN63C:
    def __init__(self, bus=1, addr=ADDR):
        self.fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
        fcntl.ioctl(self.fd, I2C_SLAVE, addr)

    def _command(self, cmd, wait_s):
        os.write(self.fd, bytes([cmd >> 8, cmd & 0xFF]))
        time.sleep(wait_s)

    def _read_words(self, n):
        raw = os.read(self.fd, n * 3)
        if len(raw) != n * 3:
            raise IOError(f"short read: {len(raw)} of {n * 3} bytes")
        out = bytearray()
        for i in range(0, len(raw), 3):
            if crc8(raw[i:i + 2]) != raw[i + 2]:
                raise IOError("CRC mismatch")
            out += raw[i:i + 2]
        return bytes(out)

    def device_reset(self):
        self._command(CMD_RESET, 1.2)

    def serial_number(self):
        self._command(CMD_SERIAL, 0.02)
        return self._read_words(16).split(b"\0", 1)[0].decode("ascii", "replace")

    def start(self):
        self._command(CMD_START, 0.05)

    def stop(self):
        self._command(CMD_STOP, 1.4)

    def data_ready(self):
        self._command(CMD_DATA_READY, 0.02)
        return bool(self._read_words(1)[1])

    def read(self):
        """Dict of pm1, pm2_5, pm4, pm10 (ug/m3), rh (%), temp (C), co2 (ppm); None = not ready yet."""
        self._command(CMD_READ_VALUES, 0.02)
        d = self._read_words(7)
        u = [int.from_bytes(d[i:i + 2], "big") for i in range(0, 14, 2)]
        s = [v - 0x10000 if v & 0x8000 else v for v in u]
        pm = [None if v == 0xFFFF else v / 10.0 for v in u[:4]]
        return {"pm1": pm[0], "pm2_5": pm[1], "pm4": pm[2], "pm10": pm[3],
                "rh": None if s[4] == 0x7FFF else s[4] / 100.0,
                "temp": None if s[5] == 0x7FFF else s[5] / 200.0,
                "co2": None if s[6] == 0x7FFF else s[6]}

    def close(self):
        os.close(self.fd)


class AirMonitor:
    """Background reader: keeps the latest reading, retries if the sensor is missing."""

    def __init__(self, bus=1, period=1.0):
        self.bus, self.period = bus, period
        self.latest, self.updated, self.error, self.serial = None, 0.0, "starting", ""
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        sensor = None
        while self.running:
            try:
                if sensor is None:
                    sensor = SEN63C(self.bus)
                    sensor.device_reset()
                    self.serial = sensor.serial_number()
                    sensor.start()
                    started, self.error = time.monotonic(), "warming up (CO2 needs ~1 min)"
                    last_data = None
                if sensor.data_ready():
                    self.latest, self.updated, self.error = sensor.read(), time.monotonic(), ""
                    last_data = self.updated
                elif time.monotonic() - (last_data or started) > 10:
                    # e.g. hot-plugged: the start command arrived while the sensor was still booting
                    raise OSError("no data for 10 s, restarting the sensor")
                time.sleep(self.period)
            except OSError as e:
                self.error = f"sensor not responding: {e}"
                if sensor:
                    try:
                        sensor.close()
                    except OSError:
                        pass
                sensor = None
                time.sleep(2.0)

    def status(self):
        age = time.monotonic() - self.updated if self.updated else None
        return {"values": self.latest, "age_s": None if age is None else round(age, 1),
                "error": self.error, "serial": self.serial}


def _fmt(v, unit, dp=1):
    return "--" if v is None else f"{v:.{dp}f}{unit}"


if __name__ == "__main__":
    s = SEN63C()
    s.device_reset()
    print("SEN63C serial:", s.serial_number())
    s.start()
    print("Measuring... (CO2 needs ~1 min to settle, PM a few seconds)")
    try:
        while True:
            if not s.data_ready():
                time.sleep(0.1)
                continue
            v = s.read()
            print(f"PM1={_fmt(v['pm1'], 'ug/m3')}  PM2.5={_fmt(v['pm2_5'], 'ug/m3')}  "
                  f"PM4={_fmt(v['pm4'], 'ug/m3')}  PM10={_fmt(v['pm10'], 'ug/m3')}  "
                  f"RH={_fmt(v['rh'], '%')}  T={_fmt(v['temp'], 'C')}  "
                  f"CO2={'--' if v['co2'] is None else str(v['co2']) + 'ppm'}", flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        s.stop()
        s.close()
