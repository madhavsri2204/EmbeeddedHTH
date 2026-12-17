import glob
import sys
import threading
import time

import cv2


class Camera:
    """Background-threaded capture so processing always gets the latest frame."""

    def __init__(self, src=0, width=320, height=240, fps=30, capture_size=(1024, 768)):
        """width/height: size of frames returned. capture_size: size requested from the camera.

        On this webcam the low modes (320x240, 640x480) are a corner crop of the sensor,
        not a scaled view, so capture at 1024x768 (near full field of view) and downscale.
        """
        self.is_file = not isinstance(src, int)
        self.src, self.fps, self.capture_size = src, fps, capture_size
        # DSHOW ignores the MJPG request on Windows and falls back to slow YUY2 (~4 fps).
        self.backend = {"linux": cv2.CAP_V4L2, "win32": cv2.CAP_MSMF}.get(sys.platform, cv2.CAP_ANY)
        self.cap = self._open()
        if not self.cap.isOpened():
            if self.is_file:
                raise RuntimeError(f"Cannot open video file: {src}")
            backend = self.backend
            found = [i for i in range(5) if i != src and cv2.VideoCapture(i, backend).isOpened()]
            raise RuntimeError(f"Cannot open camera {src}. Working camera indices: {found or 'none'}. "
                               "Is the USB camera plugged into this machine?")
        self.size = (width, height)
        self.frame = None
        self.full = None
        self.frame_id = 0
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _open(self):
        if self.is_file:
            return cv2.VideoCapture(self.src)
        cap = None
        # After a USB drop the camera can come back under another index (/dev/video1...), so try
        # the requested index, then the stable /dev/v4l/by-id name, then any other index.
        for dev in [self.src] + sorted(glob.glob("/dev/v4l/by-id/*-video-index0")) + list(range(5)):
            cap = cv2.VideoCapture(dev, self.backend)
            if cap.isOpened():
                if dev != self.src:
                    print(f"Camera opened as {dev}", flush=True)
                break
            cap.release()
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_size[1])
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        last_ok, lost = time.monotonic(), False
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop recorded clips
                    continue
                time.sleep(0.05)
                # USB cameras can drop off the bus (loose cable, power dip) and come back as a
                # new device: the old handle never recovers, so reopen it.
                if time.monotonic() - last_ok > 1.0:
                    print(f"{time.strftime('%H:%M:%S')}  CAMERA lost, reopening...", flush=True)
                    lost = True
                    self.cap.release()
                    time.sleep(0.5)
                    self.cap = self._open()
                    last_ok = time.monotonic()
                continue
            if lost:
                print(f"{time.strftime('%H:%M:%S')}  CAMERA back", flush=True)
                lost = False
            last_ok = time.monotonic()
            full = f
            if (f.shape[1], f.shape[0]) != self.size:
                f = cv2.resize(f, self.size, interpolation=cv2.INTER_AREA)
            with self.lock:
                self.frame = f
                self.full = full
                self.frame_id += 1
            if self.is_file:
                time.sleep(1 / 15)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def read_full(self):
        """Latest frame at capture resolution (for photos)."""
        with self.lock:
            return None if self.full is None else self.full.copy()

    def read_new(self, last_id, timeout=1.0):
        """Wait for a frame newer than last_id. Returns (frame, id) or (None, last_id)."""
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if self.frame is not None and self.frame_id != last_id:
                    return self.frame.copy(), self.frame_id
            time.sleep(0.003)
        return None, last_id

    def release(self):
        self.running = False
        self.cap.release()
