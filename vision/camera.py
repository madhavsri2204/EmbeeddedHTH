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
        if self.is_file:
            self.cap = cv2.VideoCapture(src)
        else:
            # DSHOW ignores the MJPG request on Windows and falls back to slow YUY2 (~4 fps).
            backend = {"linux": cv2.CAP_V4L2, "win32": cv2.CAP_MSMF}.get(sys.platform, cv2.CAP_ANY)
            self.cap = cv2.VideoCapture(src, backend)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_size[1])
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            if self.is_file:
                raise RuntimeError(f"Cannot open video file: {src}")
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

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop recorded clips
                else:
                    time.sleep(0.05)
                continue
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
