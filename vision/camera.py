import sys
import threading
import time

import cv2


class Camera:
    """Background-threaded capture so processing always gets the latest frame."""

    def __init__(self, src=0, width=320, height=240, fps=30):
        self.is_file = not isinstance(src, int)
        if self.is_file:
            self.cap = cv2.VideoCapture(src)
        else:
            backend = {"linux": cv2.CAP_V4L2, "win32": cv2.CAP_DSHOW}.get(sys.platform, cv2.CAP_ANY)
            self.cap = cv2.VideoCapture(src, backend)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera/video: {src}")
        self.size = (width, height)
        self.frame = None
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
            if (f.shape[1], f.shape[0]) != self.size:
                f = cv2.resize(f, self.size)
            with self.lock:
                self.frame = f
                self.frame_id += 1
            if self.is_file:
                time.sleep(1 / 15)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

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
