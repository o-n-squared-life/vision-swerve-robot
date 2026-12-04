"""``ThreadedCameraStream``: akuisisi kamera (picamera2 / V4L2) pada thread terpisah, plus mode simulasi."""

from __future__ import annotations

from typing import Optional
from typing import Tuple
import cv2
import math
import numpy as np
import threading
import time
from .constants import (
    CAMERA_RECONNECT_AFTER_S,
    PICAMERA2_AVAILABLE,
    DEFAULT_FIELD_POLYGON_POINTS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
)



class ThreadedCameraStream:
    """
    Akuisisi Kamera Anti-Freeze & Anti-Lag (Thread Terpisah):
    Selalu menyediakan frame terbaru tanpa antrean buffer yang menumpuk.
    """

    def __init__(
        self,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        camera_index: int = 0,
        use_simulation: bool = False,
        reconnect_after_s: float = CAMERA_RECONNECT_AFTER_S,
    ):
        self.width = width
        self.height = height
        self.camera_index = camera_index
        self.use_simulation = use_simulation
        self.reconnect_after_s = float(reconnect_after_s)
        self.fail_count: int = 0
        self.reconnect_count: int = 0

        self.picam2: Optional[Picamera2] = None
        self.cap: Optional[cv2.VideoCapture] = None

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._stopped: bool = False
        self._last_frame_time: float = time.time()
        self.sim_step: int = 0

        self._init_hardware()
        ok, first_frame = self._grab_raw_frame()
        if ok and first_frame is not None:
            self._latest_frame = first_frame
            self._frame_id = 1
        else:
            self._latest_frame = self._generate_simulation_frame()
            self._frame_id = 1

        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()

    def _init_hardware(self) -> None:
        if self.use_simulation:
            return
        if PICAMERA2_AVAILABLE:
            try:
                self.picam2 = Picamera2()
                cam_cfg = self.picam2.create_video_configuration(
                    main={"size": (self.width, self.height), "format": "RGB888"},
                    raw={"size": (1640, 1232)},
                    buffer_count=2,
                    queue=False,
                )
                self.picam2.configure(cam_cfg)
                try:
                    self.picam2.set_controls({
                        "FrameDurationLimits": (33333, 33333),
                        "ScalerCrop": (0, 0, 3280, 2464),
                        "ExposureValue": -0.2,
                    })
                except Exception:
                    self.picam2.set_controls({"FrameDurationLimits": (33333, 33333)})
                self.picam2.start()
                time.sleep(0.3)
                print("[KAMERA] Anti-Lag Thread Aktif (Full FOV Standar - Kalibrasi v53).")
                return
            except Exception as e:
                print(f"[INFO] Inisialisasi Full-FOV Picamera2 fallback ({e})...")
                self.picam2 = None

        self.cap = cv2.VideoCapture(self.camera_index)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_ZOOM, 0)
        else:
            self.use_simulation = True

    def _grab_raw_frame(self) -> Tuple[bool, np.ndarray]:
        if self.use_simulation:
            return True, self._generate_simulation_frame()
        if self.picam2 is not None:
            try:
                frame_bgr = self.picam2.capture_array("main")
                return True, frame_bgr
            except Exception:
                return False, np.zeros((self.height, self.width, 3), dtype=np.uint8)
        if self.cap is not None and self.cap.isOpened():
            if self.cap.grab():
                ret, frame = self.cap.retrieve()
                if ret:
                    return True, frame
        return False, np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def _update_loop(self) -> None:
        while not self._stopped:
            ok, frame = self._grab_raw_frame()
            now = time.time()
            if ok and frame is not None:
                with self._lock:
                    self._latest_frame = frame
                    self._frame_id += 1
                    self._last_frame_time = now
            else:
                self.fail_count += 1
                if not self.use_simulation and (now - self._last_frame_time) > self.reconnect_after_s:
                    self._close_devices()
                    time.sleep(0.2)
                    self._init_hardware()
                    self.reconnect_count += 1
                    self.fail_count = 0
                    self._last_frame_time = time.time()
                time.sleep(0.01)
            if self.use_simulation:
                time.sleep(0.025)

    def read_latest(self, swap_rb: bool = False) -> Tuple[bool, np.ndarray, int]:
        with self._lock:
            if self._latest_frame is None:
                return False, np.zeros((self.height, self.width, 3), dtype=np.uint8), 0
            frame = self._latest_frame.copy()
            fid = self._frame_id
        if swap_rb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return True, frame, fid

    def _generate_simulation_frame(self) -> np.ndarray:
        self.sim_step += 1
        frame = np.full((self.height, self.width, 3), (95, 92, 98), dtype=np.uint8)
        poly = np.array(DEFAULT_FIELD_POLYGON_POINTS, dtype=np.int32)
        cv2.fillPoly(frame, [poly], (163, 161, 172))
        cv2.rectangle(frame, (80, 350), (540, 425), (163, 161, 172), -1)

        offset = int(2 * math.sin(self.sim_step * 0.05))
        # Tumpukan 2 Kotak di Dalam Lapangan (TARGET Baris 1 Terdekat, y_bot=308):
        # Kotak Biru di bawah (#2) + Kotak Merah di atas (#1 AMBIL DULU)
        cv2.rectangle(frame, (250 + offset, 196), (355 + offset, 308), (185, 96, 40), -1)
        cv2.rectangle(frame, (252 + offset, 86), (353 + offset, 193), (140, 62, 168), -1)
        # Kotak Baris ke-2 di Dalam Lapangan (lebih jauh dari kamera, y_bot=282 -> #3):
        cv2.rectangle(frame, (148, 194), (228, 282), (185, 96, 40), -1)
        # Tumpukan 2 Kotak di Luar Lapangan pada lantai samping kanan (NON TARGET - Tidak Diambil):
        cv2.rectangle(frame, (475, 225), (585, 330), (140, 62, 168), -1)
        cv2.rectangle(frame, (478, 120), (582, 223), (185, 96, 40), -1)
        return frame

    def _close_devices(self) -> None:
        if self.picam2 is not None:
            try:
                self.picam2.stop()
                self.picam2.close()
            except Exception:
                pass
            self.picam2 = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def release(self) -> None:
        self._stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._close_devices()

    @property
    def frame_age_s(self) -> float:
        """Usia frame terakhir dalam detik; 0.0 bila belum ada frame sama sekali."""
        if self._last_frame_time <= 0.0:
            return 0.0
        return time.time() - self._last_frame_time

    @property
    def is_healthy(self) -> bool:
        """True bila frame terakhir lebih baru daripada ``reconnect_after_s``.

        Dipakai oleh node ROS 2 untuk melaporkan status kamera dan menahan publikasi
        gambar ketika aliran frame berhenti (kabel lepas, kamera diambil proses lain).
        """
        if self._last_frame_time <= 0.0:
            return False
        return self.frame_age_s < self.reconnect_after_s

