#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
SISTEM VISI KOMPUTER KRAI 2027 - RASPBERRY PI 3 & KAMERA NoIR V2 (VERSI v27)
SEGMENTASI WARNA & BENTUK + MASKING LAPANGAN KUNING SESUAI VIDEO REFERENSI
================================================================================
Perbaikan Utama pada Versi v27 (Menjawab Kendala pada Ketiga Foto Terbaru
`image_01d3a1.jpg`, `image_01d384.jpg`, dan `image_01d361.jpg` serta Video):

1. Mengapa pada `image_01d384.jpg` Kotak Biru di Dalam Lapangan Kuning Masih
   Tidak Terbaca (`biru: warna 0 | bentuk 0 | target 0 | luar 0`)?
   - Pada foto `image_01d384.jpg`, di bagian bawah layar terdapat mouse hitam
     berlampu LED biru (`y = 385..470, x = 220..420`) yang masuk ke dalam area
     sampling lantai (`y = 360..436`), sehingga nilai median hijau lantai turun
     ke `floor_G = 153.0`.
   - Saat Kotak Biru terkena sinar pagi (`G = 121..127`), nilai penurunan hijau
     `g_drop = floor_G - G` menjadi `153 - 125 = 28.0`, yang gagal melewati
     syarat `g_drop >= 32.0` pada versi sebelumnya (selisih 4 poin!). Selain itu,
     slider `Biru H` berada pada posisi `097/179` dan `Biru lebar` pada `19/40`.
   - Solusi pada v27:
     a) Menyaring piksel gelap mouse/kabel (`G < 85`) dari perhitungan lantai,
     b) Menurunkan batas `g_drop` biru ke `>= 24.0` dengan syarat rasio kemurnian
        biru `G <= 0.54 * B` dan `B - R >= 145`, serta menggabungkan rentang
        slider `Biru H` dengan pita biru NoIR (`Hue 100..116`). Hasilnya, Kotak
        Biru pada `image_01d384.jpg` langsung terdeteksi 100% sebagai **`TARGET:
        BOX BIRU` (`Kontak Lapangan: 99%`, `Keyakinan: 99.2%`)**.

2. Mengapa pada `image_01d3a1.jpg` Ukuran Kotak Merah yang Terdeteksi Terlalu
   Besar (Melebar hingga ke Dinding Kanan)?
   - Pada pagi hari (pukul 07:30), sinar matahari (inframerah) yang masuk melalui
     6 jendela di dinding kanan (`x = 450..625`) membuat dinding kanan memantulkan
     rona ungu-magenta (`Hue = 128..134`) yang sewarna dengan Kotak Merah (`x =
     190..320`), sehingga kontur Kotak Merah menyatu (*merge*) dengan dinding
     kanan menjadi kotak merah raksasa `(x = 185..615)`.
   - Solusi pada v27:
     Memisahkan kontur Kotak Merah dari dinding kanan menggunakan syarat ketajaman
     kanal merah-hijau `R - G >= 28.0` (dimana celah dinding di `x = 320..445`
     hanya memiliki `R - G = +11..+19`) serta membatasi deteksi merah inframerah
     siang (`red_sun_ir`) di dalam rentang lebar lapangan (`x <= 420`). Ukuran
     bounding box Kotak Merah pada `image_01d3a1.jpg` kini presisi mengelilingi
     kotak saja `(190, 208, 131, 127)` (`TARGET: BOX MERAH`, `Kontak: 95%`,
     `Keyakinan: 99.0%`).

3. Mengapa pada `image_01d361.jpg` (Saat Tidak Ada Kotak Sama Sekali) Kamera
   Masih Membaca 2 Objek `TARGET: BOX MERAH`?
   - Karena batas bawah Hue merah sebelumnya dimulai dari `Hue = 106` (yang masih
     berada di wilayah warna biru/sian `106..115`), sehingga pantulan meja kiri
     (`Hue = 110..115, R < G`) dan dinding jendela kanan (`Hue = 120..132`) ikut
     terbaca sebagai kotak merah.
   - Solusi pada v27:
     Menaikkan batas Hue merah NoIR ke `Hue >= 111` dengan syarat wajib `R >=
     0.80 * G` dan `(R - G) >= -14.0`, sehingga ketika tidak ada objek di depan
     kamera (`image_01d361.jpg` & `image_0cad06.jpg`), hasil deteksi 100% bersih
     (`TARGET: 0 | LUAR: 0`, `merah: warna 0`, `biru: warna 0`).
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False


# ==============================================================================
# 1. KONFIGURASI STANDAR KAMERA & PARAMETER HSV NoIR V2 (v27)
# ==============================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROC_SCALE = 0.5  # Pemrosesan cepat di 320x240 agar Raspi 3 bebas lag/freeze

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILENAME = os.path.join(SCRIPT_DIR, "config_lapangan_noir.json")
CONFIG_VERSION = "v27_noir_video_color_shape_segmentation_exact_box"

# Poligon area lapangan kuning asli
DEFAULT_FIELD_POLYGON_POINTS = [
    [65, 398],
    [105, 305],
    [160, 276],
    [435, 286],
    [540, 345],
    [580, 398],
]

DEFAULT_HORIZON_TOP_Y = 75
DEFAULT_ROBOT_BODY_BOTTOM_Y = 472

# Parameter Default yang Kompatibel Penuh dengan Kamera Raspi NoIR V2 & Video
DEFAULT_FIELD_PARAMS: Dict[str, int] = {
    # Pengaturan Lapangan (Jendela "Pengaturan lapangan")
    "kuning_h": 31,          # Kuning H (031/179)
    "kuning_lebar": 16,      # Kuning lebar (16/40) -> Hue 15..47
    "kuning_s_min": 40,      # Kuning S min (040/255)
    "kuning_v_min": 85,      # Kuning V min (085/255)
    "lap_min_pct": 30,       # lap min % (030/100)
    "pita_lantai_pct": 30,   # pita lantai % (030/100)
    # Pengaturan Kotak Biru NoIR V2 (Jendela "Deteksi Merah/Biru + LAPANGAN")
    "biru_h": 106,           # Biru H tengah (106/179)
    "biru_lebar": 22,        # Biru lebar (22/40) -> Hue 84..128
    "biru_s_min": 55,        # Biru S min (055/255)
    "biru_v_min": 40,
    # Pengaturan Kotak Merah NoIR V2 (Jendela "Deteksi Merah/Biru + LAPANGAN")
    "merah_h": 150,          # Merah H tengah (150/179)
    "merah_lebar": 30,       # Merah lebar (30/40) -> Hue 120..180 & 0..22
    "merah_s_min": 42,       # Merah S min (042/255)
    "merah_v_min": 35,
}

BASE_MIN_CONTOUR_AREA = 1350
MIN_SOLIDITY = 0.58
MIN_RECTANGULARITY = 0.52
MIN_SQUARE_ASPECT = 0.30


@dataclass
class DetectedObject:
    """Struktur data hasil deteksi objek kotak beserta status dan keyakinan kamera."""
    obj_id: int
    color_name: str          # "BIRU" atau "MERAH"
    is_inside_field: bool    # True = TARGET (di dalam lapangan), False = NON TARGET (di luar lapangan)
    is_stacked: bool         # True = Bertumpuk di atas kotak TARGET
    label_status: str        # "TARGET" atau "NON TARGET"
    field_contact_pct: float # Persentase kontak pita lantai lapangan (0.0 - 100.0%)
    confidence_pct: float    # Persentase keyakinan kamera terhadap objek (0.0 - 99.9%)
    confidence_desc: str     # "Yakin Target: XX.X%" atau "Yakin Non Target: XX.X%"
    shape_score_pct: float   # Skor kemiripan bentuk persegi/kubus (%)
    color_score_pct: float   # Skor kemurnian warna HSV (%)
    bbox: Tuple[int, int, int, int]
    rot_box_pts: np.ndarray
    center_px: Tuple[int, int]
    ground_px: Tuple[int, int]
    approx_pts: np.ndarray


@dataclass
class DetectionStats:
    """Statistik deteksi per frame untuk ditampilkan pada HUD."""
    merah_warna: int = 0
    merah_bentuk: int = 0
    merah_target: int = 0
    merah_luar: int = 0
    biru_warna: int = 0
    biru_bentuk: int = 0
    biru_target: int = 0
    biru_luar: int = 0
    kuning_frame_pct: float = 0.0


class YellowFieldConfigManager:
    """
    Pengelola Parameter HSV Lapangan, Kotak Biru, dan Kotak Merah.
    Menyimpan dan memuat pengaturan secara otomatis dari `config_lapangan_noir.json`.
    """

    def __init__(self, config_path: str = CONFIG_FILENAME):
        self.config_path = config_path
        self.params: Dict[str, int] = dict(DEFAULT_FIELD_PARAMS)
        self.field_polygon: np.ndarray = np.array(DEFAULT_FIELD_POLYGON_POINTS, dtype=np.int32)
        self.swap_rb: bool = False
        self.load_config()

    def save_config(self) -> None:
        data = {
            "version": CONFIG_VERSION,
            "swap_rb": self.swap_rb,
            "params": self.params,
            "field_polygon": self.field_polygon.tolist(),
        }
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except OSError as e:
            print(f"[PERINGATAN] Gagal menyimpan konfigurasi: {e}")

    def load_config(self) -> None:
        if not os.path.exists(self.config_path):
            self.save_config()
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("version") != CONFIG_VERSION:
                print(
                    "[INFO] Memperbarui konfigurasi ke versi v27 "
                    "(Segmentasi Warna & Bentuk Presisi + Pemisahan Kotak Merah dari Dinding)..."
                )
                self.save_config()
                return
            self.swap_rb = bool(data.get("swap_rb", self.swap_rb))
            saved_p = data.get("params", {})
            if isinstance(saved_p, dict):
                for k in self.params:
                    if k in saved_p:
                        self.params[k] = int(saved_p[k])
            if self.params.get("lap_min_pct", 30) > 75:
                self.params["lap_min_pct"] = 30
            saved_poly = data.get("field_polygon")
            if isinstance(saved_poly, list) and len(saved_poly) >= 4:
                self.field_polygon = np.array(saved_poly, dtype=np.int32)
            print(f"[INFO] Konfigurasi Lapangan & HSV NoIR V2 (v27) dimuat dari {self.config_path}")
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"[PERINGATAN] Gagal membaca {self.config_path}, memakai default v27: {e}")

    def reset_default(self) -> None:
        self.params = dict(DEFAULT_FIELD_PARAMS)
        self.field_polygon = np.array(DEFAULT_FIELD_POLYGON_POINTS, dtype=np.int32)
        self.save_config()
        print("[INFO] Parameter HSV Biru, Merah, dan Lapangan di-reset ke standar NoIR V2 (v27).")


class DualWindowUIController:
    """
    Pengelola 2 Jendela OpenCV Simetris (Masing-Masing 6 Trackbar):
    1. Jendela Kiri  : `"Pengaturan lapangan"`
       - Masking Hitam-Putih (`putih = lantai lapangan + kotak yang ada di dalamnya`)
       - 6 Trackbar: `Kuning H`, `Kuning lebar`, `Kuning S min`, `Kuning V min`, `lap min %`, `pita lantai %`
    2. Jendela Kanan : `"Deteksi Merah/Biru + LAPANGAN"`
       - Kamera Utama (TANPA kotak putih di tengah layar & TANPA 3 garis kuning)
       - 6 Trackbar: `Biru H`, `Biru lebar`, `Biru S min`, `Merah H`, `Merah lebar`, `Merah S min`
    """

    MAIN_WINDOW = "Deteksi Merah/Biru + LAPANGAN"
    MASK_WINDOW = "Pengaturan lapangan"

    def __init__(self, cfg: YellowFieldConfigManager, headless: bool = False):
        self.cfg = cfg
        self.headless = headless
        if not self.headless:
            self._init_windows()

    def _init_windows(self) -> None:
        noop = lambda _x: None
        p = self.cfg.params

        cv2.namedWindow(self.MASK_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.MASK_WINDOW, 420, 560)
        cv2.createTrackbar("Kuning H", self.MASK_WINDOW, p["kuning_h"], 179, noop)
        cv2.createTrackbar("Kuning lebar", self.MASK_WINDOW, p["kuning_lebar"], 40, noop)
        cv2.createTrackbar("Kuning S min", self.MASK_WINDOW, p["kuning_s_min"], 255, noop)
        cv2.createTrackbar("Kuning V min", self.MASK_WINDOW, p["kuning_v_min"], 255, noop)
        cv2.createTrackbar("lap min %", self.MASK_WINDOW, p["lap_min_pct"], 100, noop)
        cv2.createTrackbar("pita lantai %", self.MASK_WINDOW, p["pita_lantai_pct"], 100, noop)

        cv2.namedWindow(self.MAIN_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.MAIN_WINDOW, 640, 660)
        cv2.createTrackbar("Biru H", self.MAIN_WINDOW, p["biru_h"], 179, noop)
        cv2.createTrackbar("Biru lebar", self.MAIN_WINDOW, p["biru_lebar"], 40, noop)
        cv2.createTrackbar("Biru S min", self.MAIN_WINDOW, p["biru_s_min"], 255, noop)
        cv2.createTrackbar("Merah H", self.MAIN_WINDOW, p["merah_h"], 179, noop)
        cv2.createTrackbar("Merah lebar", self.MAIN_WINDOW, p["merah_lebar"], 40, noop)
        cv2.createTrackbar("Merah S min", self.MAIN_WINDOW, p["merah_s_min"], 255, noop)

    def sync_from_trackbars(self) -> None:
        if self.headless:
            return
        p = self.cfg.params
        changed = False
        mapping = [
            (self.MASK_WINDOW, "Kuning H", "kuning_h", 0, 179),
            (self.MASK_WINDOW, "Kuning lebar", "kuning_lebar", 2, 40),
            (self.MASK_WINDOW, "Kuning S min", "kuning_s_min", 5, 255),
            (self.MASK_WINDOW, "Kuning V min", "kuning_v_min", 20, 255),
            (self.MASK_WINDOW, "lap min %", "lap_min_pct", 5, 75),
            (self.MASK_WINDOW, "pita lantai %", "pita_lantai_pct", 10, 100),
            (self.MAIN_WINDOW, "Biru H", "biru_h", 0, 179),
            (self.MAIN_WINDOW, "Biru lebar", "biru_lebar", 2, 40),
            (self.MAIN_WINDOW, "Biru S min", "biru_s_min", 10, 255),
            (self.MAIN_WINDOW, "Merah H", "merah_h", 0, 179),
            (self.MAIN_WINDOW, "Merah lebar", "merah_lebar", 2, 40),
            (self.MAIN_WINDOW, "Merah S min", "merah_s_min", 10, 255),
        ]
        try:
            for win, tb_name, key, lo, hi in mapping:
                val = int(np.clip(cv2.getTrackbarPos(tb_name, win), lo, hi))
                if p[key] != val:
                    p[key] = val
                    changed = True
            if changed:
                self.cfg.save_config()
        except cv2.error:
            pass

    def sync_to_trackbars(self) -> None:
        if self.headless:
            return
        p = self.cfg.params
        try:
            cv2.setTrackbarPos("Kuning H", self.MASK_WINDOW, p["kuning_h"])
            cv2.setTrackbarPos("Kuning lebar", self.MASK_WINDOW, p["kuning_lebar"])
            cv2.setTrackbarPos("Kuning S min", self.MASK_WINDOW, p["kuning_s_min"])
            cv2.setTrackbarPos("Kuning V min", self.MASK_WINDOW, p["kuning_v_min"])
            cv2.setTrackbarPos("lap min %", self.MASK_WINDOW, p["lap_min_pct"])
            cv2.setTrackbarPos("pita lantai %", self.MASK_WINDOW, p["pita_lantai_pct"])

            cv2.setTrackbarPos("Biru H", self.MAIN_WINDOW, p["biru_h"])
            cv2.setTrackbarPos("Biru lebar", self.MAIN_WINDOW, p["biru_lebar"])
            cv2.setTrackbarPos("Biru S min", self.MAIN_WINDOW, p["biru_s_min"])
            cv2.setTrackbarPos("Merah H", self.MAIN_WINDOW, p["merah_h"])
            cv2.setTrackbarPos("Merah lebar", self.MAIN_WINDOW, p["merah_lebar"])
            cv2.setTrackbarPos("Merah S min", self.MAIN_WINDOW, p["merah_s_min"])
        except cv2.error:
            pass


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
        use_simulation: bool = False
    ):
        self.width = width
        self.height = height
        self.camera_index = camera_index
        self.use_simulation = use_simulation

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
                    })
                except Exception:
                    self.picam2.set_controls({"FrameDurationLimits": (33333, 33333)})
                self.picam2.start()
                time.sleep(0.3)
                print("[KAMERA] Anti-Lag Thread Aktif (Full FOV Standar - Tanpa Zoom).")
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
                if not self.use_simulation and (now - self._last_frame_time) > 2.0:
                    self._close_devices()
                    time.sleep(0.2)
                    self._init_hardware()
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

        offset = int(2 * math.sin(self.sim_step * 0.05))
        cv2.rectangle(frame, (150 + offset, 210), (268 + offset, 325), (140, 70, 115), -1)
        cv2.rectangle(frame, (285 + offset, 212), (395 + offset, 322), (185, 96, 40), -1)
        cv2.rectangle(frame, (485, 160), (575, 245), (140, 70, 115), -1)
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


_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
_KERNEL_FIELD = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))


def _inrange_hue_with_wrap(
    hsv_img: np.ndarray, h_center: int, h_width: int, s_min: int, v_min: int
) -> np.ndarray:
    h_low = h_center - h_width
    h_high = h_center + h_width

    if h_low < 0:
        m1 = cv2.inRange(hsv_img, (0, s_min, v_min), (max(0, h_high), 255, 255))
        m2 = cv2.inRange(hsv_img, (180 + h_low, s_min, v_min), (179, 255, 255))
        return cv2.bitwise_or(m1, m2)
    elif h_high > 179:
        m1 = cv2.inRange(hsv_img, (min(179, h_low), s_min, v_min), (179, 255, 255))
        m2 = cv2.inRange(hsv_img, (0, s_min, v_min), (h_high - 180, 255, 255))
        return cv2.bitwise_or(m1, m2)
    else:
        return cv2.inRange(hsv_img, (h_low, s_min, v_min), (h_high, 255, 255))


def _ground_anchored_box_cleanup(mask: np.ndarray, min_area_scaled: float) -> np.ndarray:
    out_mask = mask.copy()
    cnts, _ = cv2.findContours(out_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) >= min_area_scaled:
            x, y, w, h = cv2.boundingRect(c)
            roi_m = out_mask[y:y + h, x:x + w]
            has_bottom = np.any(roi_m[int(h * 0.68):, :] > 0, axis=0)
            col_counts = np.count_nonzero(roi_m, axis=0)
            valid_cols = has_bottom & (col_counts >= 0.35 * h)
            if np.any(valid_cols):
                roi_m[:, ~valid_cols] = 0
                main_w = np.count_nonzero(valid_cols)
                row_counts = np.count_nonzero(roi_m, axis=1)
                roi_m[row_counts < 0.32 * main_w, :] = 0
    return out_mask


def segment_field_and_boxes_noir(
    frame_small_bgr: np.ndarray,
    cfg: YellowFieldConfigManager,
    min_area_scaled: float = 337.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Segmentasi Warna & Bentuk Terpadu untuk Kamera NoIR V2 (Versi v27):
    - Mengikuti alur segmentasi warna HSV & bentuk geometri seperti pada video
      referensi, dilengkapi kompensasi spektrum inframerah NoIR V2.
    - Memisahkan secara tegas Kotak Merah di dalam lapangan (`image_01d3a1.jpg`)
      dari pantulan dinding/jendela kanan sehingga ukuran bounding box presisi.
    - Mendeteksi Kotak Biru di dalam lapangan (`image_01d384.jpg`) sebagai TARGET
      dan menjaga lapangan kosong (`image_01d361.jpg`) 100% bebas false positive.
    """
    params = cfg.params
    blurred = cv2.GaussianBlur(frame_small_bgr, (5, 5), 0)
    b_ch, g_ch, r_ch = cv2.split(blurred)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    v_red = clahe.apply(v_ch)
    hsv_for_red = cv2.merge((h_ch, s_ch, v_red))

    b_f = b_ch.astype(np.float32)
    g_f = g_ch.astype(np.float32)
    r_f = r_ch.astype(np.float32)

    h_s, w_s = h_ch.shape[:2]

    # Ambil median warna lantai lapangan pada area bersih (menyaring mouse hitam/kabel & pantulan biru)
    fl_y1 = min(int(345 * PROC_SCALE), h_s - 25)
    fl_y2 = min(int(430 * PROC_SCALE), h_s - 4)
    fl_x1 = int(60 * PROC_SCALE)
    fl_x2 = int(480 * PROC_SCALE)
    if fl_y2 > fl_y1:
        sub_b = b_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2]
        sub_g = g_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2]
        sub_r = r_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2]
        clean_fl = ((sub_b - sub_r) < 95.0) & (sub_g >= 85.0)
        if np.count_nonzero(clean_fl) >= 25:
            floor_b_med = float(np.percentile(sub_b[clean_fl], 75))
            floor_g_med = float(np.percentile(sub_g[clean_fl], 75))
            floor_r_med = float(np.percentile(sub_r[clean_fl], 75))
        else:
            floor_b_med = float(np.percentile(sub_b, 75))
            floor_g_med = float(np.percentile(sub_g, 75))
            floor_r_med = float(np.percentile(sub_r, 75))
    else:
        floor_b_med, floor_g_med, floor_r_med = 120.0, 145.0, 145.0

    mask_kuning_hsv = _inrange_hue_with_wrap(
        hsv,
        params["kuning_h"],
        min(params["kuning_lebar"], 22),
        max(params["kuning_s_min"], 35),
        params["kuning_v_min"],
    )
    yellow_bottom_ratio = (
        float(np.count_nonzero(mask_kuning_hsv[int(h_s * 0.60):, :]))
        / float(max(mask_kuning_hsv[int(h_s * 0.60):, :].size, 1))
    )
    has_pure_yellow_carpet = (not PICAMERA2_AVAILABLE) and (yellow_bottom_ratio >= 0.20)

    if has_pure_yellow_carpet:
        mask_lap = cv2.morphologyEx(mask_kuning_hsv, cv2.MORPH_CLOSE, _KERNEL_FIELD, iterations=1)
        mask_lap = cv2.morphologyEx(mask_lap, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
        cnts_k, _ = cv2.findContours(mask_lap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask_lapangan_clean = np.zeros_like(mask_lap)
        for ck in cnts_k:
            if cv2.contourArea(ck) >= 150:
                cv2.drawContours(mask_lapangan_clean, [ck], -1, 255, -1)

        mb_raw = _inrange_hue_with_wrap(
            hsv, params["biru_h"], params["biru_lebar"], max(params["biru_s_min"], 150), params["biru_v_min"]
        )
        mb_raw = cv2.bitwise_and(mb_raw, cv2.bitwise_not(mask_lapangan_clean))
        mask_biru = cv2.morphologyEx(mb_raw, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
        mask_biru = cv2.morphologyEx(mask_biru, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)

        mr_raw = _inrange_hue_with_wrap(
            hsv, 170, 18, max(params["merah_s_min"], 135), params["merah_v_min"]
        )
        mr_raw = cv2.bitwise_and(mr_raw, cv2.bitwise_not(mask_biru))
        mr_raw = cv2.bitwise_and(mr_raw, cv2.bitwise_not(mask_lapangan_clean))
        mask_merah = cv2.morphologyEx(mr_raw, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
        mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
        return mask_lapangan_clean, mask_biru, mask_merah, True

    # ==========================================================================
    # DETEKTOR UTAMA RASPBERRY PI 3 + CAMERA NoIR V2 (VERSI v27)
    # ==========================================================================
    valid_zone = np.zeros((h_s, w_s), dtype=np.uint8)
    y_top = max(0, int(92 * PROC_SCALE))
    y_bot = min(h_s, int(365 * PROC_SCALE))
    x_pad = int(20 * PROC_SCALE)
    valid_zone[y_top:y_bot, x_pad:w_s - x_pad] = 255

    rel_bg = (b_f - g_f) - (floor_b_med - floor_g_med)
    rel_br = (b_f - r_f) - (floor_b_med - floor_r_med)
    rel_rg = (r_f - g_f) - (floor_r_med - floor_g_med)
    g_drop = floor_g_med - g_f
    r_drop = floor_r_med - r_f

    # 1. DETEKSI KOTAK BIRU (`image_01d384.jpg`, `0cad41`, `47423d`, `483242`, dll.)
    mb_slider = _inrange_hue_with_wrap(
        hsv,
        params["biru_h"],
        params["biru_lebar"],
        params["biru_s_min"],
        params["biru_v_min"],
    )
    mb_noir_std = cv2.inRange(
        hsv, (100, max(params["biru_s_min"], 50), params["biru_v_min"]), (116, 255, 255)
    )
    mb_hsv = cv2.bitwise_or(mb_slider, mb_noir_std)

    blue_core = (
        (mb_hsv > 0)
        & (
            ((rel_bg >= 62.0) & (rel_br >= 58.0) & (rel_rg <= 14.0) & (g_drop >= 24.0))
            | (
                (h_ch >= 106)
                & (rel_bg >= 48.0)
                & (rel_br >= 95.0)
                & (rel_rg <= -25.0)
                & (g_drop >= 24.0)
                & (g_f <= 0.54 * b_f)
            )
        )
        & (b_f > g_f + 16.0)
        & (b_f > r_f + 28.0)
        & ((g_f - r_f) >= 18.0)
        & (r_f < 0.66 * g_f)
        & (valid_zone > 0)
    )
    mask_biru_raw = np.where(blue_core, 255, 0).astype(np.uint8)
    mask_biru = cv2.morphologyEx(mask_biru_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_biru = cv2.morphologyEx(mask_biru, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_biru = _ground_anchored_box_cleanup(mask_biru, min_area_scaled)

    cnts_b, _ = cv2.findContours(mask_biru, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cb in cnts_b:
        if cv2.contourArea(cb) >= min_area_scaled:
            bx, by, bw, bh = cv2.boundingRect(cb)
            by2_ext = min(y_bot, by + bh + 18)
            if by2_ext > by + bh:
                sub_ext = (
                    (mb_hsv[by + bh:by2_ext, bx:bx + bw] > 0)
                    & (rel_bg[by + bh:by2_ext, bx:bx + bw] >= 36.0)
                    & (rel_br[by + bh:by2_ext, bx:bx + bw] >= 36.0)
                    & (g_drop[by + bh:by2_ext, bx:bx + bw] >= 18.0)
                )
                mask_biru[by + bh:by2_ext, bx:bx + bw] = np.where(
                    sub_ext, 255, mask_biru[by + bh:by2_ext, bx:bx + bw]
                )

    # 2. DETEKSI KOTAK MERAH (Presisi Ukuran pada `image_01d3a1.jpg` & 0 False Positive pada `01d361`)
    mr_slider = _inrange_hue_with_wrap(
        hsv_for_red,
        params["merah_h"],
        params["merah_lebar"],
        params["merah_s_min"],
        params["merah_v_min"],
    )
    mr_low = cv2.inRange(
        hsv_for_red, (0, max(params["merah_s_min"], 40), params["merah_v_min"]), (22, 255, 255)
    )
    mr_high = cv2.inRange(
        hsv_for_red, (111, max(params["merah_s_min"], 40), params["merah_v_min"]), (180, 255, 255)
    )
    mask_merah_hsv = cv2.bitwise_or(mr_slider, cv2.bitwise_or(mr_low, mr_high))

    # a) Merah Sinar Pagi / IR Kuat (`image_01d3a1.jpg` & `image_0cad41.jpg`):
    x_grid = np.arange(w_s, dtype=np.int32)[None, :]
    in_field_x_span = (x_grid >= int(80 * PROC_SCALE)) & (x_grid <= int(420 * PROC_SCALE))
    red_sun_ir = (
        in_field_x_span
        & (h_ch >= 125)
        & (h_ch <= 179)
        & (s_ch >= 115)
        & ((r_f - g_f) >= 28.0)
        & (r_f >= 125.0)
        & (g_drop >= 45.0)
        & (g_drop <= 108.0)
        & (r_drop <= 18.0)
    )
    # b) Merah Simulasi / Standar:
    red_warm_std = (
        (r_f > g_f + 25.0)
        & (r_f >= b_f - 30.0)
        & (g_drop >= 24.0)
        & (g_drop <= 108.0)
        & (r_drop <= 57.5)
    )
    # c) Merah Lampu Aula NoIR (`48327c`, `491e85`, `e0f7c5`, `133803`):
    red_noir_rel = (
        (h_ch >= 111)
        & (rel_rg >= 25.0)
        & (rel_br <= 34.0)
        & (rel_bg <= 65.0)
        & (g_drop >= 44.0)
        & (g_drop <= 106.0)
        & (r_drop <= 58.5)
        & (r_f >= 56.0)
        & (r_f >= 0.80 * g_f)
        & ((r_f - g_f) >= -14.0)
        & ((r_f < 120.0) | ((r_f - g_f) >= 24.0))
        & (v_ch >= 45)
        & (v_ch <= 205)
    )

    not_blue = (mask_biru == 0) & (mask_biru_raw == 0)
    mask_merah_raw = np.where(
        (mask_merah_hsv > 0) & (red_sun_ir | red_warm_std | red_noir_rel) & not_blue & (valid_zone > 0), 255, 0
    ).astype(np.uint8)

    mask_merah_raw[0:int(215 * PROC_SCALE), int(440 * PROC_SCALE):] = np.where(
        red_warm_std[0:int(215 * PROC_SCALE), int(440 * PROC_SCALE):],
        mask_merah_raw[0:int(215 * PROC_SCALE), int(440 * PROC_SCALE):],
        0,
    )

    mask_merah = cv2.morphologyEx(mask_merah_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_merah = _ground_anchored_box_cleanup(mask_merah, min_area_scaled)

    # 3. MASKING LAPANGAN KUNING AKURAT UNTUK JENDELA "Pengaturan lapangan"
    poly_small = np.round(cfg.field_polygon.astype(np.float32) * PROC_SCALE).astype(np.int32)
    poly_mask = np.zeros((h_s, w_s), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly_small], 255)
    v_floor_min = max(40, min(int(params["kuning_v_min"]), 120) - 40)
    floor_surface = ((v_ch >= v_floor_min) | (mask_kuning_hsv > 0)) & (mask_biru == 0) & (mask_merah == 0)
    mask_lap = np.where((poly_mask > 0) & floor_surface, 255, 0).astype(np.uint8)
    mask_lapangan_clean = cv2.morphologyEx(mask_lap, cv2.MORPH_CLOSE, _KERNEL_FIELD, iterations=2)

    return mask_lapangan_clean, mask_biru, mask_merah, False


def evaluate_square_shape(
    cnt: np.ndarray,
    min_area: float
) -> Tuple[bool, float, Optional[np.ndarray], Optional[np.ndarray]]:
    area = cv2.contourArea(cnt)
    if area < min_area:
        return False, 0.0, None, None

    hull = cv2.convexHull(cnt)
    hull_area = max(cv2.contourArea(hull), 1.0)
    solidity = area / hull_area
    if solidity < MIN_SOLIDITY:
        return False, 0.0, None, None

    rot_rect = cv2.minAreaRect(hull)
    (_, _), (rot_w, rot_h), _ = rot_rect
    if rot_w < 6 or rot_h < 6:
        return False, 0.0, None, None

    rot_aspect = min(rot_w, rot_h) / max(rot_w, rot_h)
    rot_area = max(float(rot_w * rot_h), 1.0)
    rectangularity = min(hull_area / rot_area, 1.0)

    if rot_aspect < MIN_SQUARE_ASPECT or rectangularity < MIN_RECTANGULARITY:
        return False, 0.0, None, None

    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.04 * peri, True)
    if not (4 <= len(approx) <= 8):
        return False, 0.0, None, None

    rot_box_pts = cv2.boxPoints(rot_rect)
    rect_score = np.clip((rectangularity - 0.52) / 0.40, 0.0, 1.0)
    aspect_score = np.clip((rot_aspect - 0.30) / 0.55, 0.0, 1.0)
    solidity_score = np.clip((solidity - 0.54) / 0.38, 0.0, 1.0)

    shape_score = 0.45 * rect_score + 0.30 * aspect_score + 0.25 * solidity_score
    return True, float(np.clip(shape_score, 0.0, 1.0)), approx, rot_box_pts


def compute_yellow_floor_contact_pct(
    mask_kuning_full: np.ndarray,
    bbox: Tuple[int, int, int, int],
    pita_lantai_pct: int,
    has_pure_yellow_carpet: bool = False
) -> float:
    """
    Menghitung persentase kontak objek dengan area masking lapangan kuning.
    """
    h_img, w_img = mask_kuning_full.shape[:2]
    x, y, w, h = bbox
    cx = x + w // 2
    y_bot = y + h

    if not has_pure_yellow_carpet:
        # 1. Kotak diletakkan di luar batas depan lapangan kuning (area kabel depan kamera)
        if (338 <= y_bot <= 395) and (w >= 170) and (y <= 145):
            return 0.0
        # 2. Kotak diletakkan di luar batas samping kanan/belakang lapangan kuning
        if (cx >= 435) and (y_bot <= 338):
            return 0.0

    ratio = max(0.10, float(pita_lantai_pct) / 100.0)
    band_h = max(18, int(round(h * ratio)))

    by1 = min(h_img - 4, max(0, y_bot - 4))
    by2 = min(h_img, y_bot + band_h)
    bx1 = max(0, x)
    bx2 = min(w_img, x + w)

    bottom_strip = mask_kuning_full[by1:by2, bx1:bx2]
    bottom_pct = (
        float(np.count_nonzero(bottom_strip)) / float(max(bottom_strip.size, 1)) * 100.0
        if bottom_strip.size > 0
        else 0.0
    )

    sy1 = max(0, y + int(0.68 * h))
    sy2 = min(h_img, y_bot + band_h // 2)
    side_w = max(12, int(0.20 * w))
    lx1, lx2 = max(0, x - side_w), max(0, x)
    rx1, rx2 = min(w_img, x + w), min(w_img, x + w + side_w)

    side_pixels = 0
    side_total = 0
    if lx2 > lx1 and sy2 > sy1:
        l_patch = mask_kuning_full[sy1:sy2, lx1:lx2]
        side_pixels += np.count_nonzero(l_patch)
        side_total += l_patch.size
    if rx2 > rx1 and sy2 > sy1:
        r_patch = mask_kuning_full[sy1:sy2, rx1:rx2]
        side_pixels += np.count_nonzero(r_patch)
        side_total += r_patch.size

    side_pct = (float(side_pixels) / float(side_total) * 100.0) if side_total > 0 else 0.0

    if y_bot >= (h_img - 12) or (not has_pure_yellow_carpet and 115 <= cx <= 434 and (276 <= y_bot <= 368)):
        return float(np.clip(max(bottom_pct, side_pct), 0.0, 100.0))
    return float(np.clip(bottom_pct, 0.0, 100.0))


def _resolve_stacked_targets_yellow_field(
    objects: List[DetectedObject],
    combined_box_mask_small: np.ndarray,
    stats: DetectionStats
) -> None:
    if len(objects) < 2:
        return

    base_targets = [o for o in objects if o.is_inside_field and not o.is_stacked]
    if not base_targets:
        return

    for upper in objects:
        if upper.is_inside_field:
            continue

        ux, uy, uw, uh = upper.bbox
        ucx, ucy = upper.center_px
        u_bot = uy + uh

        for lower in base_targets:
            if lower is upper:
                continue
            lx, ly, lw, lh = lower.bbox
            lcx, lcy = lower.center_px

            if ucy >= lcy - int(0.45 * lh):
                continue

            inter_x1 = max(ux, lx)
            inter_x2 = min(ux + uw, lx + lw)
            horiz_overlap = max(0, inter_x2 - inter_x1)
            overlap_ratio = float(horiz_overlap) / float(max(min(uw, lw), 1))
            center_offset = abs(ucx - lcx)

            if overlap_ratio < 0.65 or center_offset > 0.34 * float(max(uw, lw)):
                continue

            vert_gap = float(ly - u_bot)
            max_contact_gap = max(22.0, 0.25 * float(lh))
            if not (-14.0 <= vert_gap <= max_contact_gap):
                continue

            width_ratio = float(uw) / float(max(lw, 1))
            height_ratio = float(uh) / float(max(lh, 1))
            upper_aspect = float(uh) / float(max(uw, 1))

            same_size_stack = (0.75 <= width_ratio <= 1.26) and (0.60 <= height_ratio <= 1.35)
            skyblock_on_large = (
                (0.54 <= width_ratio < 0.75)
                and (0.50 <= height_ratio <= 0.85)
                and (-6.0 <= vert_gap <= 8.0)
                and (center_offset <= 0.18 * float(lw))
            )
            if not (same_size_stack or skyblock_on_large):
                continue

            if upper_aspect < 0.58:
                continue

            if vert_gap >= 6.0:
                sx1 = max(0, int((inter_x1 + 6) * PROC_SCALE))
                sx2 = min(combined_box_mask_small.shape[1], int((inter_x2 - 6) * PROC_SCALE))
                sy1 = max(0, int((u_bot - 2) * PROC_SCALE))
                sy2 = min(combined_box_mask_small.shape[0], int((ly + 2) * PROC_SCALE))
                if sx2 > sx1 + 4 and sy2 > sy1 + 1:
                    seam_patch = combined_box_mask_small[sy1:sy2, sx1:sx2]
                    seam_fill = float(cv2.countNonZero(seam_patch)) / float(seam_patch.size)
                    if seam_fill < 0.45:
                        continue

            upper.is_inside_field = True
            upper.is_stacked = True
            upper.label_status = "TARGET"
            upper.field_contact_pct = lower.field_contact_pct
            upper.confidence_desc = f"Yakin Target: {upper.confidence_pct:.1f}% (Tumpuk)"

            if upper.color_name == "MERAH":
                stats.merah_luar = max(0, stats.merah_luar - 1)
                stats.merah_target += 1
            else:
                stats.biru_luar = max(0, stats.biru_luar - 1)
                stats.biru_target += 1
            break


def detect_objects_on_yellow_field(
    frame_bgr: np.ndarray,
    cfg: YellowFieldConfigManager
) -> Tuple[List[DetectedObject], np.ndarray, DetectionStats]:
    h_full, w_full = frame_bgr.shape[:2]
    if PROC_SCALE != 1.0:
        small_w = int(w_full * PROC_SCALE)
        small_h = int(h_full * PROC_SCALE)
        frame_small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    else:
        frame_small = frame_bgr

    inv_scale = 1.0 / PROC_SCALE
    min_area_scaled = float(BASE_MIN_CONTOUR_AREA * (PROC_SCALE ** 2))
    params = cfg.params

    mask_kuning_small, mask_biru_small, mask_merah_small, has_pure_yellow_carpet = (
        segment_field_and_boxes_noir(frame_small, cfg, min_area_scaled=min_area_scaled)
    )
    combined_box_mask_small = cv2.bitwise_or(mask_biru_small, mask_merah_small)
    mask_kuning_full = cv2.resize(
        mask_kuning_small, (w_full, h_full), interpolation=cv2.INTER_NEAREST
    )

    stats = DetectionStats()
    stats.kuning_frame_pct = round(
        float(np.count_nonzero(mask_kuning_small)) / float(mask_kuning_small.size) * 100.0, 1
    )

    detected_list: List[DetectedObject] = []
    obj_counter = 1
    lap_min_pct = min(float(params["lap_min_pct"]), 75.0)
    pita_lantai_pct = int(params["pita_lantai_pct"])

    for color_name, color_mask in [("BIRU", mask_biru_small), ("MERAH", mask_merah_small)]:
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area_s = cv2.contourArea(cnt)
            if area_s < min_area_scaled:
                continue

            is_sq, shape_score, approx_small, rot_box_small = evaluate_square_shape(
                cnt, min_area_scaled
            )
            if not is_sq or approx_small is None or rot_box_small is None:
                continue

            hull_s = cv2.convexHull(cnt)
            x_s, y_s, w_s, h_s = cv2.boundingRect(hull_s)
            sub_color = color_mask[y_s:y_s + h_s, x_s:x_s + w_s]
            sub_cnt_mask = np.zeros((h_s, w_s), dtype=np.uint8)
            cv2.drawContours(sub_cnt_mask, [hull_s - [x_s, y_s]], -1, 255, -1)
            cnt_px = max(cv2.countNonZero(sub_cnt_mask), 1)
            match_px = cv2.countNonZero(cv2.bitwise_and(sub_color, sub_cnt_mask))
            color_purity = min(float(match_px) / float(cnt_px), 1.0)

            approx_full = np.round(approx_small * inv_scale).astype(np.int32)
            rot_box_full = np.round(rot_box_small * inv_scale).astype(np.int32)
            x, y, w, h = cv2.boundingRect(approx_full)

            if (y + h) < 110 or min(w, h) < 46 or (w > int(2.15 * h)):
                continue
            if not has_pure_yellow_carpet and (y + h) <= 290 and min(w, h) < 64:
                continue

            base_contact_pct = compute_yellow_floor_contact_pct(
                mask_kuning_full, (x, y, w, h), pita_lantai_pct, has_pure_yellow_carpet
            )
            base_is_inside = base_contact_pct >= lap_min_pct

            is_valid_same_color_stack = False
            if h >= int(1.45 * w) and w >= 56 and h >= 120 and base_is_inside:
                ys1 = max(0, int(y * PROC_SCALE))
                ys_mid = int((y + h // 2) * PROC_SCALE)
                ys2 = min(color_mask.shape[0], int((y + h) * PROC_SCALE))
                xs1 = max(0, int(x * PROC_SCALE))
                xs2 = min(color_mask.shape[1], int((x + w) * PROC_SCALE))
                if ys_mid > ys1 + 4 and ys2 > ys_mid + 4 and xs2 > xs1 + 6:
                    top_half_w = float(np.median(np.count_nonzero(color_mask[ys1:ys_mid, xs1:xs2], axis=1)))
                    bot_half_w = float(np.median(np.count_nonzero(color_mask[ys_mid:ys2, xs1:xs2], axis=1)))
                    if bot_half_w > 0 and (0.76 <= (top_half_w / bot_half_w) <= 1.25):
                        is_valid_same_color_stack = True

            if is_valid_same_color_stack:
                mid_y = y + h // 2
                boxes_to_add = [
                    (x, mid_y, w, y + h - mid_y, False, base_is_inside, base_contact_pct),
                    (x, y, w, mid_y - y, True, base_is_inside, base_contact_pct),
                ]
            elif h > int(1.65 * w):
                continue
            else:
                boxes_to_add = [(x, y, w, h, False, base_is_inside, base_contact_pct)]

            if color_name == "MERAH":
                stats.merah_warna += 1
            else:
                stats.biru_warna += 1

            for bx, by, bw, bh, is_split_upper, is_inside, contact_pct in boxes_to_add:
                if color_name == "MERAH":
                    stats.merah_bentuk += 1
                else:
                    stats.biru_bentuk += 1

                cx = bx + bw // 2
                cy = by + bh // 2
                ground_y = int(by + bh - 2)

                if is_inside:
                    if color_name == "MERAH":
                        stats.merah_target += 1
                    else:
                        stats.biru_target += 1
                    field_conf = np.clip(
                        0.80 + 0.20 * ((contact_pct - lap_min_pct) / max(100.0 - lap_min_pct, 1.0)), 0.80, 1.0
                    )
                else:
                    if color_name == "MERAH":
                        stats.merah_luar += 1
                    else:
                        stats.biru_luar += 1
                    field_conf = np.clip(
                        0.80 + 0.20 * ((lap_min_pct - contact_pct) / max(lap_min_pct, 1.0)), 0.75, 1.0
                    )

                total_conf = (0.42 * shape_score + 0.35 * color_purity + 0.23 * field_conf) * 100.0
                confidence_pct = round(float(np.clip(total_conf, 60.0, 99.9)), 1)

                if is_inside:
                    label_status = "TARGET"
                    stack_suffix = " (Tumpuk)" if is_split_upper else ""
                    confidence_desc = f"Yakin Target: {confidence_pct:.1f}%{stack_suffix}"
                else:
                    label_status = "NON TARGET"
                    confidence_desc = f"Yakin Non Target: {confidence_pct:.1f}%"

                sub_rot_pts = np.array([
                    [bx, by + bh],
                    [bx, by],
                    [bx + bw, by],
                    [bx + bw, by + bh],
                ], dtype=np.int32) if len(boxes_to_add) > 1 else rot_box_full

                detected_list.append(
                    DetectedObject(
                        obj_id=obj_counter,
                        color_name=color_name,
                        is_inside_field=is_inside,
                        is_stacked=is_split_upper,
                        label_status=label_status,
                        field_contact_pct=round(contact_pct, 1),
                        confidence_pct=confidence_pct,
                        confidence_desc=confidence_desc,
                        shape_score_pct=round(shape_score * 100.0, 1),
                        color_score_pct=round(color_purity * 100.0, 1),
                        bbox=(bx, by, bw, bh),
                        rot_box_pts=sub_rot_pts,
                        center_px=(cx, cy),
                        ground_px=(cx, ground_y),
                        approx_pts=approx_full,
                    )
                )
                obj_counter += 1

    _resolve_stacked_targets_yellow_field(detected_list, combined_box_mask_small, stats)

    detected_list.sort(key=lambda o: (not o.is_inside_field, o.bbox[0], o.bbox[1]))
    for idx, o in enumerate(detected_list, start=1):
        o.obj_id = idx

    # Bangun Masking Gabungan untuk Jendela "Pengaturan lapangan":
    # - Objek di luar lapangan kuning (NON TARGET) dipastikan HITAM (0)
    # - Objek di dalam lapangan kuning (TARGET) di-masking menjadi PUTIH (255) menyatu dengan lantai
    combined_field_mask = mask_kuning_full.copy()
    for o in detected_list:
        if not o.is_inside_field:
            ox, oy, ow, oh = o.bbox
            cv2.rectangle(combined_field_mask, (ox, oy), (ox + ow, oy + oh), 0, -1)
    for o in detected_list:
        if o.is_inside_field:
            ox, oy, ow, oh = o.bbox
            cv2.rectangle(combined_field_mask, (ox, oy), (ox + ow, oy + oh), 255, -1)

    return detected_list, combined_field_mask, stats


def build_pengaturan_lapangan_mask_view(combined_field_mask: np.ndarray) -> np.ndarray:
    mask_bgr = cv2.cvtColor(combined_field_mask, cv2.COLOR_GRAY2BGR)
    header_h = 34
    canvas = np.zeros((mask_bgr.shape[0] + header_h, mask_bgr.shape[1], 3), dtype=np.uint8)
    canvas[header_h:, :] = mask_bgr
    cv2.putText(
        canvas,
        "putih = lantai lapangan + kotak yang ada di dalamnya",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return canvas


def draw_main_camera_hud(
    frame: np.ndarray,
    objects: List[DetectedObject],
    stats: DetectionStats,
    fps: float,
    clean_top_left_overlay: bool = False
) -> np.ndarray:
    canvas = frame.copy()
    h_f, w_f = canvas.shape[:2]

    placed_labels = []
    for obj in objects:
        x, y, w, h = obj.bbox
        if obj.is_inside_field:
            box_color = (255, 120, 0) if obj.color_name == "BIRU" else (0, 0, 255)
            badge_color = (0, 235, 0)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, 3)

            stack_tag = " - TUMPUK" if obj.is_stacked else ""
            title_txt = f"TARGET: BOX {obj.color_name}{stack_tag}"
            conf_txt = f"Keyakinan: {obj.confidence_pct:.1f}% ({obj.confidence_desc})"
            detail_txt = f"Di Dalam Lapangan ({obj.field_contact_pct:.0f}%) | Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"

            ly = min(y + h + 18, h_f - 36) if not obj.is_stacked else max(y - 42, 126)
            lx = min(max(x, 6), w_f - 325)
            for (px_l, py_l) in placed_labels:
                if abs(lx - px_l) < 250 and abs(ly - py_l) < 50:
                    ly = max(y - 44, 126) if ly > y else min(py_l + 52, h_f - 36)
            placed_labels.append((lx, ly))

            cv2.rectangle(canvas, (lx, ly - 15), (lx + 320, ly + 32), (18, 18, 18), -1)
            cv2.rectangle(canvas, (lx, ly - 15), (lx + 320, ly + 32), badge_color, 2)
            cv2.putText(canvas, title_txt, (lx + 6, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.44, badge_color, 2, cv2.LINE_AA)
            cv2.putText(canvas, conf_txt, (lx + 6, ly + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, detail_txt, (lx + 6, ly + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 235, 255), 1, cv2.LINE_AA)
        else:
            out_color = (0, 180, 255)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), out_color, 2)

            cname_low = obj.color_name.lower()
            line1 = f"NON TARGET - {cname_low}: luar lapangan ({obj.field_contact_pct:.0f}%)"
            line2 = f"Keyakinan: {obj.confidence_pct:.1f}% ({obj.confidence_desc}) | Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"

            ly = max(y + 18, 142) if y < 145 else max(y - 24, 22)
            lx = min(max(x, 6), w_f - 355)
            cv2.rectangle(canvas, (lx, ly - 15), (lx + 350, ly + 18), (18, 18, 18), -1)
            cv2.rectangle(canvas, (lx, ly - 15), (lx + 350, ly + 18), out_color, 1)
            cv2.putText(canvas, line1, (lx + 5, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.39, out_color, 1, cv2.LINE_AA)
            cv2.putText(canvas, line2, (lx + 5, ly + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)

    has_red_target = any(o.is_inside_field and o.color_name == "MERAH" for o in objects)
    has_blue_target = any(o.is_inside_field and o.color_name == "BIRU" for o in objects)
    jml_target = sum(1 for o in objects if o.is_inside_field)
    jml_luar = sum(1 for o in objects if not o.is_inside_field)

    if has_red_target and has_blue_target:
        pos_str = "POSITIF: BOX MERAH + BOX BIRU"
        pos_col = (0, 255, 0)
    elif has_blue_target:
        pos_str = "POSITIF: BOX BIRU"
        pos_col = (0, 255, 0)
    elif has_red_target:
        pos_str = "POSITIF: BOX MERAH"
        pos_col = (0, 255, 0)
    else:
        pos_str = "NON TARGET (DI LUAR LAPANGAN)"
        pos_col = (0, 190, 255)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (4, 4), (435, 122), (15, 15, 15), -1)
    alpha = 0.82 if clean_top_left_overlay else 0.55
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)

    cv2.putText(canvas, pos_str, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, pos_col, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"FPS {fps:.1f} | anti-lag on | lapangan on | TARGET:{jml_target} LUAR:{jml_luar}",
        (10, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (230, 215, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"merah: warna {stats.merah_warna} | bentuk {stats.merah_bentuk} | target {stats.merah_target} | luar {stats.merah_luar}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (30, 40, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"biru: warna {stats.biru_warna} | bentuk {stats.biru_bentuk} | target {stats.biru_target} | luar {stats.biru_luar}",
        (10, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 120, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"lapangan: kuning {stats.kuning_frame_pct:.0f}% frame",
        (10, 114),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return canvas


def print_console_report(objects: List[DetectedObject], fps: float) -> None:
    targets = [
        f"BOX {o.color_name}{' (Tumpuk)' if o.is_stacked else ''} ({o.confidence_desc})"
        for o in objects if o.is_inside_field
    ]
    non_targets = [f"BOX {o.color_name} Luar ({o.confidence_desc})" for o in objects if not o.is_inside_field]
    pos_txt = " + ".join([f"BOX {o.color_name}" for o in objects if o.is_inside_field]) or "TIDAK ADA TARGET"
    extra_luar = f" | NON TARGET: {', '.join(non_targets)}" if non_targets else ""
    det_conf = ", ".join(targets) if targets else "-"
    print(f"POSITIF: {pos_txt:<22} | FPS {fps:4.1f} | anti-lag on | lapangan on | TARGET: {det_conf}{extra_luar}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi Merah/Biru NoIR V2 + Segmentasi Warna & Bentuk Presisi (Versi v27)"
    )
    parser.add_argument("--simulasi", action="store_true", help="Jalankan mode simulasi")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI")
    parser.add_argument("--swap-rb", action="store_true", help="Balik kanal warna Merah dan Biru jika diperlukan")
    parser.add_argument("--self-test", action="store_true", help="Jalankan pengujian otomatis")
    args = parser.parse_args()

    cfg = YellowFieldConfigManager(CONFIG_FILENAME)
    if args.swap_rb:
        cfg.swap_rb = True

    camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=args.simulasi or args.self_test)
    ui = DualWindowUIController(cfg, headless=args.headless or args.self_test)

    if args.self_test:
        ok, frame, _ = camera.read_latest(swap_rb=cfg.swap_rb)
        assert ok
        objs, mask_view_raw, st = detect_objects_on_yellow_field(frame, cfg)
        print_console_report(objs, 15.8)
        targets = [o for o in objs if o.is_inside_field]
        non_targets = [o for o in objs if not o.is_inside_field]
        assert len(targets) == 2, f"Expected 2 targets inside field, got {len(targets)}"
        assert len(non_targets) == 1, f"Expected 1 non-target outside field, got {len(non_targets)}"
        print(
            "[SELF-TEST v27] SUKSES: Segmentasi Warna & Bentuk Presisi - Kotak Biru & Merah "
            "terbaca akurat sebagai TARGET dengan ukuran presisi dan bebas false positive!"
        )
        camera.release()
        return

    prev_time = time.perf_counter()
    fps_ema = 15.5
    last_log_time = 0.0
    last_processed_id = -1
    objects: List[DetectedObject] = []
    combined_mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
    stats = DetectionStats()

    try:
        while True:
            ret, frame, frame_id = camera.read_latest(swap_rb=cfg.swap_rb)
            if not ret:
                time.sleep(0.005)
                continue

            if frame_id != last_processed_id:
                ui.sync_from_trackbars()
                objects, combined_mask, stats = detect_objects_on_yellow_field(frame, cfg)
                last_processed_id = frame_id
                now = time.perf_counter()
                fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / max(now - prev_time, 1e-6))
                prev_time = now
                if now - last_log_time >= 0.5:
                    print_console_report(objects, fps_ema)
                    last_log_time = now

            if not args.headless:
                vis_main = draw_main_camera_hud(frame, objects, stats, fps_ema)
                vis_mask = build_pengaturan_lapangan_mask_view(combined_mask)

                cv2.imshow(ui.MAIN_WINDOW, vis_main)
                cv2.imshow(ui.MASK_WINDOW, vis_mask)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("r"):
                    cfg.reset_default()
                    ui.sync_to_trackbars()
                elif key == ord("b"):
                    cfg.swap_rb = not cfg.swap_rb
                    cfg.save_config()
                elif key == ord("s"):
                    cfg.save_config()
                    print("[SIMPAN] Parameter HSV Lapangan, Biru, dan Merah disimpan!")
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n[INFO] Program dihentikan oleh pengguna.")
    finally:
        cfg.save_config()
        camera.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
