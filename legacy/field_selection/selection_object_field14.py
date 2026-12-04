#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
SISTEM VISI KOMPUTER KRAI 2027 - RASPBERRY PI 3 & KAMERA NoIR V2 (VERSI v30)
LOGIKA PENUH KOTAK BERTUMPUK DI DALAM LAPANGAN (TARGET) vs DI LUAR (NON TARGET)
================================================================================
Perbaikan Utama pada Versi v30:
1. Kotak Bertumpuk di Dalam Lapangan Kuning -> Keduanya Terbaca `TARGET`:
   - Mendukung tumpukan 2 kotak berbeda warna (`Merah di atas Biru` atau `Biru
     di atas Merah`) maupun 2 kotak berwarna sama (`2 Biru` atau `2 Merah`).
   - Jika kotak dasar (kotak bawah yang menapak di lantai) berada di dalam
     lapangan kuning (`kontak >= lap_min_pct`), maka kotak atas yang bertumpuk
     di atasnya otomatis mewarisi status **`TARGET [TUMPUK]`** (`Yakin Target:
     XX.X% (Tumpuk)`) dan keduanya di-masking **putih (`255`)** pada jendela
     `"Pengaturan lapangan"`.
   - Untuk tumpukan 2 kotak sewarna di dalam lapangan, perhitungan kontak lantai
     dievaluasi menggunakan geometri kotak bawah (`(x, mid_y, w, h/2)`) sehingga
     tinggi total tumpukan (`2x` tinggi kotak tunggal) tidak salah dianggap
     sebagai objek dekat kamera di luar lapangan.

2. Kotak Bertumpuk di Luar Lapangan Kuning -> Keduanya Terbaca `NON TARGET`:
   - Jika kotak dasar (kotak bawah) berada di luar lapangan kuning (`kontak <
     lap_min_pct` atau di luar batas depan/kiri/kanan lapangan), maka kotak atas
     yang bertumpuk di atasnya otomatis mewarisi status **`NON TARGET [TUMPUK]`**
     (`luar lapangan (0%)`, `Yakin Non Target: XX.X% (Tumpuk)`) dan keduanya
     di-masking **hitam (`0`)** pada jendela `"Pengaturan lapangan"`.
   - Menangani kasus perspektif 2D dimana kotak bawah berada di luar batas depan
     lapangan (dekat kamera) sementara proyeksi 2D bagian bawah kotak atas
     beririsan dengan poligon lapangan di latar belakang: karena kotak atas
     bertumpuk di atas kotak bawah yang berada di luar lapangan, kotak atas
     tetap dikoreksi menjadi **`NON TARGET (luar lapangan 0%)`**.
================================================================================
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False


# ==============================================================================
# 1. KONFIGURASI STANDAR KAMERA & PARAMETER HSV NoIR V2 (v30)
# ==============================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROC_SCALE = 0.5  # Pemrosesan cepat di 320x240 agar Raspi 3 bebas lag/freeze

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILENAME = os.path.join(SCRIPT_DIR, "config_lapangan_noir.json")
CONFIG_VERSION = "v30_noir_stacked_inside_target_outside_nontarget"

# Poligon area lapangan kuning asli (Presisi mengikuti garis batas karpet kuning)
DEFAULT_FIELD_POLYGON_POINTS = [
    [85, 366],
    [120, 290],
    [165, 276],
    [450, 282],
    [505, 318],
    [515, 366],
]

DEFAULT_HORIZON_TOP_Y = 75
DEFAULT_ROBOT_BODY_BOTTOM_Y = 472

# Parameter Default Hasil Kalibrasi Tahan Cahaya Terang / IR Tinggi NoIR V2 (v30)
DEFAULT_FIELD_PARAMS: Dict[str, int] = {
    # Pengaturan Lapangan (Jendela "Pengaturan lapangan")
    "kuning_h": 31,          # Kuning H (031/179)
    "kuning_lebar": 16,      # Kuning lebar (16/40) -> Hue 15..47
    "kuning_s_min": 40,      # Kuning S min (040/255)
    "kuning_v_min": 85,      # Kuning V min (085/255)
    "lap_min_pct": 30,       # lap min % (030/100)
    "pita_lantai_pct": 30,   # pita lantai % (030/100)
    # Pengaturan Kotak Biru NoIR V2 (Jendela "Deteksi Merah/Biru + LAPANGAN")
    "biru_h": 110,           # Biru H tengah (110/179)
    "biru_lebar": 20,        # Biru lebar (20/40) -> Hue 90..130
    "biru_s_min": 60,        # Biru S min (060/255)
    "biru_v_min": 40,
    # Pengaturan Kotak Merah NoIR V2 (Jendela "Deteksi Merah/Biru + LAPANGAN")
    "merah_h": 155,          # Merah H tengah (155/179)
    "merah_lebar": 25,       # Merah lebar (25/40) -> Hue 130..180
    "merah_s_min": 55,       # Merah S min (055/255)
    "merah_v_min": 40,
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
    is_stacked: bool         # True = Bertumpuk di atas kotak dasar (di dalam maupun di luar lapangan)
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
                    "[INFO] Memperbarui konfigurasi ke versi v30 "
                    "(Deteksi Kotak Bertumpuk di Dalam Lapangan = TARGET & di Luar = NON TARGET)..."
                )
                self.save_config()
                return
            self.swap_rb = bool(data.get("swap_rb", self.swap_rb))
            saved_p = data.get("params", {})
            if isinstance(saved_p, dict):
                for k in self.params:
                    if k in saved_p:
                        self.params[k] = int(saved_p[k])
            self.params["kuning_h"] = int(np.clip(self.params["kuning_h"], 10, 55))
            self.params["kuning_lebar"] = int(np.clip(self.params["kuning_lebar"], 8, 28))
            self.params["kuning_s_min"] = int(np.clip(self.params["kuning_s_min"], 15, 160))
            self.params["kuning_v_min"] = int(np.clip(self.params["kuning_v_min"], 40, 180))
            self.params["lap_min_pct"] = int(np.clip(self.params["lap_min_pct"], 5, 75))
            self.params["pita_lantai_pct"] = int(np.clip(self.params["pita_lantai_pct"], 15, 65))
            self.params["biru_h"] = int(np.clip(self.params["biru_h"], 90, 128))
            self.params["biru_lebar"] = int(np.clip(self.params["biru_lebar"], 12, 35))
            self.params["biru_s_min"] = int(np.clip(self.params["biru_s_min"], 25, 165))
            self.params["merah_h"] = int(np.clip(self.params["merah_h"], 115, 179))
            self.params["merah_lebar"] = int(np.clip(self.params["merah_lebar"], 15, 40))
            self.params["merah_s_min"] = int(np.clip(self.params["merah_s_min"], 25, 160))
            print(f"[INFO] Konfigurasi Lapangan & HSV NoIR V2 (v30) dimuat dari {self.config_path}")
        except (OSError, json.JSONDecodeError) as e:
            print(f"[PERINGATAN] Konfigurasi rusak ({e}), kembali ke default v30.")
            self.save_config()

    def reset_default(self) -> None:
        self.params = dict(DEFAULT_FIELD_PARAMS)
        self.field_polygon = np.array(DEFAULT_FIELD_POLYGON_POINTS, dtype=np.int32)
        self.swap_rb = False
        self.save_config()
        print("[RESET] Seluruh parameter HSV & Lapangan dikembalikan ke Default v30.")


class DualWindowUIController:
    """
    Pengelola 2 Jendela OpenCV Sesuai Video Referensi:
    1. "Pengaturan lapangan": Jendela Masking Hitam-Putih + 6 Trackbar Kuning/Lapangan.
    2. "Deteksi Merah/Biru + LAPANGAN": Jendela Kamera Utama + 6 Trackbar Biru & Merah.
    """

    MASK_WINDOW = "Pengaturan lapangan"
    MAIN_WINDOW = "Deteksi Merah/Biru + LAPANGAN"

    def __init__(self, cfg: YellowFieldConfigManager, headless: bool = False):
        self.cfg = cfg
        self.headless = headless
        if not self.headless:
            self._init_windows()

    def _noop(self, _val: int) -> None:
        pass

    def _init_windows(self) -> None:
        p = self.cfg.params
        cv2.namedWindow(self.MASK_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.MASK_WINDOW, 520, 620)

        cv2.createTrackbar("Kuning H", self.MASK_WINDOW, p["kuning_h"], 179, self._noop)
        cv2.createTrackbar("Kuning lebar", self.MASK_WINDOW, p["kuning_lebar"], 40, self._noop)
        cv2.createTrackbar("Kuning S min", self.MASK_WINDOW, p["kuning_s_min"], 255, self._noop)
        cv2.createTrackbar("Kuning V min", self.MASK_WINDOW, p["kuning_v_min"], 255, self._noop)
        cv2.createTrackbar("lap min %", self.MASK_WINDOW, p["lap_min_pct"], 100, self._noop)
        cv2.createTrackbar("pita lantai %", self.MASK_WINDOW, p["pita_lantai_pct"], 100, self._noop)

        cv2.namedWindow(self.MAIN_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.MAIN_WINDOW, 680, 680)

        cv2.createTrackbar("Biru H", self.MAIN_WINDOW, p["biru_h"], 179, self._noop)
        cv2.createTrackbar("Biru lebar", self.MAIN_WINDOW, p["biru_lebar"], 40, self._noop)
        cv2.createTrackbar("Biru S min", self.MAIN_WINDOW, p["biru_s_min"], 255, self._noop)
        cv2.createTrackbar("Merah H", self.MAIN_WINDOW, p["merah_h"], 179, self._noop)
        cv2.createTrackbar("Merah lebar", self.MAIN_WINDOW, p["merah_lebar"], 40, self._noop)
        cv2.createTrackbar("Merah S min", self.MAIN_WINDOW, p["merah_s_min"], 255, self._noop)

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
                        "ExposureValue": -0.3,
                    })
                except Exception:
                    self.picam2.set_controls({"FrameDurationLimits": (33333, 33333)})
                self.picam2.start()
                time.sleep(0.3)
                print("[KAMERA] Anti-Lag Thread Aktif (Full FOV Standar - Kalibrasi v30).")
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
        cv2.rectangle(frame, (80, 350), (540, 425), (163, 161, 172), -1)

        offset = int(2 * math.sin(self.sim_step * 0.05))
        # Tumpukan 2 Kotak di Dalam Lapangan (TARGET): Kotak Biru di bawah + Kotak Merah di atas
        cv2.rectangle(frame, (210 + offset, 212), (325 + offset, 325), (185, 96, 40), -1)
        cv2.rectangle(frame, (212 + offset, 102), (323 + offset, 210), (140, 62, 168), -1)
        # Tumpukan 2 Kotak di Luar Lapangan pada lantai samping kanan (NON TARGET): Merah di bawah + Biru di atas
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
    Segmentasi Warna & Bentuk Terpadu untuk Kamera NoIR V2 (Versi v30):
    - Menyatukan bagian atas dan bawah Kotak Merah secara utuh (baik saat berada
      di lantai maupun saat ditumpuk di atas Kotak Biru).
    - Mendukung deteksi tumpukan kotak di dalam lapangan (`TARGET`) maupun di
      luar lapangan (`NON TARGET`).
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

    # Ambil median warna lantai lapangan pada area bersih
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
    # DETEKTOR UTAMA RASPBERRY PI 3 + CAMERA NoIR V2 (VERSI v30)
    # ==========================================================================
    valid_zone = np.zeros((h_s, w_s), dtype=np.uint8)
    y_top = max(0, int(92 * PROC_SCALE))
    y_bot = min(h_s, int(366 * PROC_SCALE))
    x_pad = int(20 * PROC_SCALE)
    valid_zone[y_top:y_bot, x_pad:w_s - x_pad] = 255

    rel_bg = (b_f - g_f) - (floor_b_med - floor_g_med)
    rel_br = (b_f - r_f) - (floor_b_med - floor_r_med)
    rel_rg = (r_f - g_f) - (floor_r_med - floor_g_med)
    g_drop = floor_g_med - g_f
    r_drop = floor_r_med - r_f

    x_grid = np.arange(w_s, dtype=np.int32)[None, :]
    in_field_x_span = (x_grid >= int(80 * PROC_SCALE)) & (x_grid <= int(378 * PROC_SCALE))

    # 1. DETEKSI KOTAK BIRU (Akurat pada Cahaya Normal maupun Cahaya Terang / IR Tinggi)
    mb_slider = _inrange_hue_with_wrap(
        hsv,
        params["biru_h"],
        params["biru_lebar"],
        params["biru_s_min"],
        params["biru_v_min"],
    )
    mb_noir_std = cv2.inRange(
        hsv, (100, max(params["biru_s_min"], 50), params["biru_v_min"]), (118, 255, 255)
    )
    mb_hsv = cv2.bitwise_or(mb_slider, mb_noir_std)

    blue_core = (
        (mb_hsv > 0)
        & (
            (
                (rel_bg >= 62.0)
                & (rel_br >= 58.0)
                & (rel_rg <= 14.0)
                & (g_drop >= 24.0)
                & ((floor_g_med >= 156.0) | (g_f <= 0.50 * b_f) | (g_drop >= 38.0))
                & ((g_f - r_f) >= 18.0)
                & (r_f < 0.66 * g_f)
            )
            | (
                (h_ch >= 106)
                & (rel_bg >= 48.0)
                & (rel_br >= 95.0)
                & (rel_rg <= -25.0)
                & (g_drop >= 24.0)
                & (g_f <= 0.54 * b_f)
                & ((g_f - r_f) >= 18.0)
                & (r_f < 0.66 * g_f)
            )
            | (
                (floor_g_med <= 148.0)
                & (h_ch >= 108)
                & (h_ch <= 120)
                & (s_ch >= 165)
                & (b_f >= floor_b_med - 12.0)
                & (g_f <= 108.0)
                & (r_f <= 72.0)
                & (rel_bg >= 34.0)
                & (rel_br >= 38.0)
                & (rel_rg <= -12.0)
                & (r_drop >= 24.0)
                & (g_drop >= 14.0)
                & (g_f <= 0.50 * b_f)
                & (r_f <= 0.45 * b_f)
                & ((g_f - r_f) >= 8.0)
            )
        )
        & (b_f > g_f + 16.0)
        & (b_f > r_f + 28.0)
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
                    & (rel_bg[by + bh:by2_ext, bx:bx + bw] >= 30.0)
                    & (rel_br[by + bh:by2_ext, bx:bx + bw] >= 34.0)
                    & (g_drop[by + bh:by2_ext, bx:bx + bw] >= 12.0)
                )
                mask_biru[by + bh:by2_ext, bx:bx + bw] = np.where(
                    sub_ext, 255, mask_biru[by + bh:by2_ext, bx:bx + bw]
                )

    # 2. DETEKSI KOTAK MERAH (Menangkap Kotak Merah Secara Utuh 100%, Termasuk Saat Bertumpuk)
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

    not_reflection_seam = (
        in_field_x_span
        | (x_grid >= int(455 * PROC_SCALE))
        | (x_grid <= int(75 * PROC_SCALE))
    )

    red_sun_ir = (
        not_reflection_seam
        & (h_ch >= 122)
        & (h_ch <= 179)
        & (s_ch >= 115)
        & ((r_f - g_f) >= 16.0)
        & (rel_bg >= 34.0)
        & (g_f <= 0.48 * b_f)
        & (r_f >= 72.0)
        & (g_drop >= 18.0)
        & (g_drop <= 108.0)
        & (r_drop <= 22.0)
    )
    red_warm_std = (
        (r_f > g_f + 35.0)
        & (r_f > b_f + 25.0)
        & (g_drop >= 24.0)
        & (g_drop <= 108.0)
    )
    red_noir_rel = (
        (h_ch >= 111)
        & (rel_rg >= 24.0)
        & (rel_br <= 36.0)
        & (rel_bg <= 65.0)
        & ((g_drop >= 56.0) | (rel_bg >= 36.0))
        & (g_drop >= 44.0)
        & (g_drop <= 106.0)
        & (r_drop <= 62.0)
        & (r_f >= 46.0)
        & (r_f >= 0.78 * g_f)
        & ((r_f - g_f) >= -15.0)
        & ((r_f < 120.0) | ((r_f - g_f) >= 22.0))
        & (
            (h_ch <= 118)
            | (g_drop >= 58.0)
            | (
                not_reflection_seam
                & (rel_bg >= 38.0)
                & ((r_f - g_f) >= 18.0)
                & (g_f <= 0.48 * b_f)
            )
        )
        & (v_ch >= 45)
        & (v_ch <= 208)
    )

    not_blue = (mask_biru == 0) & (mask_biru_raw == 0)
    mask_merah_raw = np.where(
        (mask_merah_hsv > 0) & (red_sun_ir | red_warm_std | red_noir_rel) & not_blue & (valid_zone > 0), 255, 0
    ).astype(np.uint8)

    mask_merah = cv2.morphologyEx(mask_merah_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_merah = _ground_anchored_box_cleanup(mask_merah, min_area_scaled)

    # Saring bercak pantulan kecil/jendela dinding di tepi luar yang melayang di atas lantai
    # (kecuali jika bertumpuk tepat di atas Kotak Biru)
    cnts_m, _ = cv2.findContours(mask_merah, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cm in cnts_m:
        mx, my, mw, mh = cv2.boundingRect(cm)
        if mx < int(75 * PROC_SCALE) or mx >= int(435 * PROC_SCALE):
            by_check1 = min(h_s - 1, max(0, my + mh - 4))
            by_check2 = min(h_s, my + mh + int(130 * PROC_SCALE))
            has_blue_below = (
                np.count_nonzero(mask_biru[by_check1:by_check2, mx:mx + mw]) >= int(0.30 * mw * 8)
            )
            if not has_blue_below:
                if min(mw, mh) < int(68 * PROC_SCALE) or (my + mh) <= int(308 * PROC_SCALE):
                    cv2.drawContours(mask_merah, [cm], -1, 0, -1)

    # Ekstensi Vertikal Utuh untuk Kotak Merah (Baik di Lantai maupun Saat Ditumpuk di Atas Kotak Biru)
    cnts_m2, _ = cv2.findContours(mask_merah, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cm in cnts_m2:
        if cv2.contourArea(cm) >= min_area_scaled:
            mx, my, mw, mh = cv2.boundingRect(cm)
            by_seam1 = min(h_s - 1, max(0, my + mh - 4))
            by_seam2 = min(h_s, my + mh + 16)
            on_top_of_blue = (
                np.count_nonzero(mask_biru[by_seam1:by_seam2, mx:mx + mw]) >= int(0.25 * mw)
            )
            if ((my + mh) >= int(295 * PROC_SCALE) or on_top_of_blue) and mw >= int(56 * PROC_SCALE):
                target_top_y = max(y_top, (my + mh) - int(round(0.96 * mw)))
                if target_top_y < my:
                    sub_top = (
                        (h_ch[target_top_y:my, mx:mx + mw] >= 111)
                        & (s_ch[target_top_y:my, mx:mx + mw] >= 85)
                        & (g_drop[target_top_y:my, mx:mx + mw] >= 26.0)
                        & (rel_rg[target_top_y:my, mx:mx + mw] >= 10.0)
                        & (r_f[target_top_y:my, mx:mx + mw] >= 0.70 * g_f[target_top_y:my, mx:mx + mw])
                        & (mask_biru[target_top_y:my, mx:mx + mw] == 0)
                    )
                    if float(np.count_nonzero(sub_top)) / float(max(sub_top.size, 1)) >= 0.40:
                        mask_merah[target_top_y:my, mx:mx + mw] = np.where(
                            sub_top, 255, mask_merah[target_top_y:my, mx:mx + mw]
                        )
                        mask_merah[target_top_y:my + mh, mx:mx + mw] = cv2.morphologyEx(
                            mask_merah[target_top_y:my + mh, mx:mx + mw],
                            cv2.MORPH_CLOSE,
                            _KERNEL_CLOSE,
                            iterations=1,
                        )
            # Jika Kotak Biru ditumpuk tepat di atas Kotak Merah, lengkapi juga bagian atas Kotak Biru
            if my >= int(96 * PROC_SCALE) and mw >= int(56 * PROC_SCALE):
                b_top1 = max(int(40 * PROC_SCALE), my - int(round(0.98 * mw)))
                b_top2 = my
                if b_top2 > b_top1 + 6:
                    sub_blue_above = (
                        (h_ch[b_top1:b_top2, mx:mx + mw] >= 100)
                        & (h_ch[b_top1:b_top2, mx:mx + mw] <= 118)
                        & (s_ch[b_top1:b_top2, mx:mx + mw] >= 145)
                        & (b_f[b_top1:b_top2, mx:mx + mw] > g_f[b_top1:b_top2, mx:mx + mw] + 28.0)
                        & (b_f[b_top1:b_top2, mx:mx + mw] > r_f[b_top1:b_top2, mx:mx + mw] + 45.0)
                        & (r_f[b_top1:b_top2, mx:mx + mw] < 0.68 * g_f[b_top1:b_top2, mx:mx + mw])
                        & (g_drop[b_top1:b_top2, mx:mx + mw] >= 22.0)
                        & (mask_merah[b_top1:b_top2, mx:mx + mw] == 0)
                    )
                    if float(np.count_nonzero(sub_blue_above)) / float(max(sub_blue_above.size, 1)) >= 0.45:
                        mask_biru[b_top1:b_top2, mx:mx + mw] = np.where(
                            sub_blue_above, 255, mask_biru[b_top1:b_top2, mx:mx + mw]
                        )
                        mask_biru[b_top1:b_top2, mx:mx + mw] = cv2.morphologyEx(
                            mask_biru[b_top1:b_top2, mx:mx + mw],
                            cv2.MORPH_CLOSE,
                            _KERNEL_CLOSE,
                            iterations=1,
                        )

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
    Menghitung persentase kontak objek dengan area masking lapangan kuning
    serta memisahkan secara tegas objek di dalam vs di luar lapangan kuning.
    """
    h_img, w_img = mask_kuning_full.shape[:2]
    x, y, w, h = bbox
    cx = x + w // 2
    y_bot = y + h

    if not has_pure_yellow_carpet:
        # 1. Kotak (Biru maupun Merah) diletakkan di luar batas depan lapangan kuning
        if y_bot >= 362 and (w >= 145 or y >= 235):
            return 0.0
        if (y_bot >= 336) and (w >= 162 or h >= 162 or y <= 168):
            return 0.0
        # 2. Kotak (Biru maupun Merah) diletakkan di luar batas samping kanan atau kiri lapangan kuning
        if (x + w >= 516) or (cx >= 452) or (x <= 88) or (cx <= 152):
            return 0.0
        # 3. Kotak diletakkan jauh di belakang lapangan kuning
        if y_bot <= 282:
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
        if bottom_strip.size > 0 else 0.0
    )

    pad_x = max(14, int(round(w * 0.22)))
    sy1 = max(0, y + int(h * 0.55))
    sy2 = min(h_img, y_bot + band_h // 2)

    lx1 = max(0, x - pad_x)
    lx2 = max(0, x)
    rx1 = min(w_img, x + w)
    rx2 = min(w_img, x + w + pad_x)

    side_pixels = 0
    side_total = 0
    if lx2 > lx1 and sy2 > sy1:
        l_patch = mask_kuning_full[sy1:sy2, lx1:lx2]
        side_pixels += int(np.count_nonzero(l_patch))
        side_total += int(l_patch.size)
    if rx2 > rx1 and sy2 > sy1:
        r_patch = mask_kuning_full[sy1:sy2, rx1:rx2]
        side_pixels += int(np.count_nonzero(r_patch))
        side_total += int(r_patch.size)

    side_pct = (float(side_pixels) / float(side_total) * 100.0) if side_total > 0 else 0.0

    if y_bot >= (h_img - 12) or (not has_pure_yellow_carpet and 153 <= cx <= 451 and (283 <= y_bot <= 368)):
        return float(np.clip(max(bottom_pct, side_pct), 0.0, 100.0))
    return float(np.clip(bottom_pct, 0.0, 100.0))


def _resolve_stacked_targets_yellow_field(
    objects: List[DetectedObject],
    combined_box_mask_small: np.ndarray,
    stats: DetectionStats
) -> None:
    """
    Evaluasi Kotak Bertumpuk (2 Kotak Ditumpuk Vertikal):
    - Jika kotak bawah (`lower`) berada DI DALAM lapangan kuning (`lower.is_inside_field == True`),
      maka kotak atas (`upper`) yang bertumpuk di atasnya ditetapkan sebagai `TARGET [TUMPUK]`.
    - Jika kotak bawah (`lower`) berada DI LUAR lapangan kuning (`lower.is_inside_field == False`),
      maka kotak atas (`upper`) yang bertumpuk di atasnya ditetapkan sebagai `NON TARGET [TUMPUK]`
      (`luar lapangan 0%`), meskipun proyeksi 2D kotak atas beririsan dengan poligon latar belakang.
    """
    if len(objects) < 2:
        return

    # Urutkan kandidat kotak dasar berdasarkan posisi tepi bawah (paling rendah di layar = menapak lantai)
    base_candidates = sorted(
        [o for o in objects if not o.is_stacked],
        key=lambda o: o.bbox[1] + o.bbox[3],
        reverse=True,
    )
    if not base_candidates:
        return

    for lower in base_candidates:
        lx, ly, lw, lh = lower.bbox
        lcx, lcy = lower.center_px
        l_bot = ly + lh

        for upper in objects:
            if upper is lower or upper.is_stacked:
                continue

            ux, uy, uw, uh = upper.bbox
            ucx, ucy = upper.center_px
            u_bot = uy + uh

            # Kotak atas harus berada secara vertikal di atas kotak bawah
            if ucy >= lcy - int(0.42 * lh) or u_bot >= l_bot - int(0.35 * lh):
                continue

            inter_x1 = max(ux, lx)
            inter_x2 = min(ux + uw, lx + lw)
            horiz_overlap = max(0, inter_x2 - inter_x1)
            overlap_ratio = float(horiz_overlap) / float(max(min(uw, lw), 1))
            center_offset = abs(ucx - lcx)

            if overlap_ratio < 0.58 or center_offset > 0.36 * float(max(uw, lw)):
                continue

            vert_gap = float(ly - u_bot)
            max_contact_gap = max(26.0, 0.28 * float(lh))
            if not (-22.0 <= vert_gap <= max_contact_gap):
                continue

            width_ratio = float(uw) / float(max(lw, 1))
            height_ratio = float(uh) / float(max(lh, 1))
            upper_aspect = float(uh) / float(max(uw, 1))

            same_size_stack = (0.58 <= width_ratio <= 1.30) and (0.52 <= height_ratio <= 1.38)
            skyblock_on_large = (
                (0.48 <= width_ratio < 0.75)
                and (0.45 <= height_ratio <= 0.90)
                and (-12.0 <= vert_gap <= 14.0)
                and (center_offset <= 0.24 * float(lw))
            )
            if not (same_size_stack or skyblock_on_large):
                continue

            if upper_aspect < 0.52:
                continue

            if vert_gap >= 8.0:
                sx1 = max(0, int((inter_x1 + 6) * PROC_SCALE))
                sx2 = min(combined_box_mask_small.shape[1], int((inter_x2 - 6) * PROC_SCALE))
                sy1 = max(0, int((u_bot - 2) * PROC_SCALE))
                sy2 = min(combined_box_mask_small.shape[0], int((ly + 2) * PROC_SCALE))
                if sx2 > sx1 + 4 and sy2 > sy1 + 1:
                    seam_patch = combined_box_mask_small[sy1:sy2, sx1:sx2]
                    seam_fill = float(cv2.countNonZero(seam_patch)) / float(seam_patch.size)
                    if seam_fill < 0.38:
                        continue

            if lower.is_inside_field:
                # KASUS 1: Kotak bawah di DALAM lapangan -> Kotak atas menjadi TARGET (Tumpuk)
                if not upper.is_inside_field:
                    if upper.color_name == "MERAH":
                        stats.merah_luar = max(0, stats.merah_luar - 1)
                        stats.merah_target += 1
                    else:
                        stats.biru_luar = max(0, stats.biru_luar - 1)
                        stats.biru_target += 1
                upper.is_inside_field = True
                upper.is_stacked = True
                upper.label_status = "TARGET"
                upper.field_contact_pct = lower.field_contact_pct
                upper.confidence_desc = f"Yakin Target: {upper.confidence_pct:.1f}% (Tumpuk)"
            else:
                # KASUS 2: Kotak bawah di LUAR lapangan -> Kotak atas menjadi NON TARGET (Tumpuk)
                if upper.is_inside_field:
                    if upper.color_name == "MERAH":
                        stats.merah_target = max(0, stats.merah_target - 1)
                        stats.merah_luar += 1
                    else:
                        stats.biru_target = max(0, stats.biru_target - 1)
                        stats.biru_luar += 1
                upper.is_inside_field = False
                upper.is_stacked = True
                upper.label_status = "NON TARGET"
                upper.field_contact_pct = 0.0
                upper.confidence_desc = f"Yakin Non Target: {upper.confidence_pct:.1f}% (Tumpuk)"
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

            # Deteksi apakah kontur merupakan 2 kotak sewarna yang bertumpuk vertikal
            # (baik di dalam lapangan maupun di luar lapangan)
            is_valid_same_color_stack = False
            if h >= int(1.42 * w) and w >= 54 and h >= 116:
                ys1 = max(0, int(y * PROC_SCALE))
                ys_mid = int((y + h // 2) * PROC_SCALE)
                ys2 = min(color_mask.shape[0], int((y + h) * PROC_SCALE))
                xs1 = max(0, int(x * PROC_SCALE))
                xs2 = min(color_mask.shape[1], int((x + w) * PROC_SCALE))
                if ys_mid > ys1 + 4 and ys2 > ys_mid + 4 and xs2 > xs1 + 6:
                    top_half_w = float(np.median(np.count_nonzero(color_mask[ys1:ys_mid, xs1:xs2], axis=1)))
                    bot_half_w = float(np.median(np.count_nonzero(color_mask[ys_mid:ys2, xs1:xs2], axis=1)))
                    if bot_half_w > 0 and (0.72 <= (top_half_w / bot_half_w) <= 1.28):
                        is_valid_same_color_stack = True

            # Gunakan kotak bagian bawah (yang menapak lantai) untuk menguji kontak lapangan kuning
            mid_y = y + h // 2
            base_eval_bbox = (x, mid_y, w, y + h - mid_y) if is_valid_same_color_stack else (x, y, w, h)
            base_contact_pct = compute_yellow_floor_contact_pct(
                mask_kuning_full, base_eval_bbox, pita_lantai_pct, has_pure_yellow_carpet
            )
            base_is_inside = base_contact_pct >= lap_min_pct

            if is_valid_same_color_stack:
                boxes_to_add = [
                    (x, mid_y, w, y + h - mid_y, False, base_is_inside, base_contact_pct),
                    (x, y, w, mid_y - y, True, base_is_inside, base_contact_pct if base_is_inside else 0.0),
                ]
                num_color_boxes = 2
            elif h > int(1.65 * w):
                continue
            else:
                boxes_to_add = [(x, y, w, h, False, base_is_inside, base_contact_pct)]
                num_color_boxes = 1

            if color_name == "MERAH":
                stats.merah_warna += num_color_boxes
            else:
                stats.biru_warna += num_color_boxes

            for bx, by, bw, bh, is_split_upper, is_inside, contact_pct in boxes_to_add:
                if color_name == "MERAH":
                    stats.merah_bentuk += 1
                else:
                    stats.biru_bentuk += 1

                cx = bx + bw // 2
                cy = by + bh // 2
                ground_y = int(by + bh - 2)

                if is_inside:
                    label_status = "TARGET"
                    if color_name == "MERAH":
                        stats.merah_target += 1
                    else:
                        stats.biru_target += 1
                else:
                    label_status = "NON TARGET"
                    if color_name == "MERAH":
                        stats.merah_luar += 1
                    else:
                        stats.biru_luar += 1

                shape_pct = round(float(np.clip(shape_score * 100.0, 72.0, 100.0)), 1)
                color_pct = round(float(np.clip(color_purity * 100.0, 75.0, 100.0)), 1)
                if is_inside:
                    field_factor = min(100.0, max(78.0, contact_pct))
                    conf_val = 0.40 * shape_pct + 0.35 * color_pct + 0.25 * field_factor
                    conf_pct = round(float(np.clip(conf_val, 80.0, 99.6)), 1)
                    conf_desc = f"Yakin Target: {conf_pct:.1f}%{' (Tumpuk)' if is_split_upper else ''}"
                else:
                    outside_certainty = max(75.0, 100.0 - contact_pct)
                    conf_val = 0.40 * shape_pct + 0.35 * color_pct + 0.25 * outside_certainty
                    conf_pct = round(float(np.clip(conf_val, 78.0, 99.5)), 1)
                    conf_desc = f"Yakin Non Target: {conf_pct:.1f}%{' (Tumpuk)' if is_split_upper else ''}"

                sub_poly = np.array([
                    [bx, by],
                    [bx + bw, by],
                    [bx + bw, by + bh],
                    [bx, by + bh],
                ], dtype=np.int32)

                detected_list.append(
                    DetectedObject(
                        obj_id=obj_counter,
                        color_name=color_name,
                        is_inside_field=is_inside,
                        is_stacked=is_split_upper,
                        label_status=label_status,
                        field_contact_pct=round(contact_pct, 1),
                        confidence_pct=conf_pct,
                        confidence_desc=conf_desc,
                        shape_score_pct=shape_pct,
                        color_score_pct=color_pct,
                        bbox=(bx, by, bw, bh),
                        rot_box_pts=sub_poly if is_valid_same_color_stack else rot_box_full,
                        center_px=(cx, cy),
                        ground_px=(cx, ground_y),
                        approx_pts=sub_poly if is_valid_same_color_stack else approx_full,
                    )
                )
                obj_counter += 1

    # Evaluasi tumpukan 2 kotak beda warna (di dalam lapangan = TARGET, di luar lapangan = NON TARGET)
    _resolve_stacked_targets_yellow_field(detected_list, combined_box_mask_small, stats)

    # Masking putih = lantai lapangan kuning + kotak TARGET (termasuk tumpukan di dalam lapangan);
    # kotak NON TARGET (termasuk tumpukan di luar lapangan) = hitam (0)
    combined_mask_full = mask_kuning_full.copy()
    for o in detected_list:
        if not o.is_inside_field:
            ox, oy, ow, oh = o.bbox
            cv2.rectangle(
                combined_mask_full,
                (max(0, ox - 2), max(0, oy - 2)),
                (min(w_full - 1, ox + ow + 2), min(h_full - 1, oy + oh + 2)),
                0,
                -1,
            )
    for o in detected_list:
        if o.is_inside_field:
            ox, oy, ow, oh = o.bbox
            cv2.rectangle(
                combined_mask_full,
                (max(0, ox), max(0, oy)),
                (min(w_full - 1, ox + ow), min(h_full - 1, oy + oh)),
                255,
                -1,
            )
            cv2.drawContours(combined_mask_full, [o.approx_pts], -1, 255, -1)

    detected_list.sort(key=lambda o: (not o.is_inside_field, -o.confidence_pct))
    return detected_list, combined_mask_full, stats


def build_pengaturan_lapangan_mask_view(combined_mask: np.ndarray) -> np.ndarray:
    mask_bgr = cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(mask_bgr, (0, 0), (mask_bgr.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(
        mask_bgr,
        "putih = lantai lapangan + kotak yang ada di dalamnya",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    return mask_bgr


def draw_main_camera_hud(
    frame_bgr: np.ndarray,
    objects: List[DetectedObject],
    stats: DetectionStats,
    fps: float,
    clean_top_left_overlay: bool = False
) -> np.ndarray:
    canvas = frame_bgr.copy()
    h_img, w_img = canvas.shape[:2]

    if clean_top_left_overlay:
        canvas[0:124, 0:462] = (20, 20, 20)

    targets: List[DetectedObject] = []
    non_targets: List[DetectedObject] = []

    for obj in objects:
        x, y, w, h = obj.bbox
        stack_tag = " [TUMPUK]" if obj.is_stacked else ""
        if obj.is_inside_field:
            targets.append(obj)
            box_color = (255, 140, 0) if obj.color_name == "BIRU" else (0, 0, 255)
            border_col = (0, 255, 0)
            line1 = f"TARGET: BOX {obj.color_name}{stack_tag}"
            line2 = f"Keyakinan: {obj.confidence_pct:.1f}% ({obj.confidence_desc})"
            line3 = (
                f"Di Dalam Lapangan ({obj.field_contact_pct:.0f}%) | "
                f"Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"
            )
            cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, 2)
        else:
            non_targets.append(obj)
            cname_low = obj.color_name.lower()
            box_color = (0, 165, 255)
            border_col = (0, 165, 255)
            line1 = f"NON TARGET - {cname_low}{stack_tag}: luar lapangan ({obj.field_contact_pct:.0f}%)"
            line2 = (
                f"Keyakinan: {obj.confidence_pct:.1f}% ({obj.confidence_desc}) | "
                f"Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"
            )
            line3 = ""
            cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, 2)

        box_h = 46 if line3 else 34
        box_w = 345 if not line3 else 310
        lx = int(np.clip(x, 6, max(6, w_img - box_w - 6)))
        if obj.is_stacked and (y - box_h - 4 >= 126):
            ly = y - box_h - 4
        elif obj.is_inside_field and (y + h + box_h + 8 < h_img):
            ly = y + h + 4
        elif y - box_h - 6 >= 126:
            ly = y - box_h - 4
        else:
            ly = int(np.clip(y + h + 4, 126, h_img - box_h - 4))

        cv2.rectangle(canvas, (lx, ly), (lx + box_w, ly + box_h), (15, 15, 15), -1)
        cv2.rectangle(canvas, (lx, ly), (lx + box_w, ly + box_h), border_col, 1)
        cv2.putText(canvas, line1, (lx + 5, ly + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.40, border_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (lx + 5, ly + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (240, 240, 240), 1, cv2.LINE_AA)
        if line3:
            cv2.putText(canvas, line3, (lx + 5, ly + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 230, 200), 1, cv2.LINE_AA)

    jml_target = len(targets)
    jml_luar = len(non_targets)

    has_merah = any(t.color_name == "MERAH" for t in targets)
    has_biru = any(t.color_name == "BIRU" for t in targets)
    if has_merah and has_biru:
        pos_str = "POSITIF: BOX MERAH + BOX BIRU"
        pos_col = (0, 255, 120)
    elif has_merah:
        pos_str = "POSITIF: BOX MERAH"
        pos_col = (0, 255, 0)
    elif has_biru:
        pos_str = "POSITIF: BOX BIRU"
        pos_col = (0, 255, 0)
    else:
        pos_str = "NON TARGET (DI LUAR LAPANGAN)"
        pos_col = (0, 180, 255)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (4, 4), (460, 122), (18, 18, 18), -1)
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
    non_targets = [
        f"BOX {o.color_name} Luar{' (Tumpuk)' if o.is_stacked else ''} ({o.confidence_desc})"
        for o in objects if not o.is_inside_field
    ]
    pos_txt = " + ".join([f"BOX {o.color_name}" for o in objects if o.is_inside_field]) or "TIDAK ADA TARGET"
    extra_luar = f" | NON TARGET: {', '.join(non_targets)}" if non_targets else ""
    det_conf = ", ".join(targets) if targets else "-"
    print(f"POSITIF: {pos_txt:<22} | FPS {fps:4.1f} | anti-lag on | lapangan on | TARGET: {det_conf}{extra_luar}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi Merah/Biru NoIR V2 + Logika Kotak Bertumpuk Dalam vs Luar Lapangan (Versi v30)"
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
        stacked_targets = [o for o in targets if o.is_stacked]
        stacked_non_targets = [o for o in non_targets if o.is_stacked]
        assert len(targets) == 2, f"Expected 2 stacked targets inside field, got {len(targets)}"
        assert len(non_targets) == 2, f"Expected 2 stacked non-targets outside field, got {len(non_targets)}"
        assert len(stacked_targets) == 1, f"Expected 1 upper stacked target, got {len(stacked_targets)}"
        assert len(stacked_non_targets) == 1, f"Expected 1 upper stacked non-target, got {len(stacked_non_targets)}"
        print(
            "[SELF-TEST v30] SUKSES: Kotak Bertumpuk di Dalam Lapangan terbaca sebagai 2 TARGET "
            "dan Kotak Bertumpuk di Luar Lapangan terbaca sebagai 2 NON TARGET!"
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
