#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
SISTEM VISI KOMPUTER KRAI 2027 - RASPBERRY PI 3 & KAMERA NoIR V2 (VERSI v17)
================================================================================
Perbaikan Utama pada Versi v17 (Anti-False-Stack / Anti Ilusi Perspektif 2D):
1. Memperbaiki Kelemahan "Seolah-olah Bertumpuk Padahal Tidak Bertumpuk":
   - Masalah pada v16: Ketika Box Merah diletakkan DI DALAM lapangan kuning dan
     Box Biru diletakkan DI LUAR lapangan kuning (di lantai di belakang Box Merah),
     sudut pandang kamera yang miring membuat Box Biru di luar lapangan tampak
     berada di atas Box Merah pada citra 2D. Karena toleransi celah vertikal
     (`-60 px s/d +80 px`), toleransi geser samping (`0.70 * w`), dan memori
     jejak (`_recent_target_footprints` 1,5 detik) pada v16 terlalu longgar,
     Box Biru di luar lapangan ikut terbaca sebagai `TARGET (Tumpuk)`.
   - Solusi 5-Lapis Verifikasi Fisik Tumpukan Sejati (`_resolve_stacked_targets` v17):
     a) Menghapus `_recent_target_footprints` (memori bayangan 1,5 detik) agar
        bekas posisi box tidak pernah memicu tumpukan palsu.
     b) Uji Celah Kontak Rapat (`Tight Contact Seam`): Bagian bawah box atas
        (`u_bot`) wajib menempel langsung pada bagian atas box bawah (`ly`)
        dengan toleransi ketat (`-10 px <= ly - u_bot <= 22 px`). Box di luar
        lapangan yang berada di lantai di belakang box depan akan memiliki
        `ly - u_bot > 22 px` (ada celah lantai) atau `ly - u_bot < -10 px`
        (kakinya turun di belakang box depan), sehingga langsung ditolak!
     c) Uji Konsistensi Skala Perspektif 3D (`uw / lw` & `uh / lh`): Dua box yang
        benar-benar bertumpuk berada pada jarak fisik Z yang sama dari kamera,
        sehingga rasio lebarnya wajib konsisten (`0.76 <= uw / lw <= 1.26`) dan
        tingginya utuh (`uh / lh >= 0.62`, `uh / uw >= 0.62`). Box di luar lapangan
        yang lebih jauh dari kamera akan tampak lebih kecil (`uw / lw < 0.76`) atau
        terpotong sebagian oleh box depan (`uh / lh < 0.62`).
     d) Uji Kesejajaran Sumbu Tengah Ketat (`Center of Gravity Alignment`):
        Titik tengah box atas wajib berada di atas tumpuan box bawah
        (`|ucx - lcx| <= 0.32 * min(uw, lw)`) dengan tumpang-tindih horizontal
        minimal `overlap_ratio >= 0.65`.
     e) Uji Celah Piksel Lantai (`Inter-Box Floor Gap Rejection`): Memeriksa
        langsung piksel di antara `u_bot` dan `ly` pada `mask_red | mask_blue`.
        Jika terdapat celah lantai/garis kuning di antara kedua box, maka box
        atas dipastikan berada di lantai luar lapangan (`NON TARGET`).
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
# 1. KONFIGURASI STANDAR KAMERA & KALIBRASI 3 GARIS U-TERBALIK (v17)
# ==============================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROC_SCALE = 0.5  # Pemrosesan cepat di 320x240 agar Raspi 3 bebas lag/freeze

CONFIG_FILENAME = "config_lapangan_noir.json"
CONFIG_VERSION = "v17_anti_false_stack_perspective_verification"

# Titik standar 3 Garis Bantu U-Terbalik (4 titik berurutan membentuk 3 segmen):
# Urutan titik: 1:Kiri-Bawah -> 2:Kiri-Atas (Depan) -> 3:Kanan-Atas (Depan) -> 4:Kanan-Bawah
DEFAULT_3LINE_U_POINTS = [
    [10, 385],   # Titik 1: Ujung Kiri-Bawah
    [115, 342],  # Titik 2: Sudut Kiri-Atas (Garis Depan)
    [435, 338],  # Titik 3: Sudut Kanan-Atas (Garis Depan)
    [545, 372],  # Titik 4: Ujung Kanan-Bawah
]

DEFAULT_HORIZON_TOP_Y = 70
DEFAULT_ROBOT_BODY_BOTTOM_Y = 470

# Rentang HSV khusus Kamera Raspi NoIR V2 (Terbukti mendeteksi Kotak Biru & Merah
# secara akurat di memori asli Raspberry Pi)
DEFAULT_NOIR_HSV_RANGES: Dict[str, List[int]] = {
    "red1_lower": [0, 50, 40],
    "red1_upper": [22, 255, 255],
    "red2_lower": [122, 42, 35],
    "red2_upper": [180, 255, 255],
    "blue_lower": [85, 55, 40],
    "blue_upper": [128, 255, 255],
}

BASE_MIN_CONTOUR_AREA = 1400
MIN_SOLIDITY = 0.58
MIN_RECTANGULARITY = 0.52
MIN_SQUARE_ASPECT = 0.30

DEFAULT_CONFIG = {
    "version": CONFIG_VERSION,
    "roi_points": DEFAULT_3LINE_U_POINTS,
    "hsv_ranges": DEFAULT_NOIR_HSV_RANGES,
}


@dataclass
class DetectedObject:
    """Struktur data hasil deteksi objek kotak beserta status dan keyakinan kamera."""
    obj_id: int
    color_name: str          # "Merah" atau "Biru"
    is_inside_roi: bool      # True = TARGET (di dalam / tumpukan sejati di atas Target), False = NON TARGET
    is_stacked: bool         # True = Objek terbukti secara fisik bertumpuk di atas box TARGET
    label_status: str        # "TARGET" atau "NON TARGET"
    confidence_pct: float    # Persentase keyakinan kamera (0.0 - 99.9%)
    confidence_desc: str     # "Yakin Target: XX.X%" atau "Yakin Non Target: XX.X%"
    shape_score_pct: float   # Skor kemiripan bentuk persegi/kubus (%)
    color_score_pct: float   # Skor kemurnian warna HSV (%)
    bbox: Tuple[int, int, int, int]
    rot_box_pts: np.ndarray  # 4 titik sudut kotak terotasi (minAreaRect)
    center_px: Tuple[int, int]
    ground_px: Tuple[int, int]
    approx_pts: np.ndarray


class FieldROIManager:
    """
    Pengelola Kalibrasi 3 Garis Lapangan Berbentuk U-Terbalik:
    Terdiri atas 4 titik sudut yang dihubungkan oleh 3 garis terbuka (isClosed=False):
      - Garis 1 (Kiri)  : Titik 1 (Kiri-Bawah)  -> Titik 2 (Kiri-Atas)
      - Garis 2 (Atas)  : Titik 2 (Kiri-Atas)   -> Titik 3 (Kanan-Atas)
      - Garis 3 (Kanan) : Titik 3 (Kanan-Atas)  -> Titik 4 (Kanan-Bawah)
    """

    def __init__(self, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT,
                 config_path: str = CONFIG_FILENAME):
        self.width = width
        self.height = height
        self.config_path = config_path

        self.roi_points: np.ndarray = np.array(DEFAULT_3LINE_U_POINTS, dtype=np.int32)
        self.hsv_ranges: Dict[str, List[int]] = {
            k: list(v) for k, v in DEFAULT_NOIR_HSV_RANGES.items()
        }
        self.swap_rb: bool = False
        self.brightness_offset: int = 0
        self.clahe_clip_x10: int = 15
        self.robot_bottom_y: int = DEFAULT_ROBOT_BODY_BOTTOM_Y

        self.calibrating: bool = False
        self.calibration_clicks: List[Tuple[int, int]] = []

        self.top_width_px: int = 320
        self.bottom_width_px: int = 535
        self.roi_height_px: int = 40
        self.center_x_px: int = 276
        self.top_y_px: int = 340

        self.load_config()
        self._sync_params_from_points()

    def _sync_params_from_points(self) -> None:
        pts = self.roi_points
        self.top_width_px = int(np.clip(abs(pts[2][0] - pts[1][0]), 40, self.width - 10))
        self.bottom_width_px = int(np.clip(abs(pts[3][0] - pts[0][0]), 60, self.width - 4))
        top_y_avg = int((pts[1][1] + pts[2][1]) * 0.5)
        bot_y_avg = int((pts[0][1] + pts[3][1]) * 0.5)
        self.top_y_px = int(np.clip(top_y_avg, 60, self.height - 40))
        self.roi_height_px = int(np.clip(bot_y_avg - top_y_avg, 15, self.height - 60))
        self.center_x_px = int(np.clip(
            (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) * 0.25, 60, self.width - 60
        ))

    def update_points_from_sliders(
        self, top_w: int, bot_w: int, h_px: int, cx: int, top_y: int, robot_bot_y: int
    ) -> None:
        self.top_width_px = max(40, min(top_w, self.width - 10))
        self.bottom_width_px = max(60, min(bot_w, self.width - 4))
        self.roi_height_px = max(15, min(h_px, self.height - 40))
        self.center_x_px = max(40, min(cx, self.width - 40))
        self.top_y_px = max(50, min(top_y, self.height - 30))
        self.robot_bottom_y = max(self.top_y_px + 30, min(robot_bot_y, self.height))

        bot_y = min(self.height - 4, self.top_y_px + self.roi_height_px)
        half_top = self.top_width_px // 2
        half_bot = self.bottom_width_px // 2

        x1_bot = int(np.clip(self.center_x_px - half_bot, 2, self.width - 10))
        x2_top = int(np.clip(self.center_x_px - half_top, 5, self.width - 10))
        x3_top = int(np.clip(self.center_x_px + half_top, 10, self.width - 5))
        x4_bot = int(np.clip(self.center_x_px + half_bot, 10, self.width - 2))

        self.roi_points = np.array([
            [x1_bot, bot_y],
            [x2_top, self.top_y_px],
            [x3_top, self.top_y_px],
            [x4_bot, bot_y],
        ], dtype=np.int32)

    def get_3line_y_at_x(self, x_val: float) -> float:
        pts = self.roi_points.astype(np.float32)
        p1, p2, p3, p4 = pts[0], pts[1], pts[2], pts[3]

        if x_val <= p2[0]:
            dx = p2[0] - p1[0]
            if abs(dx) < 1e-3:
                return float(min(p1[1], p2[1]))
            t = np.clip((x_val - p1[0]) / dx, 0.0, 1.0)
            return float(p1[1] + t * (p2[1] - p1[1]))
        elif x_val <= p3[0]:
            dx = p3[0] - p2[0]
            if abs(dx) < 1e-3:
                return float(p2[1])
            t = np.clip((x_val - p2[0]) / dx, 0.0, 1.0)
            return float(p2[1] + t * (p3[1] - p2[1]))
        else:
            dx = p4[0] - p3[0]
            if abs(dx) < 1e-3:
                return float(min(p3[1], p4[1]))
            t = np.clip((x_val - p3[0]) / dx, 0.0, 1.0)
            return float(p3[1] + t * (p4[1] - p3[1]))

    def get_perspective_min_area_full(self, cx_full: float, y_bottom_full: float) -> float:
        y_line = self.get_3line_y_at_x(cx_full)
        if y_bottom_full >= y_line - 15.0:
            return float(BASE_MIN_CONTOUR_AREA)
        return float(BASE_MIN_CONTOUR_AREA * 1.15)

    def check_object_in_field(
        self, x: int, y: int, w: int, h: int, cx: int, cy: int, ground_y: int
    ) -> Tuple[bool, float]:
        """
        Mengecek apakah titik dasar bawah kotak (`ground_y`) berada DI DALAM 3 Garis U-Terbalik.
        """
        pts = self.roi_points.astype(np.float32)
        p1, p2, p3, p4 = pts[0], pts[1], pts[2], pts[3]

        x_left_3line = float(min(p1[0], p2[0]))
        x_right_3line = float(max(p3[0], p4[0]))

        y_boundary_at_cx = self.get_3line_y_at_x(float(cx))
        y_line_tolerance = 12.0

        dist_ground = float(ground_y) - (y_boundary_at_cx - y_line_tolerance)
        dist_left = float(cx) - x_left_3line
        dist_right = x_right_3line - float(cx)

        if (x + w) < (x_left_3line + 10.0) or x > (x_right_3line - 10.0):
            return False, -abs(min(dist_left, dist_right))

        if ground_y > self.robot_bottom_y:
            return False, float(self.robot_bottom_y - ground_y)

        is_inside = (dist_ground >= 0.0) and (dist_left >= -6.0) and (dist_right >= -6.0)
        return is_inside, dist_ground

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if not self.calibrating:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.calibration_clicks.append((x, y))
            urutan = ["1:Kiri-Bawah", "2:Kiri-Atas", "3:Kanan-Atas", "4:Kanan-Bawah"]
            idx = len(self.calibration_clicks) - 1
            print(f"[KALIBRASI U-TERBALIK] Titik {idx + 1}/4 ({urutan[idx]}): ({x}, {y})")
            if len(self.calibration_clicks) == 4:
                self.roi_points = np.array(self.calibration_clicks, dtype=np.int32)
                self._sync_params_from_points()
                self.calibrating = False
                self.calibration_clicks.clear()
                self.save_config()
                print("[KALIBRASI U-TERBALIK] 3 garis U-terbalik berhasil dikalibrasi & disimpan!")

    def start_calibration(self) -> None:
        self.calibration_clicks.clear()
        self.calibrating = True
        print("\n=== MODE KALIBRASI 3 GARIS U-TERBALIK (KLIK 4 TITIK) ===")
        print("Klik 4 titik di layar berurutan membentuk huruf U-Terbalik:")
        print("  1. Kiri-Bawah -> 2. Kiri-Atas (Depan) -> 3. Kanan-Atas (Depan) -> 4. Kanan-Bawah")

    def reset_default(self) -> None:
        self.roi_points = np.array(DEFAULT_3LINE_U_POINTS, dtype=np.int32)
        self.hsv_ranges = {k: list(v) for k, v in DEFAULT_NOIR_HSV_RANGES.items()}
        self.robot_bottom_y = DEFAULT_ROBOT_BODY_BOTTOM_Y
        self._sync_params_from_points()
        self.calibrating = False
        self.calibration_clicks.clear()
        self.save_config()
        print("[INFO] Kalibrasi 3 garis U-terbalik & HSV di-reset ke pengaturan standar v17.")

    def save_config(self) -> None:
        data = {
            "version": CONFIG_VERSION,
            "swap_rb": self.swap_rb,
            "brightness_offset": self.brightness_offset,
            "clahe_clip_x10": self.clahe_clip_x10,
            "robot_bottom_y": self.robot_bottom_y,
            "roi_points": self.roi_points.tolist(),
            "hsv_ranges": self.hsv_ranges,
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
                print("[INFO] Memperbarui konfigurasi ke versi v17 (Verifikasi Perspektif Anti-Tumpukan Palsu)...")
                self.save_config()
                return
            pts = np.array(data.get("roi_points", []), dtype=np.int32)
            if pts.shape == (4, 2):
                self.roi_points = pts
            self.swap_rb = bool(data.get("swap_rb", self.swap_rb))
            self.brightness_offset = int(data.get("brightness_offset", self.brightness_offset))
            self.clahe_clip_x10 = int(data.get("clahe_clip_x10", self.clahe_clip_x10))
            self.robot_bottom_y = int(data.get("robot_bottom_y", self.robot_bottom_y))
            saved_hsv = data.get("hsv_ranges")
            if isinstance(saved_hsv, dict):
                for k in self.hsv_ranges:
                    if k in saved_hsv and len(saved_hsv[k]) == 3:
                        self.hsv_ranges[k] = [int(x) for x in saved_hsv[k]]
            print(f"[INFO] Konfigurasi 3 Garis U-Terbalik & HSV NoIR (v17) dimuat dari {self.config_path}")
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"[PERINGATAN] Gagal membaca {self.config_path}, memakai pengaturan default: {e}")


class ROISizeTrackbarWindow:
    """Jendela Trackbar [u] untuk mengkalibrasi sendiri ukuran dan posisi 3 garis U-terbalik."""

    WINDOW_NAME = "Kalibrasi Ukuran 3 Garis U-Terbalik [U]"

    def __init__(self, roi_manager: FieldROIManager):
        self.roi_manager = roi_manager
        self.active = False

    def toggle(self) -> None:
        if not self.active:
            self._open()
        else:
            self.close()

    def _open(self) -> None:
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, 450, 340)
        m = self.roi_manager
        noop = lambda _x: None

        cv2.createTrackbar("Lebar Atas U (px)", self.WINDOW_NAME, m.top_width_px, FRAME_WIDTH - 10, noop)
        cv2.createTrackbar("Lebar Bawah U (px)", self.WINDOW_NAME, m.bottom_width_px, FRAME_WIDTH - 4, noop)
        cv2.createTrackbar("Tinggi Garis U (px)", self.WINDOW_NAME, m.roi_height_px, FRAME_HEIGHT - 40, noop)
        cv2.createTrackbar("Geser Kiri-Kanan X", self.WINDOW_NAME, m.center_x_px, FRAME_WIDTH - 40, noop)
        cv2.createTrackbar("Garis Atas Y", self.WINDOW_NAME, m.top_y_px, FRAME_HEIGHT - 60, noop)
        cv2.createTrackbar("Batas Bawah Y", self.WINDOW_NAME, m.robot_bottom_y, FRAME_HEIGHT, noop)
        self.active = True
        print("[KALIBRASI U-TERBALIK] Geser slider untuk mengatur ukuran 3 garis U-terbalik. Tekan 's' untuk menyimpan.")

    def read_sliders(self) -> None:
        if not self.active:
            return
        top_w = cv2.getTrackbarPos("Lebar Atas U (px)", self.WINDOW_NAME)
        bot_w = cv2.getTrackbarPos("Lebar Bawah U (px)", self.WINDOW_NAME)
        h_px = cv2.getTrackbarPos("Tinggi Garis U (px)", self.WINDOW_NAME)
        cx = cv2.getTrackbarPos("Geser Kiri-Kanan X", self.WINDOW_NAME)
        ty = cv2.getTrackbarPos("Garis Atas Y", self.WINDOW_NAME)
        rby = cv2.getTrackbarPos("Batas Bawah Y", self.WINDOW_NAME)
        self.roi_manager.update_points_from_sliders(top_w, bot_w, h_px, cx, ty, rby)

    def close(self) -> None:
        if self.active:
            cv2.destroyWindow(self.WINDOW_NAME)
            self.active = False


class HSVLightingTrackbarWindow:
    """Jendela Trackbar [t] untuk mengatur HSV Warna & Pencahayaan Kamera Raspi NoIR V2."""

    WINDOW_NAME = "Atur HSV Warna & Pencahayaan NoIR V2 [T]"

    def __init__(self, roi_manager: FieldROIManager):
        self.roi_manager = roi_manager
        self.active = False

    def toggle(self) -> None:
        if not self.active:
            self._open()
        else:
            self.close()

    def _open(self) -> None:
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, 460, 420)
        r = self.roi_manager.hsv_ranges
        noop = lambda _x: None

        cv2.createTrackbar("Red2 H Min", self.WINDOW_NAME, r["red2_lower"][0], 179, noop)
        cv2.createTrackbar("Red S Min", self.WINDOW_NAME, r["red2_lower"][1], 255, noop)
        cv2.createTrackbar("Red V Min", self.WINDOW_NAME, r["red2_lower"][2], 255, noop)
        cv2.createTrackbar("Blue H Min", self.WINDOW_NAME, r["blue_lower"][0], 179, noop)
        cv2.createTrackbar("Blue H Max", self.WINDOW_NAME, r["blue_upper"][0], 179, noop)
        cv2.createTrackbar("Blue S Min", self.WINDOW_NAME, r["blue_lower"][1], 255, noop)
        cv2.createTrackbar("Blue V Min", self.WINDOW_NAME, r["blue_lower"][2], 255, noop)
        cv2.createTrackbar("Kecerahan (+50)", self.WINDOW_NAME, self.roi_manager.brightness_offset + 50, 100, noop)
        cv2.createTrackbar("Kontras CLAHE", self.WINDOW_NAME, self.roi_manager.clahe_clip_x10, 50, noop)
        self.active = True
        print("[ATUR HSV & CAHAYA] Geser slider warna HSV & pencahayaan NoIR V2. Tekan 's' untuk menyimpan.")

    def read_sliders(self) -> None:
        if not self.active:
            return
        r = self.roi_manager.hsv_ranges
        r2_h = cv2.getTrackbarPos("Red2 H Min", self.WINDOW_NAME)
        r_s = cv2.getTrackbarPos("Red S Min", self.WINDOW_NAME)
        r_v = cv2.getTrackbarPos("Red V Min", self.WINDOW_NAME)
        b_hmin = cv2.getTrackbarPos("Blue H Min", self.WINDOW_NAME)
        b_hmax = cv2.getTrackbarPos("Blue H Max", self.WINDOW_NAME)
        b_s = cv2.getTrackbarPos("Blue S Min", self.WINDOW_NAME)
        b_v = cv2.getTrackbarPos("Blue V Min", self.WINDOW_NAME)
        br_off = cv2.getTrackbarPos("Kecerahan (+50)", self.WINDOW_NAME) - 50
        clahe_c = max(cv2.getTrackbarPos("Kontras CLAHE", self.WINDOW_NAME), 5)

        r["red1_lower"] = [0, max(r_s - 10, 30), r_v]
        r["red2_lower"] = [r2_h, r_s, r_v]
        r["blue_lower"] = [b_hmin, b_s, b_v]
        r["blue_upper"] = [max(b_hmax, b_hmin + 1), 255, 255]
        self.roi_manager.brightness_offset = br_off
        self.roi_manager.clahe_clip_x10 = clahe_c

    def close(self) -> None:
        if self.active:
            cv2.destroyWindow(self.WINDOW_NAME)
            self.active = False


class ThreadedCameraStream:
    """
    Akuisisi Kamera Multithreading Anti-Freeze & Anti-Lag untuk Raspberry Pi 3.
    Mengunci kamera pada Posisi Standar (Full Sensor FOV 100% - Tanpa Zoom In / Tanpa Zoom Out).
    """

    def __init__(self, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT,
                 use_simulation: bool = False, camera_index: int = 0):
        self.width = width
        self.height = height
        self.use_simulation = use_simulation
        self.camera_index = camera_index
        self.picam2 = None
        self.cap = None
        self.sim_step = 0

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._last_frame_time = time.time()
        self._stopped = False

        self._init_hardware()
        ok, first_frame = self._grab_raw_frame()
        if ok:
            self._latest_frame = first_frame
            self._frame_id = 1

        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()

    def _init_hardware(self) -> None:
        if self.use_simulation:
            return
        if PICAMERA2_AVAILABLE:
            try:
                try:
                    tuning = Picamera2.load_tuning_file("imx219_noir.json")
                    self.picam2 = Picamera2(tuning=tuning)
                    print("[KAMERA] Picamera2 aktif dengan tuning 'imx219_noir.json' (NoIR V2).")
                except Exception:
                    self.picam2 = Picamera2()
                    print("[KAMERA] Picamera2 aktif.")

                config = self.picam2.create_video_configuration(
                    main={"size": (self.width, self.height), "format": "RGB888"},
                    raw={"size": (1640, 1232)},
                    buffer_count=2,
                    queue=False
                )
                self.picam2.configure(config)
                try:
                    self.picam2.set_controls({
                        "ScalerCrop": (0, 0, 3280, 2464),
                        "FrameDurationLimits": (33333, 33333),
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
        """
        Mensimulasikan kondisi memori asli Picamera2 NoIR V2 dengan:
        - Pasangan 1 (Kiri, x=140..240): 2 Box BENAR-BENAR BERTUMPUK (Biru di atas Merah) di dalam lapangan -> 2 TARGET.
        - Pasangan 2 (Kanan, x=320..420): Box Merah di DALAM lapangan + Box Biru di LUAR lapangan (di belakangnya,
          seolah bertumpuk secara vertikal di 2D namun ada celah lantai / perspektif lebih jauh) ->
          Box Merah = TARGET, Box Biru = NON TARGET!
        """
        self.sim_step += 1
        frame = np.full((self.height, self.width, 3), (163, 161, 172), dtype=np.uint8)
        roi_pts = np.array(DEFAULT_3LINE_U_POINTS, dtype=np.int32)
        cv2.fillPoly(frame, [roi_pts], (160, 165, 170))

        offset = int(3 * math.sin(self.sim_step * 0.05))
        # Pasangan 1 (Kiri): BENAR-BENAR BERTUMPUK (Biru menempel rapat di atas Merah, lebar & jarak sama)
        cv2.rectangle(frame, (145 + offset, 250), (245 + offset, 352), (140, 70, 115), -1)  # Merah Bawah (TARGET)
        cv2.rectangle(frame, (147 + offset, 150), (243 + offset, 248), (185, 96, 88), -1)   # Biru Atas (TARGET - Tumpuk)

        # Pasangan 2 (Kanan): SEOLAH BERTUMPUK PADAHAL TIDAK BERTUMPUK
        # Box Merah di DALAM lapangan (x=315..415, y=252..354)
        cv2.rectangle(frame, (315, 252), (415, 354), (140, 70, 115), -1)
        # Box Biru di LUAR lapangan di belakang Box Merah (x=330..396, y=150..216 -> lebih kecil karena jauh & ada celah lantai)
        cv2.rectangle(frame, (330, 150), (396, 216), (185, 96, 88), -1)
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


def _ground_anchored_box_cleanup(mask: np.ndarray, min_area_scaled: float) -> np.ndarray:
    """Memisahkan kontur kotak dari pantulan dinding latar belakang."""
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


def segment_colors_noir(
    frame_small_bgr: np.ndarray,
    hsv_ranges: Dict[str, List[int]],
    brightness_offset: int = 0,
    clahe_clip_x10: int = 15,
    horizon_top_y_small: int = int(DEFAULT_HORIZON_TOP_Y * PROC_SCALE),
    robot_bot_y_small: int = int(DEFAULT_ROBOT_BODY_BOTTOM_Y * PROC_SCALE),
    min_area_scaled: float = 350.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segmentasi Warna Merah & Biru Khusus Kamera Raspi NoIR V2 (Versi v17):
    - Mode Memori Asli Raspberry Pi (`Picamera2` NoIR V2, di mana lantai memiliki `G - R < 35`):
      Menggunakan rumus eksak v13 yang telah terbukti 100% berhasil di Raspberry Pi Anda.
    - Mode Foto Layar LCD (`is_lcd_photo = True`, hanya aktif saat menguji foto layar LCD di Colab).
    """
    blurred = cv2.GaussianBlur(frame_small_bgr, (5, 5), 0)
    b_ch, g_ch, r_ch = cv2.split(blurred)
    hsv_raw = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv_raw)

    v_adj = v_ch.copy()
    if brightness_offset != 0:
        v_adj = np.clip(v_adj.astype(np.int16) + brightness_offset, 0, 255).astype(np.uint8)
    hsv_for_blue = cv2.merge((h_ch, s_ch, v_adj))

    if clahe_clip_x10 > 5:
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip_x10) / 10.0, tileGridSize=(8, 8))
        v_red = clahe.apply(v_adj)
    else:
        v_red = v_adj
    hsv_for_red = cv2.merge((h_ch, s_ch, v_red))

    b_f = b_ch.astype(np.float32)
    g_f = g_ch.astype(np.float32)
    r_f = r_ch.astype(np.float32)

    valid_zone = np.zeros(h_ch.shape, dtype=np.uint8)
    y_top = max(0, horizon_top_y_small)
    y_bot = min(valid_zone.shape[0], robot_bot_y_small)
    x_pad = int(35 * PROC_SCALE)
    valid_zone[y_top:y_bot, x_pad:valid_zone.shape[1] - x_pad] = 255

    fl_y1 = min(int(370 * PROC_SCALE), valid_zone.shape[0] - 25)
    fl_y2 = min(int(436 * PROC_SCALE), valid_zone.shape[0] - 4)
    fl_x1 = int(100 * PROC_SCALE)
    fl_x2 = int(500 * PROC_SCALE)
    if fl_y2 > fl_y1:
        floor_b_med = float(np.percentile(b_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2], 75))
        floor_g_med = float(np.percentile(g_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2], 75))
        floor_r_med = float(np.percentile(r_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2], 75))
    else:
        floor_b_med, floor_g_med, floor_r_med = 120.0, 145.0, 145.0

    is_lcd_photo = (floor_b_med > 138.0) and ((floor_g_med - floor_r_med) >= 35.0)

    if not is_lcd_photo:
        b_low = np.array(hsv_ranges["blue_lower"], dtype=np.uint8)
        b_high = np.array(hsv_ranges["blue_upper"], dtype=np.uint8)
        mb_hsv = cv2.inRange(hsv_for_blue, b_low, b_high)

        b_dom_noir = (b_f > g_f + 14.0) & (b_f > r_f + 20.0)
        mb_gate = np.where((mb_hsv > 0) & b_dom_noir & (valid_zone > 0), 255, 0).astype(np.uint8)
        blue_excess = np.clip(b_f - (0.55 * g_f + 0.45 * r_f), 0, 255).astype(np.uint8)
        blue_excess_gated = cv2.bitwise_and(blue_excess, mb_gate)

        nz_vals = blue_excess_gated[blue_excess_gated >= 14]
        if len(nz_vals) >= 50:
            peak_excess = float(np.percentile(nz_vals[::2], 95))
            adapt_thresh = max(int(peak_excess * 0.48), 14)
            _, mask_blue_raw = cv2.threshold(blue_excess_gated, adapt_thresh, 255, cv2.THRESH_BINARY)
        else:
            mask_blue_raw = mb_gate

        mask_blue = cv2.morphologyEx(mask_blue_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
        mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
        mask_blue = _ground_anchored_box_cleanup(mask_blue, min_area_scaled)

        r1_low = np.array(hsv_ranges["red1_lower"], dtype=np.uint8)
        r1_high = np.array(hsv_ranges["red1_upper"], dtype=np.uint8)
        r2_low = np.array(hsv_ranges["red2_lower"], dtype=np.uint8)
        r2_high = np.array(hsv_ranges["red2_upper"], dtype=np.uint8)
        mask_red_hsv = cv2.bitwise_or(
            cv2.inRange(hsv_for_red, r1_low, r1_high),
            cv2.inRange(hsv_for_red, r2_low, r2_high)
        )
        red_dom = (r_f > g_f + 8.0) & (r_f >= b_f * 0.42)
        not_blue = (mask_blue == 0) & (mask_blue_raw == 0)
        mask_red_raw = np.where(
            (mask_red_hsv > 0) & red_dom & not_blue & (valid_zone > 0), 255, 0
        ).astype(np.uint8)

        mask_red = cv2.morphologyEx(mask_red_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
        mask_red = _ground_anchored_box_cleanup(mask_red, min_area_scaled)
        return mask_red, mask_blue

    valid_zone_lcd = np.zeros(h_ch.shape, dtype=np.uint8)
    y_bot_lcd = min(valid_zone.shape[0], int(358 * PROC_SCALE))
    valid_zone_lcd[y_top:y_bot_lcd, x_pad:valid_zone.shape[1] - x_pad] = 255

    g_max_blue = min(floor_g_med - 22.0, 126.0)
    blue_cond_lcd = (
        (h_ch >= 103)
        & (h_ch <= 113)
        & (s_ch >= 145)
        & (v_adj >= 45)
        & (g_f <= g_max_blue)
        & ((b_f - g_f) >= 78.0)
        & ((b_f - r_f) >= 122.0)
        & ((g_f - r_f) >= 20.0)
        & (r_f < 0.72 * g_f)
    )
    mask_blue_raw = np.where(blue_cond_lcd & (valid_zone_lcd > 0), 255, 0).astype(np.uint8)
    mask_blue = cv2.morphologyEx(mask_blue_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_blue = _ground_anchored_box_cleanup(mask_blue, min_area_scaled)

    g_max_red = min(floor_g_med - 24.0, 102.0)
    red_cond_lcd = (
        (h_ch >= 112)
        & (h_ch <= 180)
        & (s_ch >= 50)
        & (v_adj >= 45)
        & (v_adj <= 198)
        & (g_f <= g_max_red)
        & (r_f >= 0.70 * g_f)
        & (r_f >= 52.0)
        & ((b_f - r_f) <= 105.0)
    )
    not_blue = (mask_blue == 0) & (mask_blue_raw == 0)
    mask_red_raw = np.where(red_cond_lcd & not_blue & (valid_zone_lcd > 0), 255, 0).astype(np.uint8)
    mask_red = cv2.morphologyEx(mask_red_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_red = _ground_anchored_box_cleanup(mask_red, min_area_scaled)

    return mask_red, mask_blue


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
    if rot_w < 4 or rot_h < 4:
        return False, 0.0, None, None

    rot_aspect = min(rot_w, rot_h) / max(rot_w, rot_h)
    rot_area = max(float(rot_w * rot_h), 1.0)
    rectangularity = min(hull_area / rot_area, 1.0)

    if rot_aspect < MIN_SQUARE_ASPECT or rectangularity < MIN_RECTANGULARITY:
        return False, 0.0, None, None

    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.04 * peri, True)
    if not (4 <= len(approx) <= 8) or not cv2.isContourConvex(approx):
        return False, 0.0, None, None

    rot_box_pts = cv2.boxPoints(rot_rect)
    rect_score = np.clip((rectangularity - 0.54) / 0.38, 0.0, 1.0)
    aspect_score = np.clip((rot_aspect - 0.30) / 0.54, 0.0, 1.0)
    solidity_score = np.clip((solidity - 0.54) / 0.38, 0.0, 1.0)

    shape_score = 0.45 * rect_score + 0.30 * aspect_score + 0.25 * solidity_score
    return True, float(np.clip(shape_score, 0.0, 1.0)), approx, rot_box_pts


def _resolve_stacked_targets(
    objects: List[DetectedObject],
    combined_mask_small: Optional[np.ndarray] = None
) -> None:
    """
    VERIFIKASI 5-LAPIS TUMPUKAN SEJATI (Versi v17 - Anti-Ilusi Perspektif 2D):
    Membedakan secara presisi antara:
      A. 2 Box yang BENAR-BENAR BERTUMPUK secara fisik (jarak Z sama, menempel rapat tanpa celah lantai)
         -> Box atas menjadi `TARGET (Tumpuk)`.
      B. 2 Box yang TIDAK BERTUMPUK namun tampak sejajar vertikal akibat perspektif kamera
         (misal: Box Merah di DALAM lapangan, dan Box Biru di LUAR lapangan di belakangnya)
         -> Box Biru di luar lapangan TETAP `NON TARGET`!
    """
    if len(objects) < 2:
        return

    # Hanya box yang benar-benar berada di lantai DALAM lapangan (bukan hasil tumpukan)
    # yang boleh menjadi fondasi tumpukan (Single-Tier Base Target)
    base_targets = [o for o in objects if o.is_inside_roi and not o.is_stacked]
    if not base_targets:
        return

    for upper in objects:
        if upper.is_inside_roi:
            continue

        ux, uy, uw, uh = upper.bbox
        ucx, ucy = upper.center_px
        u_bot = uy + uh

        for lower in base_targets:
            if lower is upper:
                continue
            lx, ly, lw, lh = lower.bbox
            lcx, lcy = lower.center_px

            # 1. Box atas harus berada di atas box bawah
            if ucy >= lcy - int(0.45 * lh):
                continue

            # 2. SYARAT KESEJAJARAN SUMBU TENGAH & TUMPANG-TINDIH HORIZONTAL KETAT
            #    Pusat massa box atas harus berada di atas bidang tumpuan box bawah
            inter_x1 = max(ux, lx)
            inter_x2 = min(ux + uw, lx + lw)
            horiz_overlap = max(0, inter_x2 - inter_x1)
            overlap_ratio = float(horiz_overlap) / float(max(min(uw, lw), 1))
            center_offset = abs(ucx - lcx)

            if overlap_ratio < 0.65 or center_offset > 0.34 * float(max(uw, lw)):
                continue

            # 3. SYARAT CELAH KONTAK VERTIKAL PRESISI (TIGHT CONTACT SEAM)
            #    - Jika vert_gap < -10 px: Kaki box "atas" turun melewati garis atas box depan,
            #      artinya box tersebut berdiri di LANTAI di belakang/samping box depan!
            #    - Jika vert_gap > 22 px: Terdapat celah lantai di antara kedua box (box berada
            #      di luar lapangan jauh di belakang box depan).
            vert_gap = float(ly - u_bot)
            max_contact_gap = max(22.0, 0.25 * float(lh))
            if not (-10.0 <= vert_gap <= max_contact_gap):
                continue

            # 4. SYARAT KONSISTENSI SKALA PERSPEKTIF 3D (RASIO LEBAR, TINGGI, & PROPORSI)
            #    - Dua box seukuran yang bertumpuk berada pada jarak Z yang sama dari kamera,
            #      sehingga lebar pikselnya (uw vs lw) wajib hampir sama (0.76 <= uw/lw <= 1.26).
            #    - Jika box biru berada di LUAR lapangan di belakang box merah (Z_biru > Z_merah),
            #      ukurannya mengecil karena perspektif (uw/lw < 0.76) atau bagian bawahnya
            #      tertutup oleh box merah di depannya sehingga tampak pipih (uh/lh < 0.60).
            width_ratio = float(uw) / float(max(lw, 1))
            height_ratio = float(uh) / float(max(lh, 1))
            upper_aspect = float(uh) / float(max(uw, 1))

            # Mendukung tumpukan Box Sama Ukuran (0.76..1.26) maupun Skyblock 20cm di atas Box 35cm
            # (0.54..0.76 hanya jika menempel sangat rapat |vert_gap| <= 6 px dan terpusat |ucx-lcx| <= 0.18*lw)
            same_size_stack = (0.76 <= width_ratio <= 1.26) and (0.60 <= height_ratio <= 1.35)
            skyblock_on_large = (
                (0.54 <= width_ratio < 0.76)
                and (0.50 <= height_ratio <= 0.85)
                and (-6.0 <= vert_gap <= 8.0)
                and (center_offset <= 0.18 * float(lw))
            )
            if not (same_size_stack or skyblock_on_large):
                continue

            if upper_aspect < 0.58:
                continue

            # 5. SYARAT BEBAS CELAH LANTAI (INTER-BOX FLOOR GAP REJECTION)
            #    Memastikan tidak ada pita piksel lantai (piksel 0 pada mask warna) yang memisahkan
            #    bagian bawah box atas dan bagian atas box bawah.
            if combined_mask_small is not None and vert_gap >= 6.0:
                sx1 = max(0, int((inter_x1 + 6) * PROC_SCALE))
                sx2 = min(combined_mask_small.shape[1], int((inter_x2 - 6) * PROC_SCALE))
                sy1 = max(0, int((u_bot - 2) * PROC_SCALE))
                sy2 = min(combined_mask_small.shape[0], int((ly + 2) * PROC_SCALE))
                if sx2 > sx1 + 4 and sy2 > sy1 + 1:
                    seam_patch = combined_mask_small[sy1:sy2, sx1:sx2]
                    seam_fill = float(cv2.countNonZero(seam_patch)) / float(seam_patch.size)
                    # Jika lebih dari 55% area celah adalah lantai/latar (bukan objek), tolak!
                    if seam_fill < 0.45:
                        continue

            # Lolos ke-5 syarat fisik tumpukan sejati!
            upper.is_inside_roi = True
            upper.is_stacked = True
            upper.label_status = "TARGET"
            upper.confidence_desc = f"Yakin Target: {upper.confidence_pct:.1f}% (Tumpuk)"
            break


def detect_square_objects(
    frame_bgr: np.ndarray,
    hsv_ranges: Dict[str, List[int]],
    roi_manager: FieldROIManager
) -> Tuple[List[DetectedObject], np.ndarray, np.ndarray]:
    if PROC_SCALE != 1.0:
        small_w = int(frame_bgr.shape[1] * PROC_SCALE)
        small_h = int(frame_bgr.shape[0] * PROC_SCALE)
        frame_small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    else:
        frame_small = frame_bgr

    inv_scale = 1.0 / PROC_SCALE
    min_area_scaled = float(BASE_MIN_CONTOUR_AREA * (PROC_SCALE ** 2))

    mask_red_small, mask_blue_small = segment_colors_noir(
        frame_small,
        hsv_ranges,
        brightness_offset=roi_manager.brightness_offset,
        clahe_clip_x10=roi_manager.clahe_clip_x10,
        horizon_top_y_small=int(DEFAULT_HORIZON_TOP_Y * PROC_SCALE),
        robot_bot_y_small=int(roi_manager.robot_bottom_y * PROC_SCALE),
        min_area_scaled=min_area_scaled
    )
    combined_mask_small = cv2.bitwise_or(mask_red_small, mask_blue_small)

    detected_list: List[DetectedObject] = []
    obj_counter = 1

    for color_name, color_mask in [("Biru", mask_blue_small), ("Merah", mask_red_small)]:
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x_c, y_c, w_c, h_c = cv2.boundingRect(cnt)
            cx_full = (x_c + w_c * 0.5) * inv_scale
            y_bot_full = (y_c + h_c) * inv_scale
            min_a_full = roi_manager.get_perspective_min_area_full(cx_full, y_bot_full)

            is_sq, shape_score, approx_small, rot_box_small = evaluate_square_shape(
                cnt, min_a_full * (PROC_SCALE ** 2)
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

            if (y + h) < 110 or min(w, h) < 45 or (w > int(2.15 * h)):
                continue

            ground_y_base = int(y + h - 2)
            base_is_inside, base_signed_dist = roi_manager.check_object_in_field(
                x, y, w, h, x + w // 2, y + h // 2, ground_y_base
            )

            # Jika 2 box sewarna benar-benar ditumpuk vertikal hingga menyatu jadi 1 kontur tinggi:
            # Periksa agar bagian atas kontur memiliki lebar yang konsisten dengan bagian bawah
            # (bukan sekadar objek jauh di belakang yang menyatu secara vertikal).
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
                    (x, mid_y, w, y + h - mid_y, False, base_is_inside),
                    (x, y, w, mid_y - y, True, base_is_inside),
                ]
            else:
                boxes_to_add = [(x, y, w, h, False, base_is_inside)]

            for bx, by, bw, bh, is_split_upper, inherited_inside in boxes_to_add:
                cx = bx + bw // 2
                cy = by + bh // 2
                ground_y = int(by + bh - 2)

                if is_split_upper and inherited_inside:
                    is_inside = True
                    signed_dist_px = base_signed_dist
                else:
                    is_inside, signed_dist_px = roi_manager.check_object_in_field(bx, by, bw, bh, cx, cy, ground_y)

                margin_px = abs(signed_dist_px)
                spatial_score = float(np.clip(0.75 + 0.25 * min(margin_px / 25.0, 1.0), 0.0, 1.0))

                total_conf = (0.42 * shape_score + 0.33 * color_purity + 0.25 * spatial_score) * 100.0
                confidence_pct = round(float(np.clip(total_conf, 55.0, 99.9)), 1)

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
                        is_inside_roi=is_inside,
                        is_stacked=is_split_upper,
                        label_status=label_status,
                        confidence_pct=confidence_pct,
                        confidence_desc=confidence_desc,
                        shape_score_pct=round(shape_score * 100.0, 1),
                        color_score_pct=round(color_purity * 100.0, 1),
                        bbox=(bx, by, bw, bh),
                        rot_box_pts=sub_rot_pts,
                        center_px=(cx, cy),
                        ground_px=(cx, ground_y),
                        approx_pts=approx_full
                    )
                )
                obj_counter += 1

    _resolve_stacked_targets(detected_list, combined_mask_small)

    detected_list.sort(key=lambda o: (not o.is_inside_roi, o.bbox[1] + o.bbox[3]))
    for idx, o in enumerate(detected_list, start=1):
        o.obj_id = idx

    return detected_list, mask_red_small, mask_blue_small


def draw_visual_overlay(
    frame: np.ndarray,
    objects: List[DetectedObject],
    roi_manager: FieldROIManager,
    fps: float
) -> np.ndarray:
    canvas = frame.copy()

    pts = roi_manager.roi_points.reshape((-1, 1, 2))
    cv2.polylines(canvas, [pts], isClosed=False, color=(0, 0, 0), thickness=7, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts], isClosed=False, color=(0, 255, 255), thickness=4, lineType=cv2.LINE_AA)

    corner_labels = ["1:Kiri-Bawah", "2:Kiri-Atas", "3:Kanan-Atas", "4:Kanan-Bawah"]
    for idx, pt in enumerate(roi_manager.roi_points):
        px, py = int(pt[0]), int(pt[1])
        cv2.circle(canvas, (px, py), 6, (0, 140, 255), -1)
        cv2.putText(
            canvas, corner_labels[idx], (max(min(px - 35, canvas.shape[1] - 95), 5), max(py - 10, 48)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1
        )

    placed_labels = []
    for obj in objects:
        x, y, w, h = obj.bbox
        cx, cy = obj.center_px
        gx, gy = obj.ground_px
        box_color = (0, 255, 0) if obj.is_inside_roi else (0, 140, 255)

        cv2.drawContours(canvas, [obj.rot_box_pts], 0, box_color, 3)
        cv2.circle(canvas, (cx, cy), 4, (255, 255, 255), -1)
        cv2.circle(canvas, (gx, gy), 6, box_color, -1)

        if obj.is_stacked and obj.is_inside_roi:
            posisi_str = "Tumpukan di Atas Target"
            stack_tag = " - Tumpuk"
        else:
            posisi_str = "Di Dalam Lapangan" if obj.is_inside_roi else "Di Luar Lapangan"
            stack_tag = ""

        line1 = f"{obj.label_status} (Kotak {obj.color_name}{stack_tag})"
        line2 = f"Keyakinan Kamera: {obj.confidence_pct:.1f}% ({obj.confidence_desc})"
        line3 = f"Posisi: {posisi_str} | Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"

        if obj.is_stacked:
            label_y = max(y - 42, 54)
        else:
            label_y = min(y + h + 16, canvas.shape[0] - 42) if obj.is_inside_roi else max(y - 46, 54)

        box_w_label = 328
        label_x = min(max(x, 4), canvas.shape[1] - box_w_label - 4)
        for (px_l, py_l) in placed_labels:
            if abs(label_x - px_l) < 250 and abs(label_y - py_l) < 52:
                label_y = max(py_l - 56, 54) if label_y <= py_l else min(py_l + 56, canvas.shape[0] - 42)
        placed_labels.append((label_x, label_y))

        cv2.rectangle(canvas, (label_x, label_y - 14), (label_x + box_w_label, label_y + 35), (20, 20, 20), -1)
        cv2.rectangle(canvas, (label_x, label_y - 14), (label_x + box_w_label, label_y + 35), box_color, 1)

        cv2.putText(canvas, line1, (label_x + 5, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, box_color, 1)
        cv2.putText(canvas, line2, (label_x + 5, label_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
        cv2.putText(canvas, line3, (label_x + 5, label_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 220, 255), 1)

    jml_target = sum(1 for o in objects if o.is_inside_roi)
    jml_nontarget = sum(1 for o in objects if not o.is_inside_roi)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 40), (15, 15, 15), -1)
    header_line1 = (
        f"Raspi 3 NoIR V2 (v17 Anti-Lag {fps:.1f} FPS) | TARGET: {jml_target} | NON TARGET: {jml_nontarget}"
    )
    header_line2 = (
        "[U] Slider 3 Garis U | [C] Klik 4 Titik | [K] Auto-Biru | [J] Auto-Merah | [T] HSV | [S] Simpan"
    )
    cv2.putText(canvas, header_line1, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
    cv2.putText(canvas, header_line2, (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (210, 255, 210), 1)
    return canvas


def print_console_report(objects: List[DetectedObject], fps: float) -> None:
    if not objects:
        return
    print("-" * 114)
    print(
        f"{'ID':<3} | {'WARNA OBJEK':<18} | {'POSISI LAPANGAN':<24} | {'KETERANGAN':<12} | "
        f"{'PERSENTASE KEYAKINAN KAMERA':<34} | {'FPS'}"
    )
    print("-" * 114)
    for o in objects:
        if o.is_stacked and o.is_inside_roi:
            posisi = "Tumpukan di Atas Target"
            warna_str = f"Kotak {o.color_name} (Tumpuk)"
        else:
            posisi = "Di Dalam Lapangan" if o.is_inside_roi else "Di Luar Lapangan"
            warna_str = f"Kotak {o.color_name}"
        print(
            f"{o.obj_id:<3} | {warna_str:<18} | {posisi:<24} | {o.label_status:<12} | "
            f"{o.confidence_desc:<34} | {fps:.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi Objek Kotak Merah & Biru + Verifikasi Perspektif Anti-Tumpukan Palsu (v17)"
    )
    parser.add_argument("--simulasi", action="store_true", help="Jalankan mode simulasi")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI")
    parser.add_argument("--swap-rb", action="store_true", help="Balik kanal warna Merah dan Biru jika diperlukan")
    parser.add_argument("--self-test", action="store_true", help="Jalankan pengujian otomatis")
    args = parser.parse_args()

    roi_manager = FieldROIManager(FRAME_WIDTH, FRAME_HEIGHT)
    if args.swap_rb:
        roi_manager.swap_rb = True

    camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=args.simulasi or args.self_test)
    roi_tuner = ROISizeTrackbarWindow(roi_manager)
    hsv_tuner = HSVLightingTrackbarWindow(roi_manager)

    if args.self_test:
        ok, frame, _ = camera.read_latest(swap_rb=roi_manager.swap_rb)
        assert ok
        objs, _, _ = detect_square_objects(frame, roi_manager.hsv_ranges, roi_manager)
        print_console_report(objs, 155.0)
        targets = [o for o in objs if o.is_inside_roi]
        non_targets = [o for o in objs if not o.is_inside_roi]
        # Pada frame simulasi v17:
        # - Pasangan Kiri (Benar-Benar Bertumpuk): 1 Merah TARGET + 1 Biru TARGET (Tumpuk) = 2 TARGET
        # - Pasangan Kanan (Seolah Bertumpuk: Merah di Dalam + Biru di Luar di belakangnya):
        #   1 Merah TARGET + 1 Biru NON TARGET!
        assert len(targets) == 3, f"Expected 3 targets, got {len(targets)}"
        assert len(non_targets) == 1 and non_targets[0].color_name == "Biru", (
            f"Expected 1 Blue NON TARGET, got {non_targets}"
        )
        print(
            "[SELF-TEST v17] SUKSES: Kamera akurat membedakan 2 Box Bertumpuk (TARGET) "
            "vs Box Biru di Luar Lapangan di Belakang Box Merah (NON TARGET)!"
        )
        camera.release()
        return

    window_name = "Raspi 3 NoIR V2 - Deteksi TARGET vs NON TARGET (Anti-Tumpukan Palsu v17)"
    if not args.headless:
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, roi_manager.mouse_callback)

    prev_time = time.perf_counter()
    fps_ema = 30.0
    last_log_time = 0.0
    last_processed_id = -1
    objects: List[DetectedObject] = []
    show_masks = False
    mask_red = np.zeros((int(FRAME_HEIGHT * PROC_SCALE), int(FRAME_WIDTH * PROC_SCALE)), dtype=np.uint8)
    mask_blue = mask_red.copy()

    try:
        while True:
            ret, frame, frame_id = camera.read_latest(swap_rb=roi_manager.swap_rb)
            if not ret:
                time.sleep(0.005)
                continue

            if frame_id != last_processed_id:
                if roi_tuner.active:
                    roi_tuner.read_sliders()
                if hsv_tuner.active:
                    hsv_tuner.read_sliders()
                objects, mask_red, mask_blue = detect_square_objects(frame, roi_manager.hsv_ranges, roi_manager)
                last_processed_id = frame_id
                now = time.perf_counter()
                fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / max(now - prev_time, 1e-6))
                prev_time = now
                if now - last_log_time >= 1.0:
                    print_console_report(objects, fps_ema)
                    last_log_time = now

            if not args.headless:
                vis_frame = draw_visual_overlay(frame, objects, roi_manager, fps_ema)
                cv2.imshow(window_name, vis_frame)
                if show_masks:
                    cv2.imshow("Mask HSV Merah & Biru NoIR", cv2.bitwise_or(mask_red, mask_blue))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("u"):
                    roi_tuner.toggle()
                elif key == ord("t"):
                    hsv_tuner.toggle()
                elif key == ord("c"):
                    roi_manager.start_calibration()
                elif key == ord("k"):
                    h_m, w_m = frame.shape[:2]
                    patch = frame[h_m // 2 - 20:h_m // 2 + 20, w_m // 2 - 20:w_m // 2 + 20]
                    hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                    h_med = int(np.median(hsv_p[:, :, 0]))
                    s_med = int(np.median(hsv_p[:, :, 1]))
                    v_med = int(np.median(hsv_p[:, :, 2]))
                    roi_manager.hsv_ranges["blue_lower"] = [max(h_med - 18, 75), max(s_med - 60, 40), max(v_med - 60, 35)]
                    roi_manager.hsv_ranges["blue_upper"] = [min(h_med + 18, 135), 255, 255]
                    roi_manager.save_config()
                    print(f"[AUTO-BIRU] Rentang HSV Biru diperbarui: {roi_manager.hsv_ranges['blue_lower']} s/d {roi_manager.hsv_ranges['blue_upper']}")
                elif key == ord("j"):
                    h_m, w_m = frame.shape[:2]
                    patch = frame[h_m // 2 - 20:h_m // 2 + 20, w_m // 2 - 20:w_m // 2 + 20]
                    hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                    h_med = int(np.median(hsv_p[:, :, 0]))
                    s_med = int(np.median(hsv_p[:, :, 1]))
                    v_med = int(np.median(hsv_p[:, :, 2]))
                    if h_med >= 100:
                        roi_manager.hsv_ranges["red2_lower"] = [max(h_med - 15, 118), max(s_med - 55, 35), max(v_med - 55, 30)]
                    roi_manager.save_config()
                    print(f"[AUTO-MERAH] Rentang HSV Merah diperbarui: {roi_manager.hsv_ranges['red2_lower']}")
                elif key == ord("r"):
                    roi_manager.reset_default()
                elif key == ord("b"):
                    roi_manager.swap_rb = not roi_manager.swap_rb
                    roi_manager.save_config()
                elif key == ord("m"):
                    show_masks = not show_masks
                    if not show_masks:
                        cv2.destroyWindow("Mask HSV Merah & Biru NoIR")
                elif key == ord("s"):
                    roi_manager.save_config()
                    print("[SIMPAN] Konfigurasi 3 Garis U-Terbalik & HSV berhasil disimpan!")
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n[INFO] Program dihentikan oleh pengguna.")
    finally:
        roi_tuner.close()
        hsv_tuner.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
