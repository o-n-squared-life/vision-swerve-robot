#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROGRAM REAL-TIME DETEKSI OBJEK KOTAK MERAH & BIRU PADA LAPANGAN WARNA KUNING
Perangkat : Raspberry Pi 3 Model B/B+ & Kamera Raspi NoIR V2 (IMX219 Tanpa Filter IR)
Nama File : deteksi_objek_lapangan_new.py

Perbaikan Utama (Versi v5):
1. Perbaikan Deteksi Kotak Biru di Dalam Lapangan Kuning:
   - Memperbaiki rentang Hue Biru dari [112-126] menjadi [96-128] dengan Saturasi >= 145,
     serta menyesuaikan syarat dominasi kanal Biru (B > G + 45 dan B > R + 70) sesuai
     warna asli kotak biru pada kamera Raspi NoIR V2 Anda.
   - Menghapus pemotongan batas bawah layar (y=408 -> y=476) yang sebelumnya memotong
     bagian bawah kotak biru di tengah lapangan kuning.
   - Menambahkan pemisah otomatis untuk kotak yang bertumpuk vertikal/horizontal.
2. Perbaikan Klasifikasi Agar Kotak Merah di Luar Lapangan TIDAK Terbaca Sebagai Target:
   - Memperketat fungsi `check_object_in_field`: sebuah kotak hanya dinyatakan TARGET (Di Dalam)
     apabila titik tumpu tengah, titik tumpu kiri-dalam (30% lebar), dan kanan-dalam (70% lebar)
     semuanya benar-benar berada di dalam 3 garis lapangan kuning (bukan sekadar menyentuh garis).
3. Garis 3 Sisi Lapangan Kuning Diperlebar Sesuai Ukuran Lapangan Asli Saat Kamera Menyala:
   - Diperlebar ke: 1:Kiri-Bawah [8, 468] -> 2:Kiri-Depan [148, 318] -> 3:Kanan-Depan [488, 318] -> 4:Kanan-Bawah [628, 468].
   - Dilengkapi Auto-Reset Config (`CONFIG_VERSION = "v5"`) agar file konfigurasi lama di Raspi
     otomatis diperbarui ke garis yang sudah diperlebar ini.
"""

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

# Batasi thread internal OpenCV agar tidak berebut core CPU dengan thread kamera di Raspi 3
cv2.setNumThreads(2)
cv2.ocl.setUseOpenCL(False)

try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False


# ==============================================================================
# KONFIGURASI DEFAULT (DIPERLEBAR SESUAI LAPANGAN KUNING ASLI SAAT KAMERA MENYALA)
# ==============================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROC_SCALE = 0.5              # Pemrosesan segmentasi 0.5x (320x240) agar bebas lag/freeze
CONFIG_FILE = "config_lapangan_noir.json"
CONFIG_VERSION = "v5_wide_3lines_blue_target_fix"

# Koordinat 4 titik ujung pembentuk 3 GARIS LAPANGAN WARNA KUNING (Diperlebar sesuai lapangan asli):
# Urutan: [0: Kiri-Bawah -> 1: Kiri-Depan -> 2: Kanan-Depan -> 3: Kanan-Bawah]
DEFAULT_3LINE_ROI_POINTS = [
    [8,   468],  # Titik 1: Ujung Kiri-Bawah (diperlebar ke kiri-bawah layar)
    [148, 318],  # Titik 2: Sudut Kiri-Depan (di bawah kotak merah luar kiri)
    [488, 318],  # Titik 3: Sudut Kanan-Depan (diperlebar ke kanan-depan lapangan kuning)
    [628, 468],  # Titik 4: Ujung Kanan-Bawah (diperlebar ke kanan-bawah lapangan kuning)
]

DEFAULT_HORIZON_TOP_Y = 95
DEFAULT_ROBOT_BODY_BOTTOM_Y = 476

# Rentang HSV Khusus Kamera Raspi NoIR V2 (Diperbaiki agar Kotak Biru & Merah Terbaca Akurat)
DEFAULT_NOIR_HSV_RANGES: Dict[str, List[int]] = {
    "red1_lower": [0, 70, 50],
    "red1_upper": [12, 255, 255],
    "red2_lower": [124, 80, 50],
    "red2_upper": [180, 255, 255],
    "blue_lower": [96, 145, 70],   # Diperbaiki: Hue mulai dari 96 agar kotak biru (Hue ~102-110) terbaca penuh
    "blue_upper": [128, 255, 255],
}

BASE_MIN_CONTOUR_AREA = 900
MIN_SQUARE_ASPECT = 0.42
MIN_RECTANGULARITY = 0.66
MIN_SOLIDITY = 0.65


@dataclass
class DetectedObject:
    obj_id: int
    color_name: str                  # "Merah" atau "Biru"
    is_inside_roi: bool              # True = Di Dalam Lapangan Kuning, False = Di Luar
    label_status: str                # "TARGET" atau "BUKAN TARGET"
    target_ket: str                  # "Iya" atau "Tidak"
    confidence_pct: float            # Persentase keyakinan kamera (0.0 - 100.0)
    confidence_desc: str             # "Yakin Target: XX.X%" atau "Yakin Bukan Target: XX.X%"
    shape_score_pct: float
    color_score_pct: float
    bbox: Tuple[int, int, int, int]
    rot_box_pts: np.ndarray
    center_px: Tuple[int, int]
    ground_px: Tuple[int, int]       # Titik tumpu bawah kotak pada permukaan lapangan
    pos_meter: Tuple[float, float]
    size_meter: Tuple[float, float]
    approx_pts: np.ndarray


class FieldROIManager:
    """
    Mengelola 3 Garis Lapangan Warna Kuning (Samping Kiri, Depan, Samping Kanan),
    Pengaturan Ukuran & Posisi Garis, serta Pengaturan HSV & Pencahayaan NoIR V2.
    """

    def __init__(self, frame_w: int, frame_h: int, config_path: str = CONFIG_FILE):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.config_path = config_path
        self.calibration_clicks: List[Tuple[int, int]] = []
        self.calibrating = False

        self.field_length_m = 1.0     # Panjang lapangan kuning (meter)
        self.field_width_m = 1.0      # Lebar lapangan kuning (meter)
        self.camera_distance_m = 1.2  # Jarak kamera ke lapangan (meter)
        self.swap_rb = False

        self.brightness_offset = 0
        self.clahe_clip_x10 = 20
        self.robot_bottom_y = DEFAULT_ROBOT_BODY_BOTTOM_Y

        self.roi_points = np.array(DEFAULT_3LINE_ROI_POINTS, dtype=np.int32)
        self.hsv_ranges: Dict[str, List[int]] = {
            k: list(v) for k, v in DEFAULT_NOIR_HSV_RANGES.items()
        }

        self.load_config()
        self._sync_params_from_points()
        self._update_perspective_matrix()

    def _sync_params_from_points(self) -> None:
        kb, kd, knd, knb = self.roi_points
        self.top_y_px = int((kd[1] + knd[1]) // 2)
        bot_y = int((kb[1] + knb[1]) // 2)
        self.roi_height_px = max(bot_y - self.top_y_px, 40)
        self.top_width_px = max(int(knd[0] - kd[0]), 40)
        self.bottom_width_px = max(int(knb[0] - kb[0]), 40)
        self.center_x_px = int((kd[0] + knd[0] + kb[0] + knb[0]) // 4)

    def update_points_from_sliders(
        self,
        top_w: int,
        bot_w: int,
        height_px: int,
        center_x: int,
        top_y: int,
        robot_bot_y: int,
        field_len_cm: int,
        field_wid_cm: int,
        cam_dist_cm: int
    ) -> None:
        self.top_width_px = max(top_w, 40)
        self.bottom_width_px = max(bot_w, 40)
        self.roi_height_px = max(height_px, 40)
        self.center_x_px = int(np.clip(center_x, 40, self.frame_w - 40))
        self.top_y_px = int(np.clip(top_y, 20, self.frame_h - 60))
        self.robot_bottom_y = int(np.clip(robot_bot_y, 250, self.frame_h))

        self.field_length_m = max(field_len_cm / 100.0, 0.20)
        self.field_width_m = max(field_wid_cm / 100.0, 0.20)
        self.camera_distance_m = max(cam_dist_cm / 100.0, 0.30)

        bot_y = min(self.top_y_px + self.roi_height_px, self.frame_h - 4)
        kd_x = int(np.clip(self.center_x_px - self.top_width_px // 2, 4, self.frame_w - 10))
        knd_x = int(np.clip(self.center_x_px + self.top_width_px // 2, kd_x + 20, self.frame_w - 4))
        kb_x = int(np.clip(self.center_x_px - self.bottom_width_px // 2, 4, self.frame_w - 10))
        knb_x = int(np.clip(self.center_x_px + self.bottom_width_px // 2, kb_x + 20, self.frame_w - 4))

        self.roi_points = np.array([
            [kb_x,  bot_y],
            [kd_x,  self.top_y_px],
            [knd_x, self.top_y_px],
            [knb_x, bot_y],
        ], dtype=np.int32)
        self._update_perspective_matrix()

    def _update_perspective_matrix(self) -> None:
        src = self.roi_points.astype(np.float32)
        dst = np.array([
            [0.0,                self.field_length_m],  # 1: Kiri-Bawah
            [0.0,                0.0],                  # 2: Kiri-Depan
            [self.field_width_m, 0.0],                  # 3: Kanan-Depan
            [self.field_width_m, self.field_length_m],  # 4: Kanan-Bawah
        ], dtype=np.float32)
        self.perspective_matrix = cv2.getPerspectiveTransform(src, dst)

        width_px_top = np.linalg.norm(src[2] - src[1])
        width_px_bot = np.linalg.norm(src[3] - src[0])
        height_px_left = np.linalg.norm(src[0] - src[1])
        height_px_right = np.linalg.norm(src[3] - src[2])
        self.px_per_meter_x = max(((width_px_top + width_px_bot) / 2.0) / max(self.field_width_m, 0.1), 1.0)
        self.px_per_meter_y = max(((height_px_left + height_px_right) / 2.0) / max(self.field_length_m, 0.1), 1.0)

    def get_dynamic_min_area(self) -> float:
        dist_ratio = 1.2 / max(self.camera_distance_m, 0.3)
        scaled_area = BASE_MIN_CONTOUR_AREA * (dist_ratio ** 2)
        return float(np.clip(scaled_area, 250.0, 5000.0))

    def pixel_to_meter(self, px: int, py: int) -> Tuple[float, float]:
        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.perspective_matrix)
        return round(float(transformed[0][0][0]), 2), round(float(transformed[0][0][1]), 2)

    def check_object_in_field(
        self, x: int, y: int, w: int, h: int, cx: int, cy: int, ground_y: int
    ) -> Tuple[bool, float]:
        """
        Memverifikasi secara ketat apakah objek kotak benar-benar berada di DALAM lapangan kuning:
        1. Titik tumpu bawah tengah (cx, ground_y) harus berada di dalam poligon 3 garis (dist >= 8 px).
        2. Titik tumpu bawah kiri-dalam (x + 0.30*w, ground_y) DAN kanan-dalam (x + 0.70*w, ground_y)
           juga harus berada di dalam poligon 3 garis (mencegah kotak di luar kiri/kanan yang hanya
           menyentuh garis miring terbaca sebagai TARGET).
        3. Titik tengah vertikal (cy) tidak boleh berada jauh di atas garis depan lapangan.
        """
        dist_ground = float(cv2.pointPolygonTest(self.roi_points, (float(cx), float(ground_y)), measureDist=True))
        left_base_x = float(x + 0.30 * w)
        right_base_x = float(x + 0.70 * w)
        dist_left = float(cv2.pointPolygonTest(self.roi_points, (left_base_x, float(ground_y)), measureDist=True))
        dist_right = float(cv2.pointPolygonTest(self.roi_points, (right_base_x, float(ground_y)), measureDist=True))

        # Pastikan bagian dasar kotak secara utuh bertumpu di dalam lapangan kuning
        is_inside = (
            (dist_ground >= 8.0) and
            (dist_left >= -2.0) and
            (dist_right >= -2.0) and
            (cy >= self.top_y_px - int(0.35 * h))
        )
        return is_inside, dist_ground

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if not self.calibrating:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.calibration_clicks.append((x, y))
            urutan = ["1:Kiri-Bawah", "2:Kiri-Depan", "3:Kanan-Depan", "4:Kanan-Bawah"]
            idx = len(self.calibration_clicks) - 1
            print(f"[KALIBRASI 3 GARIS] Titik {idx + 1}/4 ({urutan[idx]}): ({x}, {y})")
            if len(self.calibration_clicks) == 4:
                self.roi_points = np.array(self.calibration_clicks, dtype=np.int32)
                self._sync_params_from_points()
                self._update_perspective_matrix()
                self.calibrating = False
                self.calibration_clicks.clear()
                self.save_config()
                print("[KALIBRASI 3 GARIS] 3 garis lapangan kuning berhasil disimpan!")

    def start_calibration(self) -> None:
        self.calibration_clicks.clear()
        self.calibrating = True
        print("\n=== MODE KALIBRASI 3 GARIS LAPANGAN KUNING (KLIK 4 TITIK) ===")
        print("Klik 4 titik secara berurutan membentuk 3 garis (Samping Kiri, Depan, Samping Kanan):")
        print("  1. Kiri-Bawah -> 2. Kiri-Depan -> 3. Kanan-Depan -> 4. Kanan-Bawah")

    def reset_default(self) -> None:
        self.roi_points = np.array(DEFAULT_3LINE_ROI_POINTS, dtype=np.int32)
        self.hsv_ranges = {k: list(v) for k, v in DEFAULT_NOIR_HSV_RANGES.items()}
        self._sync_params_from_points()
        self.calibrating = False
        self.calibration_clicks.clear()
        self._update_perspective_matrix()
        self.save_config()
        print("[INFO] 3 garis lapangan kuning & HSV di-reset ke ukuran lebar standar.")

    def save_config(self) -> None:
        data = {
            "version": CONFIG_VERSION,
            "field_length_m": self.field_length_m,
            "field_width_m": self.field_width_m,
            "camera_distance_m": self.camera_distance_m,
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
                print("[INFO] Memperbarui konfigurasi lama ke versi v5 (Garis Diperlebar & Perbaikan HSV Biru)...")
                self.save_config()
                return
            pts = np.array(data.get("roi_points", []), dtype=np.int32)
            if pts.shape == (4, 2):
                self.roi_points = pts
            self.field_length_m = float(data.get("field_length_m", self.field_length_m))
            self.field_width_m = float(data.get("field_width_m", self.field_width_m))
            self.camera_distance_m = float(data.get("camera_distance_m", self.camera_distance_m))
            self.swap_rb = bool(data.get("swap_rb", self.swap_rb))
            self.brightness_offset = int(data.get("brightness_offset", self.brightness_offset))
            self.clahe_clip_x10 = int(data.get("clahe_clip_x10", self.clahe_clip_x10))
            self.robot_bottom_y = int(data.get("robot_bottom_y", self.robot_bottom_y))
            saved_hsv = data.get("hsv_ranges")
            if isinstance(saved_hsv, dict):
                for k in self.hsv_ranges:
                    if k in saved_hsv and len(saved_hsv[k]) == 3:
                        self.hsv_ranges[k] = [int(x) for x in saved_hsv[k]]
            print(f"[INFO] Konfigurasi 3 Garis & HSV NoIR (v5) dimuat dari {self.config_path}")
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"[PERINGATAN] Gagal membaca {self.config_path}, memakai pengaturan default: {e}")


class ROISizeTrackbarWindow:
    """Jendela Trackbar [u] untuk mengatur ukuran 3 garis lapangan kuning, ukuran lapangan, & jarak kamera."""

    WINDOW_NAME = "Atur Ukuran 3 Garis Lapangan Kuning [U]"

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
        cv2.resizeWindow(self.WINDOW_NAME, 460, 410)
        m = self.roi_manager
        noop = lambda _x: None

        cv2.createTrackbar("Lebar Depan (px)", self.WINDOW_NAME, m.top_width_px, FRAME_WIDTH - 10, noop)
        cv2.createTrackbar("Lebar Bawah (px)", self.WINDOW_NAME, m.bottom_width_px, FRAME_WIDTH - 4, noop)
        cv2.createTrackbar("Tinggi ROI (px)", self.WINDOW_NAME, m.roi_height_px, FRAME_HEIGHT - 40, noop)
        cv2.createTrackbar("Geser Tengah X", self.WINDOW_NAME, m.center_x_px, FRAME_WIDTH - 40, noop)
        cv2.createTrackbar("Garis Depan Y", self.WINDOW_NAME, m.top_y_px, FRAME_HEIGHT - 60, noop)
        cv2.createTrackbar("Batas Bawah Y", self.WINDOW_NAME, m.robot_bottom_y, FRAME_HEIGHT, noop)
        cv2.createTrackbar("Panjang Lap (cm)", self.WINDOW_NAME, int(m.field_length_m * 100), 400, noop)
        cv2.createTrackbar("Lebar Lap (cm)", self.WINDOW_NAME, int(m.field_width_m * 100), 400, noop)
        cv2.createTrackbar("Jarak Kam (cm)", self.WINDOW_NAME, int(m.camera_distance_m * 100), 400, noop)
        self.active = True
        print("[ATUR 3 GARIS] Geser slider ukuran 3 garis lapangan kuning. Tekan 's' untuk menyimpan.")

    def read_sliders(self) -> None:
        if not self.active:
            return
        top_w = cv2.getTrackbarPos("Lebar Depan (px)", self.WINDOW_NAME)
        bot_w = cv2.getTrackbarPos("Lebar Bawah (px)", self.WINDOW_NAME)
        h_px = cv2.getTrackbarPos("Tinggi ROI (px)", self.WINDOW_NAME)
        cx = cv2.getTrackbarPos("Geser Tengah X", self.WINDOW_NAME)
        ty = cv2.getTrackbarPos("Garis Depan Y", self.WINDOW_NAME)
        rby = cv2.getTrackbarPos("Batas Bawah Y", self.WINDOW_NAME)
        flen = cv2.getTrackbarPos("Panjang Lap (cm)", self.WINDOW_NAME)
        fwid = cv2.getTrackbarPos("Lebar Lap (cm)", self.WINDOW_NAME)
        cdist = cv2.getTrackbarPos("Jarak Kam (cm)", self.WINDOW_NAME)
        self.roi_manager.update_points_from_sliders(top_w, bot_w, h_px, cx, ty, rby, flen, fwid, cdist)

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
                print("[KAMERA] Sudut pandang dikunci ke Posisi Standar (Full FOV - Tanpa Zoom).")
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
        frame = np.full((self.height, self.width, 3), (140, 95, 45), dtype=np.uint8)
        roi_pts = np.array(DEFAULT_3LINE_ROI_POINTS, dtype=np.int32)
        cv2.fillPoly(frame, [roi_pts], (160, 175, 130))

        offset = int(8 * math.sin(self.sim_step * 0.05))
        # 1. Kotak Biru di DALAM lapangan kuning (TARGET) - sesuai foto terbaru Anda
        cv2.rectangle(frame, (265 + offset, 260), (410 + offset, 445), (210, 97, 20), -1)
        # 2. Kotak Merah di LUAR kiri lapangan kuning (BUKAN TARGET)
        cv2.rectangle(frame, (75, 160), (175, 310), (155, 65, 115), -1)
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


_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))


def _split_stacked_or_touching_boxes(mask: np.ndarray, min_dim: int = 50) -> np.ndarray:
    """
    Memisahkan dua kotak sewarna yang tampak bertumpuk vertikal (misal kotak biru atas
    di belakang kotak biru target di tengah lapangan) atau berhimpitan horizontal.
    """
    out_mask = mask.copy()
    cnts, _ = cv2.findContours(out_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        # 1. Cek tumpukan vertikal (h > 1.18 * w)
        if h > min_dim and h > 1.18 * w:
            roi_m = out_mask[y:y + h, x:x + w]
            row_counts = np.count_nonzero(roi_m, axis=1).astype(np.float32)
            step_h = max(4, int(h * 0.04))
            if len(row_counts) > step_h * 3:
                grad = np.abs(row_counts[step_h:] - row_counts[:-step_h])
                margin = int(h * 0.18)
                if len(grad) > 2 * margin:
                    split_rel = margin + int(np.argmax(grad[margin:len(grad) - margin])) + step_h // 2
                    if grad[split_rel - step_h // 2] > w * 0.20:
                        split_y = y + split_rel
                        out_mask[max(0, split_y - 2):min(out_mask.shape[0], split_y + 3), x:x + w] = 0
        # 2. Cek himpitan horizontal (w > 1.18 * h)
        elif w > min_dim and w > 1.18 * h:
            roi_m = out_mask[y:y + h, x:x + w]
            col_counts = np.count_nonzero(roi_m, axis=0).astype(np.float32)
            step_w = max(4, int(w * 0.04))
            if len(col_counts) > step_w * 3:
                grad = np.abs(col_counts[step_w:] - col_counts[:-step_w])
                margin = int(w * 0.18)
                if len(grad) > 2 * margin:
                    split_rel = margin + int(np.argmax(grad[margin:len(grad) - margin])) + step_w // 2
                    if grad[split_rel - step_w // 2] > h * 0.22:
                        split_x = x + split_rel
                        out_mask[y:y + h, max(0, split_x - 2):min(out_mask.shape[1], split_x + 3)] = 0
    return out_mask


def segment_colors_noir(
    frame_small_bgr: np.ndarray,
    hsv_ranges: Dict[str, List[int]],
    brightness_offset: int = 0,
    clahe_clip_x10: int = 20,
    horizon_top_y_small: int = int(DEFAULT_HORIZON_TOP_Y * PROC_SCALE),
    robot_bot_y_small: int = int(DEFAULT_ROBOT_BODY_BOTTOM_Y * PROC_SCALE)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Metode Segmentasi Warna & Pencahayaan Khusus Kamera Raspi NoIR V2:
    - Merah: Hue 0-12 & 124-180 + syarat dominasi kanal R > G + 12.
    - Biru : Hue 96-128, S >= 145, V >= 70 + syarat dominasi kanal B - G > 45 dan B - R > 70
             (memastikan kotak biru di dalam lapangan kuning terdeteksi penuh!).
    """
    blurred = cv2.GaussianBlur(frame_small_bgr, (5, 5), 0)
    b_ch, g_ch, r_ch = cv2.split(blurred)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    if brightness_offset != 0:
        v_ch = np.clip(v_ch.astype(np.int16) + brightness_offset, 0, 255).astype(np.uint8)
    if clahe_clip_x10 > 5:
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip_x10) / 10.0, tileGridSize=(8, 8))
        v_ch = clahe.apply(v_ch)

    hsv_adj = cv2.merge((h_ch, s_ch, v_ch))

    r1_low = np.array(hsv_ranges["red1_lower"], dtype=np.uint8)
    r1_high = np.array(hsv_ranges["red1_upper"], dtype=np.uint8)
    r2_low = np.array(hsv_ranges["red2_lower"], dtype=np.uint8)
    r2_high = np.array(hsv_ranges["red2_upper"], dtype=np.uint8)
    mask_red_hsv = cv2.bitwise_or(
        cv2.inRange(hsv_adj, r1_low, r1_high),
        cv2.inRange(hsv_adj, r2_low, r2_high)
    )

    b_low = np.array(hsv_ranges["blue_lower"], dtype=np.uint8)
    b_high = np.array(hsv_ranges["blue_upper"], dtype=np.uint8)
    mask_blue_hsv = cv2.inRange(hsv_adj, b_low, b_high)

    r_int = r_ch.astype(np.int16)
    g_int = g_ch.astype(np.int16)
    b_int = b_ch.astype(np.int16)

    red_dom = np.where(r_int > g_int + 12, 255, 0).astype(np.uint8)
    blue_dom = np.where((b_int - g_int > 45) & (b_int - r_int > 70), 255, 0).astype(np.uint8)

    valid_zone = np.zeros(mask_red_hsv.shape, dtype=np.uint8)
    valid_zone[max(0, horizon_top_y_small):min(valid_zone.shape[0], robot_bot_y_small), :] = 255

    mask_red = cv2.bitwise_and(cv2.bitwise_and(mask_red_hsv, red_dom), valid_zone)
    mask_blue = cv2.bitwise_and(cv2.bitwise_and(mask_blue_hsv, blue_dom), valid_zone)

    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_red = _split_stacked_or_touching_boxes(mask_red, min_dim=int(90 * PROC_SCALE))

    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_blue = _split_stacked_or_touching_boxes(mask_blue, min_dim=int(90 * PROC_SCALE))

    return mask_red, mask_blue


def evaluate_square_shape(
    cnt: np.ndarray,
    min_area: float
) -> Tuple[bool, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """Metode Segmentasi Bentuk Kotak 2D & Kubus 3D."""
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
    approx = cv2.approxPolyDP(hull, 0.035 * peri, True)
    if not (4 <= len(approx) <= 6) or not cv2.isContourConvex(approx):
        return False, 0.0, None, None

    rot_box_pts = cv2.boxPoints(rot_rect)
    rect_score = np.clip((rectangularity - 0.60) / 0.32, 0.0, 1.0)
    aspect_score = np.clip((rot_aspect - 0.35) / 0.50, 0.0, 1.0)
    solidity_score = np.clip((solidity - 0.60) / 0.35, 0.0, 1.0)

    shape_score = 0.45 * rect_score + 0.30 * aspect_score + 0.25 * solidity_score
    return True, float(np.clip(shape_score, 0.0, 1.0)), approx, rot_box_pts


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
    min_area_scaled = roi_manager.get_dynamic_min_area() * (PROC_SCALE ** 2)

    mask_red_small, mask_blue_small = segment_colors_noir(
        frame_small,
        hsv_ranges,
        brightness_offset=roi_manager.brightness_offset,
        clahe_clip_x10=roi_manager.clahe_clip_x10,
        horizon_top_y_small=int(DEFAULT_HORIZON_TOP_Y * PROC_SCALE),
        robot_bot_y_small=int(roi_manager.robot_bottom_y * PROC_SCALE)
    )

    detected_list: List[DetectedObject] = []
    obj_counter = 1

    for color_name, color_mask in [("Merah", mask_red_small), ("Biru", mask_blue_small)]:
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            is_sq, shape_score, approx_small, rot_box_small = evaluate_square_shape(cnt, min_area_scaled)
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

            M = cv2.moments(hull_s)
            if M["m00"] != 0:
                cx = int((M["m10"] / M["m00"]) * inv_scale)
                cy = int((M["m01"] / M["m00"]) * inv_scale)
            else:
                cx, cy = x + w // 2, y + h // 2

            ground_y = int(y + 0.82 * h)
            is_inside, signed_dist_px = roi_manager.check_object_in_field(x, y, w, h, cx, cy, ground_y)

            margin_px = abs(signed_dist_px)
            spatial_score = float(np.clip(0.72 + 0.28 * min(margin_px / 25.0, 1.0), 0.0, 1.0))

            total_conf = (0.42 * shape_score + 0.33 * color_purity + 0.25 * spatial_score) * 100.0
            confidence_pct = round(float(np.clip(total_conf, 55.0, 99.9)), 1)

            if is_inside:
                label_status = "TARGET"
                target_ket = "Iya"
                confidence_desc = f"Yakin Target: {confidence_pct:.1f}%"
            else:
                label_status = "BUKAN TARGET"
                target_ket = "Tidak"
                confidence_desc = f"Yakin Bukan Target: {confidence_pct:.1f}%"

            pos_m = roi_manager.pixel_to_meter(cx, ground_y)
            size_m = (
                round(w / max(roi_manager.px_per_meter_x, 1.0), 3),
                round(h / max(roi_manager.px_per_meter_y, 1.0), 3)
            )

            detected_list.append(
                DetectedObject(
                    obj_id=obj_counter,
                    color_name=color_name,
                    is_inside_roi=is_inside,
                    label_status=label_status,
                    target_ket=target_ket,
                    confidence_pct=confidence_pct,
                    confidence_desc=confidence_desc,
                    shape_score_pct=round(shape_score * 100.0, 1),
                    color_score_pct=round(color_purity * 100.0, 1),
                    bbox=(x, y, w, h),
                    rot_box_pts=rot_box_full,
                    center_px=(cx, cy),
                    ground_px=(cx, ground_y),
                    pos_meter=pos_m,
                    size_meter=size_m,
                    approx_pts=approx_full
                )
            )
            obj_counter += 1

    detected_list.sort(key=lambda o: (not o.is_inside_roi, o.obj_id))
    for idx, o in enumerate(detected_list, start=1):
        o.obj_id = idx

    return detected_list, mask_red_small, mask_blue_small


def draw_visual_overlay(
    frame: np.ndarray,
    objects: List[DetectedObject],
    roi_manager: FieldROIManager,
    fps: float
) -> np.ndarray:
    """
    Menggambar 3 GARIS LAPANGAN WARNA KUNING (Samping Kiri, Depan, Samping Kanan)
    yang sudah diperlebar serta label TARGET (% Yakin Target) dan BUKAN TARGET (% Yakin Bukan Target).
    """
    canvas = frame.copy()

    pts = roi_manager.roi_points.reshape((-1, 1, 2))
    cv2.polylines(canvas, [pts], isClosed=False, color=(0, 0, 0), thickness=7, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts], isClosed=False, color=(0, 255, 255), thickness=4, lineType=cv2.LINE_AA)

    corner_labels = ["1:Kiri-Bawah", "2:Kiri-Depan", "3:Kanan-Depan", "4:Kanan-Bawah"]
    for idx, pt in enumerate(roi_manager.roi_points):
        px, py = int(pt[0]), int(pt[1])
        cv2.circle(canvas, (px, py), 6, (0, 140, 255), -1)
        cv2.putText(
            canvas, corner_labels[idx], (max(min(px - 35, canvas.shape[1] - 95), 5), max(py - 10, 38)),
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
        cv2.circle(canvas, (gx, gy), 5, box_color, -1)

        line1 = f"{obj.label_status} ({obj.color_name} - Kotak)"
        line2 = f"Target: {obj.target_ket} | {obj.confidence_desc}"
        line3 = f"Pos Lapangan: ({obj.pos_meter[0]:.2f}m, {obj.pos_meter[1]:.2f}m)"

        label_y = max(y - 42, 38) if not obj.is_inside_roi else min(max(y + 10, 42), canvas.shape[0] - 42)
        box_w_label = 278 if not obj.is_inside_roi else 245
        label_x = min(max(x, 4), canvas.shape[1] - box_w_label - 4)
        for (px_l, py_l) in placed_labels:
            if abs(label_x - px_l) < 220 and abs(label_y - py_l) < 48:
                label_y = max(py_l - 52, 38) if label_y <= py_l else min(py_l + 52, canvas.shape[0] - 38)
        placed_labels.append((label_x, label_y))

        cv2.rectangle(canvas, (label_x, label_y - 14), (label_x + box_w_label, label_y + 34), (20, 20, 20), -1)
        cv2.rectangle(canvas, (label_x, label_y - 14), (label_x + box_w_label, label_y + 34), box_color, 1)

        cv2.putText(canvas, line1, (label_x + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, box_color, 1)
        cv2.putText(canvas, line2, (label_x + 4, label_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1)
        cv2.putText(canvas, line3, (label_x + 4, label_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    jml_target = sum(1 for o in objects if o.is_inside_roi)
    jml_bukan = sum(1 for o in objects if not o.is_inside_roi)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (15, 15, 15), -1)
    header_text = (
        f"FPS:{fps:.1f} (FOV Standar) | TARGET:{jml_target} | BUKAN TARGET:{jml_bukan} | "
        f"[U] Ukuran 3 Garis [T] HSV & Cahaya [C] Klik"
    )
    cv2.putText(canvas, header_text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
    return canvas


def print_console_report(objects: List[DetectedObject], fps: float) -> None:
    if not objects:
        return
    print("-" * 112)
    print(
        f"{'ID':<3} | {'WARNA':<6} | {'POSISI AREA':<18} | {'KETERANGAN':<13} | "
        f"{'TARGET?':<7} | {'PERSENTASE KEYAKINAN KAMERA':<28} | {'KOORDINAT (m)'} (FPS: {fps:.1f})"
    )
    print("-" * 112)
    for o in objects:
        posisi = "Dalam Lap. Kuning" if o.is_inside_roi else "Luar Lap. Kuning"
        koord = f"X={o.pos_meter[0]:.2f}m, Y={o.pos_meter[1]:.2f}m"
        print(
            f"{o.obj_id:<3} | {o.color_name:<6} | {posisi:<18} | "
            f"{o.label_status:<13} | {o.target_ket:<7} | {o.confidence_desc:<28} | {koord}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi Objek Kotak Merah & Biru pada Lapangan Kuning (3 Garis Lebar, FOV Standar) - Raspi 3 & NoIR V2"
    )
    parser.add_argument("--simulasi", action="store_true", help="Jalankan mode simulasi")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI")
    parser.add_argument("--swap-rb", action="store_true", help="Balik kanal warna Merah dan Biru jika diperlukan")
    parser.add_argument("--panjang-lapangan", type=float, default=None, help="Panjang lapangan dalam meter (misal 1.0)")
    parser.add_argument("--lebar-lapangan", type=float, default=None, help="Lebar lapangan dalam meter (misal 1.0)")
    parser.add_argument("--jarak-kamera", type=float, default=None, help="Jarak kamera terhadap lapangan dalam meter")
    parser.add_argument("--self-test", action="store_true", help="Jalankan pengujian otomatis")
    args = parser.parse_args()

    roi_manager = FieldROIManager(FRAME_WIDTH, FRAME_HEIGHT)
    if args.swap_rb:
        roi_manager.swap_rb = True
    if args.panjang_lapangan is not None:
        roi_manager.field_length_m = args.panjang_lapangan
    if args.lebar_lapangan is not None:
        roi_manager.field_width_m = args.lebar_lapangan
    if args.jarak_kamera is not None:
        roi_manager.camera_distance_m = args.jarak_kamera
    roi_manager._update_perspective_matrix()

    camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=args.simulasi or args.self_test)
    roi_tuner = ROISizeTrackbarWindow(roi_manager)
    hsv_tuner = HSVLightingTrackbarWindow(roi_manager)

    if args.self_test:
        ok, frame, _ = camera.read_latest(swap_rb=roi_manager.swap_rb)
        assert ok
        objs, _, _ = detect_square_objects(frame, roi_manager.hsv_ranges, roi_manager)
        print_console_report(objs, 150.0)
        targets = [o for o in objs if o.is_inside_roi]
        non_targets = [o for o in objs if not o.is_inside_roi]
        assert len(targets) == 1 and targets[0].color_name == "Biru"
        assert len(non_targets) == 1 and non_targets[0].color_name == "Merah"
        print("[SELF-TEST] SUKSES: Kotak Biru di dalam lapangan kuning terbaca TARGET, Kotak Merah di luar terbaca BUKAN TARGET!")
        camera.release()
        return

    window_name = "Raspi 3 NoIR V2 - Deteksi Objek Lapangan Kuning (3 Garis, FOV Standar)"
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
                elif key == ord("m"):
                    show_masks = not show_masks
                    if not show_masks:
                        cv2.destroyWindow("Mask HSV Merah & Biru NoIR")
                elif key == ord("c"):
                    roi_manager.start_calibration()
                elif key == ord("b"):
                    roi_manager.swap_rb = not roi_manager.swap_rb
                    print(f"[INFO] Swap Red/Blue Channel: {'AKTIF' if roi_manager.swap_rb else 'NONAKTIF'}")
                elif key == ord("s"):
                    roi_manager.save_config()
                    print(f"[INFO] Konfigurasi 3 Garis & HSV NoIR disimpan ke {CONFIG_FILE}")
                elif key == ord("r"):
                    roi_manager.reset_default()
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        roi_tuner.close()
        hsv_tuner.close()
        camera.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
