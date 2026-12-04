#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROGRAM REAL-TIME DETEKSI OBJEK & PENGUKUR JARAK KAMERA KHUSUS LOMBA KRAI 2027 (VERSI v9)
Perangkat : Raspberry Pi 3 Model B/B+ & Kamera Raspi NoIR V2 (IMX219 Tanpa Filter IR)
Nama File : deteksi_objek_lapangan_new.py

Spesifikasi Objek Lomba KRAI 2027 yang Didukung:
1. Kotak Besar         : 35 x 35 cm (Jangkauan deteksi kamera: ~40 cm s/d ~619 cm / 6.19 meter)
2. Kotak Kecil/Skyblock: 20 x 20 cm (Jangkauan deteksi kamera: ~23 cm s/d ~354 cm / 3.54 meter)

Fitur Utama Versi v9 (Edisi KRAI 2027):
- Mendukung 3 Mode Pengukuran Objek KRAI 2027 yang bisa diganti instan dengan tombol '[O]':
  1. MODE AUTO (35x35 & 20x20): Otomatis mengklasifikasikan apakah objek di lantai adalah
     "Kotak Besar 35x35" atau "Skyblock 20x20" berdasarkan skala perspektif lapangan, sekaligus
     menampilkan jarak untuk kedua ukuran (35cm & 20cm) di layar dan terminal.
  2. MODE KOTAK BESAR (35x35 cm): Mengunci perhitungan jarak khusus Kotak Besar 35x35 cm.
  3. MODE SKYBLOCK KECIL (20x20 cm): Mengunci perhitungan jarak khusus Skyblock 20x20 cm.
- Menampilkan Jarak Lurus Kamera ke Objek (cm & meter), Sudut Arah Robot (-kiri / +kanan derajat),
  Status TARGET (Dalam Lapangan Kuning) vs BUKAN TARGET (Luar Lapangan Kuning), Persentase Keyakinan,
  serta Rekor Jarak Terdekat (Min) & Terjauh (Max) secara real-time bebas lag/freeze.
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
# KONFIGURASI DEFAULT (VERSI v9 - EDISI LOMBA KRAI 2027: 35x35 cm & 20x20 cm)
# ==============================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROC_SCALE = 0.5              # Pemrosesan segmentasi 0.5x (320x240) agar bebas lag/freeze
CONFIG_FILE = "config_lapangan_noir.json"
CONFIG_VERSION = "v9_krai2027_35x35_and_20x20"

# Spesifikasi Optik Standar Kamera Raspberry Pi NoIR V2 (Sensor Sony IMX219):
# - Focal Length fisik (f) = 3.04 mm
# - Horizontal Field of View (HFOV) Full Sensor = 62.2 derajat
# - Vertical Field of View (VFOV) Full Sensor   = 48.8 derajat
# - Focal Length Efektif (piksel) pada lebar 640 px:
#   F_px = (640 / 2) / tan(62.2 / 2 deg) = 320 / tan(31.1 deg) = 530.5 piksel
IMX219_HFOV_DEG = 62.2
DEFAULT_FOCAL_LENGTH_PX = (FRAME_WIDTH * 0.5) / math.tan(math.radians(IMX219_HFOV_DEG * 0.5))

# Ukuran Resmi Objek Lomba KRAI 2027:
KRAI_BIG_BOX_CM = 35.0           # Kotak Besar KRAI 2027: 35 x 35 cm
KRAI_SMALL_SKYBLOCK_CM = 20.0    # Kotak Kecil / Skyblock KRAI 2027: 20 x 20 cm
KRAI_MODES = ["AUTO (35x35 & 20x20)", "KOTAK BESAR (35x35cm)", "SKYBLOCK (20x20cm)"]

# Koordinat 4 titik ujung pembentuk 3 GARIS LAPANGAN WARNA KUNING
# Urutan: [0: Kiri-Bawah -> 1: Kiri-Depan -> 2: Kanan-Depan -> 3: Kanan-Bawah]
DEFAULT_3LINE_ROI_POINTS = [
    [42,  308],  # Titik 1: Ujung Kiri-Bawah
    [148, 258],  # Titik 2: Sudut Kiri-Depan
    [472, 248],  # Titik 3: Sudut Kanan-Depan
    [585, 292],  # Titik 4: Ujung Kanan-Bawah
]

DEFAULT_HORIZON_TOP_Y = 110
DEFAULT_ROBOT_BODY_BOTTOM_Y = 476

# Rentang HSV Khusus Kamera Raspi NoIR V2 (Biru & Merah sama-sama sensitif)
DEFAULT_NOIR_HSV_RANGES: Dict[str, List[int]] = {
    "red1_lower": [0, 70, 45],
    "red1_upper": [12, 255, 255],
    "red2_lower": [122, 70, 45],
    "red2_upper": [180, 255, 255],
    "blue_lower": [85, 60, 40],
    "blue_upper": [123, 255, 255],
}

BASE_MIN_CONTOUR_AREA = 1600     # Luas minimum pada jarak dekat-menengah (px^2 pada 640x480)
FAR_MIN_CONTOUR_AREA = 625       # Luas minimum jarak jauh (~25x25 px pada 640x480)
MIN_SQUARE_ASPECT = 0.36
MIN_RECTANGULARITY = 0.64
MIN_SOLIDITY = 0.60


@dataclass
class DetectedObject:
    obj_id: int
    color_name: str                  # "Merah" atau "Biru"
    krai_type: str                   # "Kotak Besar 35x35" atau "Skyblock 20x20"
    obj_width_cm: float              # 35.0 atau 20.0
    is_inside_roi: bool              # True = Di Dalam Lapangan Kuning, False = Di Luar
    label_status: str                # "TARGET" atau "BUKAN TARGET"
    target_ket: str                  # "Iya" atau "Tidak"
    confidence_pct: float            # Persentase keyakinan kamera (0.0 - 100.0)
    confidence_desc: str             # "Yakin Target: XX.X%" atau "Yakin Bukan Target: XX.X%"
    distance_cm: float               # Jarak utama kamera ke objek (cm) sesuai jenis kotak KRAI
    distance_m: float                # Jarak utama kamera ke objek (meter)
    dist_big_35_cm: float            # Jarak jika dihitung sebagai Kotak Besar 35x35 cm
    dist_small_20_cm: float          # Jarak jika dihitung sebagai Skyblock 20x20 cm
    angle_deg: float                 # Sudut horizontal objek dari tengah kamera (-kiri / +kanan)
    range_zone: str                  # Kategori jarak ("Dekat", "Optimal", "Jauh", "Maksimum")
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
    Mengelola 3 Garis Lapangan Warna Kuning, Pengukuran Jarak Kamera ke Objek KRAI 2027
    (Kotak Besar 35x35 cm & Skyblock 20x20 cm), Rekor Jangkauan Terdekat/Terjauh,
    serta Pengaturan HSV & Pencahayaan NoIR V2.
    """

    def __init__(self, frame_w: int, frame_h: int, config_path: str = CONFIG_FILE):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.config_path = config_path
        self.calibration_clicks: List[Tuple[int, int]] = []
        self.calibrating = False

        self.field_length_m = 1.0
        self.field_width_m = 1.0
        self.camera_distance_m = 0.80    # Jarak referensi kalibrasi kamera ke objek (default 80 cm)
        self.krai_mode_idx = 0           # 0=AUTO (35x35 & 20x20), 1=Kotak Besar 35x35, 2=Skyblock 20x20
        self.object_width_cm = KRAI_SMALL_SKYBLOCK_CM
        self.focal_length_px = DEFAULT_FOCAL_LENGTH_PX
        self.swap_rb = False

        self.brightness_offset = 0
        self.clahe_clip_x10 = 15
        self.robot_bottom_y = DEFAULT_ROBOT_BODY_BOTTOM_Y

        # Pencatat jangkauan deteksi terdekat & terjauh secara real-time
        self.min_detected_cm: Optional[float] = None
        self.max_detected_cm: Optional[float] = None
        self._ema_dist_by_key: Dict[str, float] = {}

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

    def cycle_krai_mode(self) -> None:
        self.krai_mode_idx = (self.krai_mode_idx + 1) % len(KRAI_MODES)
        if self.krai_mode_idx == 1:
            self.object_width_cm = KRAI_BIG_BOX_CM
        elif self.krai_mode_idx == 2:
            self.object_width_cm = KRAI_SMALL_SKYBLOCK_CM
        self.reset_distance_records()
        self.save_config()
        print(f"[MODE KRAI 2027] Diubah ke: {KRAI_MODES[self.krai_mode_idx]}")

    def get_extended_field_polygon(self) -> np.ndarray:
        kb, kd, knd, knb = self.roi_points
        bot_limit_y = max(int(self.robot_bottom_y), int(max(kb[1], knb[1]) + 20))
        return np.array([
            [0,                  bot_limit_y],
            [int(kb[0]),         int(kb[1])],
            [int(kd[0]),         int(kd[1])],
            [int(knd[0]),        int(knd[1])],
            [int(knb[0]),        int(knb[1])],
            [self.frame_w - 1,   bot_limit_y],
        ], dtype=np.int32)

    def classify_krai_box_size(self, w_px: int, h_px: int, ground_y_px: int) -> Tuple[str, float]:
        """
        Menentukan apakah objek kotak adalah 'Kotak Besar 35x35' (35 cm) atau
        'Skyblock 20x20' (20 cm) pada Lomba KRAI 2027:
        - Jika mode dikunci ke Kotak Besar (idx=1) -> selalu 35.0 cm.
        - Jika mode dikunci ke Skyblock (idx=2)    -> selalu 20.0 cm.
        - Jika mode AUTO (idx=0)                   -> mengestimasi lebar fisik di lantai
          berdasarkan proporsi lebar lapangan pada posisi vertikal ground_y_px.
        """
        if self.krai_mode_idx == 1:
            return "Kotak Besar 35x35", KRAI_BIG_BOX_CM
        if self.krai_mode_idx == 2:
            return "Skyblock 20x20", KRAI_SMALL_SKYBLOCK_CM

        kb, kd, knd, knb = self.roi_points
        top_y = float((kd[1] + knd[1]) * 0.5)
        bot_y = float(max((kb[1] + knb[1]) * 0.5, top_y + 30.0))
        ratio = np.clip((float(ground_y_px) - top_y) / max(bot_y - top_y, 1.0), -1.5, 2.5)
        expected_field_px = float(self.top_width_px) + ratio * float(self.bottom_width_px - self.top_width_px)
        expected_field_px = max(expected_field_px, 60.0)

        eff_px = float(max(w_px, min(w_px, h_px) * 0.94))
        est_width_cm = (eff_px / expected_field_px) * (self.field_width_m * 100.0)

        # Titik tengah antara 20 cm dan 35 cm adalah 27.5 cm
        if est_width_cm >= 27.5:
            return "Kotak Besar 35x35", KRAI_BIG_BOX_CM
        return "Skyblock 20x20", KRAI_SMALL_SKYBLOCK_CM

    def calculate_camera_distance(
        self,
        w_px: int,
        h_px: int,
        cx_px: int,
        ground_y_px: int,
        color_name: str
    ) -> Tuple[str, float, float, float, float, float, float, str]:
        """
        Menghitung jarak lurus dari Lensa Kamera ke Objek Kotak KRAI 2027 (dalam cm dan meter),
        jarak untuk ukuran 35x35 cm, jarak untuk ukuran 20x20 cm, sudut arah horizontal (derajat),
        serta zona jangkauan deteksi menggunakan Pinhole Camera Model lensa IMX219:
            D_cm = (Lebar_Asli_Kotak_cm * Focal_Length_px) / Lebar_Piksel_Efektif
        """
        krai_type, active_w_cm = self.classify_krai_box_size(w_px, h_px, ground_y_px)
        eff_px = float(max(w_px, min(w_px, h_px) * 0.94, 4.0))

        raw_big_35_cm = float(np.clip((KRAI_BIG_BOX_CM * self.focal_length_px) / eff_px, 15.0, 800.0))
        raw_small_20_cm = float(np.clip((KRAI_SMALL_SKYBLOCK_CM * self.focal_length_px) / eff_px, 12.0, 600.0))
        raw_active_cm = raw_big_35_cm if active_w_cm >= 30.0 else raw_small_20_cm

        key_ema = f"{color_name}_{int(active_w_cm)}"
        prev_d = self._ema_dist_by_key.get(key_ema, raw_active_cm)
        if abs(raw_active_cm - prev_d) > 30.0:
            smooth_cm = raw_active_cm
        else:
            smooth_cm = 0.70 * prev_d + 0.30 * raw_active_cm
        self._ema_dist_by_key[key_ema] = smooth_cm

        dist_cm = round(smooth_cm, 1)
        dist_m = round(dist_cm / 100.0, 2)
        dist_big_35_cm = round(raw_big_35_cm, 1)
        dist_small_20_cm = round(raw_small_20_cm, 1)

        dx_px = float(cx_px) - (self.frame_w * 0.5)
        angle_deg = round(math.degrees(math.atan2(dx_px, self.focal_length_px)), 1)

        if self.min_detected_cm is None or dist_cm < self.min_detected_cm:
            self.min_detected_cm = dist_cm
        if self.max_detected_cm is None or dist_cm > self.max_detected_cm:
            self.max_detected_cm = dist_cm

        max_opt = 300.0 if active_w_cm >= 30.0 else 180.0
        max_far = 550.0 if active_w_cm >= 30.0 else 330.0
        min_near = 38.0 if active_w_cm >= 30.0 else 22.0

        if dist_cm < min_near:
            zone = f"Terlalu Dekat (<{min_near/100:.2f}m)"
        elif dist_cm <= max_opt:
            zone = f"Optimal Akurat ({min_near/100:.2f}-{max_opt/100:.1f}m)"
        elif dist_cm <= max_far:
            zone = f"Jarak Jauh ({max_opt/100:.1f}-{max_far/100:.1f}m)"
        else:
            zone = f"Batas Maksimum (>{max_far/100:.1f}m)"

        return (
            krai_type,
            active_w_cm,
            dist_cm,
            dist_m,
            dist_big_35_cm,
            dist_small_20_cm,
            angle_deg,
            zone,
        )

    def calibrate_distance_from_object(self, objects: List[DetectedObject]) -> None:
        if not objects:
            print("[KALIBRASI JARAK] Tidak ada objek kotak yang terdeteksi di layar untuk dikalibrasi!")
            return
        obj = objects[0]
        w_px, h_px = obj.bbox[2], obj.bbox[3]
        eff_px = float(max(w_px, min(w_px, h_px) * 0.94, 4.0))
        ref_dist_cm = max(self.camera_distance_m * 100.0, 15.0)
        self.focal_length_px = (ref_dist_cm * eff_px) / max(obj.obj_width_cm, 2.0)
        self._ema_dist_by_key.clear()
        self.save_config()
        print(
            f"[KALIBRASI JARAK KRAI SUKSES] {obj.krai_type} ({w_px}x{h_px} px) dikunci pada jarak "
            f"{ref_dist_cm:.1f} cm (Lebar={obj.obj_width_cm:.0f} cm -> F_px={self.focal_length_px:.1f})"
        )

    def reset_distance_records(self) -> None:
        self.min_detected_cm = None
        self.max_detected_cm = None
        self._ema_dist_by_key.clear()
        print("[RESET JARAK] Rekor jarak Terdekat (Min) & Terjauh (Max) telah di-reset ke 0.")

    def get_krai_range_limits_cm(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """
        Mengembalikan batas jarak teoretis (min_cm, max_cm) untuk:
        - Kotak Besar 35x35 cm -> (~38 cm s/d ~619 cm)
        - Skyblock 20x20 cm    -> (~22 cm s/d ~354 cm)
        """
        min_side_px = 30.0
        max_fov_px = 460.0
        big_min = round((KRAI_BIG_BOX_CM * self.focal_length_px) / max_fov_px, 0)
        big_max = round((KRAI_BIG_BOX_CM * self.focal_length_px) / min_side_px, 0)
        small_min = round((KRAI_SMALL_SKYBLOCK_CM * self.focal_length_px) / max_fov_px, 0)
        small_max = round((KRAI_SMALL_SKYBLOCK_CM * self.focal_length_px) / min_side_px, 0)
        return (big_min, big_max), (small_min, small_max)

    def get_perspective_min_area_scaled(self, cx_small: int, y_bottom_small: int) -> float:
        cx_full = float(cx_small) / PROC_SCALE
        y_full = float(y_bottom_small) / PROC_SCALE
        if cx_full < 55.0 or cx_full > (self.frame_w - 55.0):
            return float(BASE_MIN_CONTOUR_AREA * (PROC_SCALE ** 2))
        ratio_y = np.clip((y_full - 160.0) / 220.0, 0.0, 1.0)
        area_full = FAR_MIN_CONTOUR_AREA + (BASE_MIN_CONTOUR_AREA - FAR_MIN_CONTOUR_AREA) * (ratio_y ** 1.6)
        return float(area_full * (PROC_SCALE ** 2))

    def auto_calibrate_blue_from_center(self, frame_bgr: np.ndarray) -> None:
        kb, kd, knd, knb = self.roi_points
        cx = int((kd[0] + knd[0]) // 2)
        cy = int((kd[1] + knd[1]) // 2) - 10
        x1, x2 = max(0, cx - 35), min(self.frame_w, cx + 35)
        y1, y2 = max(0, cy - 35), min(self.frame_h, cy + 35)
        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return
        hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_med, s_med, v_med = np.median(hsv_patch, axis=(0, 1))
        b_med, g_med, r_med = np.median(patch, axis=(0, 1))
        print(
            f"[AUTO-KALIBRASI BIRU] Sampel Tengah ({cx},{cy}) -> "
            f"BGR=({b_med:.0f},{g_med:.0f},{r_med:.0f}), HSV=({h_med:.0f},{s_med:.0f},{v_med:.0f})"
        )
        h_low = int(np.clip(h_med - 18, 75, 115))
        h_high = int(np.clip(h_med + 18, h_low + 10, 135))
        s_low = int(np.clip(s_med * 0.45, 35, 140))
        v_low = int(np.clip(v_med * 0.45, 30, 120))
        self.hsv_ranges["blue_lower"] = [h_low, s_low, v_low]
        self.hsv_ranges["blue_upper"] = [h_high, 255, 255]
        self.save_config()
        print(f"[AUTO-KALIBRASI BIRU] Rentang HSV Biru dikunci ke: {self.hsv_ranges['blue_lower']} s/d {self.hsv_ranges['blue_upper']}")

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
        cam_dist_cm: int,
        krai_mode: int
    ) -> None:
        self.top_width_px = max(top_w, 40)
        self.bottom_width_px = max(bot_w, 40)
        self.roi_height_px = max(height_px, 35)
        self.center_x_px = int(np.clip(center_x, 40, self.frame_w - 40))
        self.top_y_px = int(np.clip(top_y, 20, self.frame_h - 60))
        self.robot_bottom_y = int(np.clip(robot_bot_y, 250, self.frame_h))

        self.field_length_m = max(field_len_cm / 100.0, 0.20)
        self.field_width_m = max(field_wid_cm / 100.0, 0.20)
        self.camera_distance_m = max(cam_dist_cm / 100.0, 0.15)
        self.krai_mode_idx = int(np.clip(krai_mode, 0, 2))
        if self.krai_mode_idx == 1:
            self.object_width_cm = KRAI_BIG_BOX_CM
        elif self.krai_mode_idx == 2:
            self.object_width_cm = KRAI_SMALL_SKYBLOCK_CM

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
        kb, kd, knd, knb = self.roi_points
        bot_y = max(int(kb[1]), int(knb[1]), int(kd[1]) + 120)
        src = np.array([
            [float(kb[0]),  float(bot_y)],
            [float(kd[0]),  float(kd[1])],
            [float(knd[0]), float(knd[1])],
            [float(knb[0]), float(bot_y)],
        ], dtype=np.float32)
        dst = np.array([
            [0.0,                self.field_length_m],
            [0.0,                0.0],
            [self.field_width_m, 0.0],
            [self.field_width_m, self.field_length_m],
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
        return float(np.clip(scaled_area, 625.0, 5000.0))

    def pixel_to_meter(self, px: int, py: int) -> Tuple[float, float]:
        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.perspective_matrix)
        return round(float(transformed[0][0][0]), 2), round(float(transformed[0][0][1]), 2)

    def check_object_in_field(
        self, x: int, y: int, w: int, h: int, cx: int, cy: int, ground_y: int
    ) -> Tuple[bool, float]:
        ext_poly = self.get_extended_field_polygon()
        dist_ground = float(cv2.pointPolygonTest(ext_poly, (float(cx), float(ground_y)), measureDist=True))
        dist_left = float(cv2.pointPolygonTest(ext_poly, (float(x + 0.25 * w), float(ground_y)), measureDist=True))
        dist_right = float(cv2.pointPolygonTest(ext_poly, (float(x + 0.75 * w), float(ground_y)), measureDist=True))

        is_inside = (dist_ground >= 4.0) and (dist_left >= 0.0) and (dist_right >= 0.0)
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
        self.krai_mode_idx = 0
        self.object_width_cm = KRAI_SMALL_SKYBLOCK_CM
        self.focal_length_px = DEFAULT_FOCAL_LENGTH_PX
        self.reset_distance_records()
        self._sync_params_from_points()
        self.calibrating = False
        self.calibration_clicks.clear()
        self._update_perspective_matrix()
        self.save_config()
        print("[INFO] 3 garis lapangan, parameter KRAI 2027, & HSV di-reset ke standar v9.")

    def save_config(self) -> None:
        data = {
            "version": CONFIG_VERSION,
            "field_length_m": self.field_length_m,
            "field_width_m": self.field_width_m,
            "camera_distance_m": self.camera_distance_m,
            "krai_mode_idx": self.krai_mode_idx,
            "object_width_cm": self.object_width_cm,
            "focal_length_px": self.focal_length_px,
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
                print("[INFO] Memperbarui konfigurasi ke versi v9 (KRAI 2027: Kotak Besar 35x35 & Skyblock 20x20)...")
                self.save_config()
                return
            pts = np.array(data.get("roi_points", []), dtype=np.int32)
            if pts.shape == (4, 2):
                self.roi_points = pts
            self.field_length_m = float(data.get("field_length_m", self.field_length_m))
            self.field_width_m = float(data.get("field_width_m", self.field_width_m))
            self.camera_distance_m = float(data.get("camera_distance_m", self.camera_distance_m))
            self.krai_mode_idx = int(data.get("krai_mode_idx", self.krai_mode_idx))
            self.object_width_cm = float(data.get("object_width_cm", self.object_width_cm))
            self.focal_length_px = float(data.get("focal_length_px", self.focal_length_px))
            self.swap_rb = bool(data.get("swap_rb", self.swap_rb))
            self.brightness_offset = int(data.get("brightness_offset", self.brightness_offset))
            self.clahe_clip_x10 = int(data.get("clahe_clip_x10", self.clahe_clip_x10))
            self.robot_bottom_y = int(data.get("robot_bottom_y", self.robot_bottom_y))
            saved_hsv = data.get("hsv_ranges")
            if isinstance(saved_hsv, dict):
                for k in self.hsv_ranges:
                    if k in saved_hsv and len(saved_hsv[k]) == 3:
                        self.hsv_ranges[k] = [int(x) for x in saved_hsv[k]]
            print(f"[INFO] Konfigurasi KRAI 2027 (v9) dimuat dari {self.config_path}")
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"[PERINGATAN] Gagal membaca {self.config_path}, memakai pengaturan default: {e}")


class ROISizeTrackbarWindow:
    """Jendela Trackbar [u] untuk mengatur ukuran 3 garis lapangan kuning & Mode Objek KRAI 2027."""

    WINDOW_NAME = "Atur 3 Garis & Mode Objek KRAI 2027 [U]"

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
        cv2.resizeWindow(self.WINDOW_NAME, 460, 440)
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
        cv2.createTrackbar("Jarak Ref (cm)", self.WINDOW_NAME, int(m.camera_distance_m * 100), 500, noop)
        cv2.createTrackbar("Mode KRAI(0/1/2)", self.WINDOW_NAME, m.krai_mode_idx, 2, noop)
        self.active = True
        print("[ATUR KRAI 2027] Mode KRAI: 0=Auto(35&20cm), 1=Kotak Besar(35x35cm), 2=Skyblock(20x20cm). Tekan 's' simpan.")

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
        cdist = cv2.getTrackbarPos("Jarak Ref (cm)", self.WINDOW_NAME)
        kmode = cv2.getTrackbarPos("Mode KRAI(0/1/2)", self.WINDOW_NAME)
        self.roi_manager.update_points_from_sliders(top_w, bot_w, h_px, cx, ty, rby, flen, fwid, cdist, kmode)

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
                print("[KAMERA] Sudut pandang dikunci ke Posisi Standar (Full FOV 62.2 deg - Tanpa Zoom).")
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
        frame = np.full((self.height, self.width, 3), (90, 95, 100), dtype=np.uint8)
        roi_pts = np.array(DEFAULT_3LINE_ROI_POINTS, dtype=np.int32)
        cv2.fillPoly(frame, [roi_pts], (160, 175, 130))

        offset = int(6 * math.sin(self.sim_step * 0.05))
        # 1. Kotak Biru di DALAM lapangan kuning (TARGET)
        cv2.rectangle(frame, (210 + offset, 160), (395 + offset, 315), (165, 95, 55), -1)
        # 2. Kotak Merah di LUAR kanan lapangan kuning (BUKAN TARGET)
        cv2.rectangle(frame, (515, 175), (610, 310), (145, 75, 105), -1)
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
    """
    Memotong sayap piksel dinding/layar belakang (yang menempel di bagian atas kotak)
    dengan memverifikasi bahwa setiap kolom vertikal kotak wajib mencapai bagian dasar
    (28% terbawah) dari kontur kotak di lantai lapangan.
    """
    out_mask = mask.copy()
    cnts, _ = cv2.findContours(out_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) >= min_area_scaled:
            x, y, w, h = cv2.boundingRect(c)
            roi_m = out_mask[y:y + h, x:x + w]
            has_bottom = np.any(roi_m[int(h * 0.72):, :] > 0, axis=0)
            col_counts = np.count_nonzero(roi_m, axis=0)
            valid_cols = has_bottom & (col_counts >= 0.38 * h)
            if np.any(valid_cols):
                roi_m[:, ~valid_cols] = 0
                main_w = np.count_nonzero(valid_cols)
                row_counts = np.count_nonzero(roi_m, axis=1)
                roi_m[row_counts < 0.35 * main_w, :] = 0
    return out_mask


def segment_colors_noir(
    frame_small_bgr: np.ndarray,
    hsv_ranges: Dict[str, List[int]],
    brightness_offset: int = 0,
    clahe_clip_x10: int = 15,
    horizon_top_y_small: int = int(DEFAULT_HORIZON_TOP_Y * PROC_SCALE),
    robot_bot_y_small: int = int(DEFAULT_ROBOT_BODY_BOTTOM_Y * PROC_SCALE),
    min_area_scaled: float = 400.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Metode Segmentasi Warna & Pencahayaan Khusus Kamera Raspi NoIR V2 (Versi v9 - KRAI 2027).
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
    valid_zone[max(0, horizon_top_y_small):min(valid_zone.shape[0], robot_bot_y_small), :] = 255

    # 1. SEGMENTASI KOTAK MERAH
    r1_low = np.array(hsv_ranges["red1_lower"], dtype=np.uint8)
    r1_high = np.array(hsv_ranges["red1_upper"], dtype=np.uint8)
    r2_low = np.array(hsv_ranges["red2_lower"], dtype=np.uint8)
    r2_high = np.array(hsv_ranges["red2_upper"], dtype=np.uint8)
    mask_red_hsv = cv2.bitwise_or(
        cv2.inRange(hsv_for_red, r1_low, r1_high),
        cv2.inRange(hsv_for_red, r2_low, r2_high)
    )
    red_dom = np.where((r_f > g_f + 12.0) & (r_f >= b_f * 0.55), 255, 0).astype(np.uint8)
    mask_red = cv2.bitwise_and(cv2.bitwise_and(mask_red_hsv, red_dom), valid_zone)

    # 2. SEGMENTASI KOTAK BIRU (ADAPTIVE BLUE EXCESS SETARA MERAH)
    b_low = np.array(hsv_ranges["blue_lower"], dtype=np.uint8)
    b_high = np.array(hsv_ranges["blue_upper"], dtype=np.uint8)
    mb_gate = cv2.inRange(hsv_for_blue, b_low, b_high)
    b_dom_basic = np.where((b_f > g_f + 14.0) & (b_f > r_f + 20.0), 255, 0).astype(np.uint8)
    mb_gate = cv2.bitwise_and(cv2.bitwise_and(mb_gate, b_dom_basic), valid_zone)

    blue_excess = np.clip(b_f - (0.55 * g_f + 0.45 * r_f), 0, 255).astype(np.uint8)
    blue_excess_gated = cv2.bitwise_and(blue_excess, mb_gate)

    floor_y1 = int(80 * PROC_SCALE * 2)
    floor_y2 = int(220 * PROC_SCALE * 2)
    floor_slice = blue_excess_gated[floor_y1:floor_y2, :]
    nz_vals = floor_slice[floor_slice >= 14]
    if len(nz_vals) >= 80:
        peak_excess = float(np.percentile(nz_vals, 95))
        adapt_thresh = max(int(peak_excess * 0.58), 15)
        _, mask_blue = cv2.threshold(blue_excess_gated, adapt_thresh, 255, cv2.THRESH_BINARY)
    else:
        mask_blue = mb_gate

    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_red = _ground_anchored_box_cleanup(mask_red, min_area_scaled)

    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_blue = _ground_anchored_box_cleanup(mask_blue, min_area_scaled)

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
    rect_score = np.clip((rectangularity - 0.58) / 0.34, 0.0, 1.0)
    aspect_score = np.clip((rot_aspect - 0.32) / 0.52, 0.0, 1.0)
    solidity_score = np.clip((solidity - 0.58) / 0.36, 0.0, 1.0)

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
        robot_bot_y_small=int(roi_manager.robot_bottom_y * PROC_SCALE),
        min_area_scaled=min_area_scaled
    )

    detected_list: List[DetectedObject] = []
    obj_counter = 1

    for color_name, color_mask in [("Biru", mask_blue_small), ("Merah", mask_red_small)]:
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x_c, y_c, w_c, h_c = cv2.boundingRect(cnt)
            adaptive_min_area = roi_manager.get_perspective_min_area_scaled(x_c + w_c // 2, y_c + h_c)

            is_sq, shape_score, approx_small, rot_box_small = evaluate_square_shape(cnt, adaptive_min_area)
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

            if (y + h) < 180:
                continue

            M = cv2.moments(hull_s)
            if M["m00"] != 0:
                cx = int((M["m10"] / M["m00"]) * inv_scale)
                cy = int((M["m01"] / M["m00"]) * inv_scale)
            else:
                cx, cy = x + w // 2, y + h // 2

            ground_y = int(y + 0.88 * h)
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

            (
                krai_type,
                obj_w_cm,
                dist_cm,
                dist_m,
                dist_big_35_cm,
                dist_small_20_cm,
                angle_deg,
                range_zone,
            ) = roi_manager.calculate_camera_distance(
                w_px=w,
                h_px=h,
                cx_px=cx,
                ground_y_px=ground_y,
                color_name=color_name
            )

            pos_m = roi_manager.pixel_to_meter(cx, ground_y)
            size_m = (
                round(w / max(roi_manager.px_per_meter_x, 1.0), 3),
                round(h / max(roi_manager.px_per_meter_y, 1.0), 3)
            )

            detected_list.append(
                DetectedObject(
                    obj_id=obj_counter,
                    color_name=color_name,
                    krai_type=krai_type,
                    obj_width_cm=obj_w_cm,
                    is_inside_roi=is_inside,
                    label_status=label_status,
                    target_ket=target_ket,
                    confidence_pct=confidence_pct,
                    confidence_desc=confidence_desc,
                    distance_cm=dist_cm,
                    distance_m=dist_m,
                    dist_big_35_cm=dist_big_35_cm,
                    dist_small_20_cm=dist_small_20_cm,
                    angle_deg=angle_deg,
                    range_zone=range_zone,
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

    detected_list.sort(key=lambda o: (not o.is_inside_roi, o.distance_cm))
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

    corner_labels = ["1:Kiri-Bawah", "2:Kiri-Depan", "3:Kanan-Depan", "4:Kanan-Bawah"]
    for idx, pt in enumerate(roi_manager.roi_points):
        px, py = int(pt[0]), int(pt[1])
        cv2.circle(canvas, (px, py), 6, (0, 140, 255), -1)
        cv2.putText(
            canvas, corner_labels[idx], (max(min(px - 35, canvas.shape[1] - 95), 5), max(py - 10, 48)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1
        )

    cam_origin_pt = (canvas.shape[1] // 2, canvas.shape[0] - 4)
    placed_labels = []

    for obj in objects:
        x, y, w, h = obj.bbox
        cx, cy = obj.center_px
        gx, gy = obj.ground_px
        box_color = (0, 255, 0) if obj.is_inside_roi else (0, 140, 255)

        cv2.line(canvas, cam_origin_pt, (gx, gy), (255, 220, 0), 1, cv2.LINE_AA)

        cv2.drawContours(canvas, [obj.rot_box_pts], 0, box_color, 3)
        cv2.circle(canvas, (cx, cy), 4, (255, 255, 255), -1)
        cv2.circle(canvas, (gx, gy), 5, box_color, -1)

        line1 = f"{obj.label_status} ({obj.color_name} - {obj.krai_type})"
        line2 = f"Target: {obj.target_ket} | {obj.confidence_desc}"
        line3 = f"Jarak: {obj.distance_cm:.1f} cm ({obj.distance_m:.2f}m) | Sudut: {obj.angle_deg:+.1f} deg"
        line4 = f"Ref KRAI -> [35x35]: {obj.dist_big_35_cm:.0f}cm | [20x20]: {obj.dist_small_20_cm:.0f}cm"

        label_y = min(y + h + 16, canvas.shape[0] - 54) if obj.is_inside_roi else max(y - 58, 52)
        box_w_label = 318
        label_x = min(max(x, 4), canvas.shape[1] - box_w_label - 4)
        for (px_l, py_l) in placed_labels:
            if abs(label_x - px_l) < 250 and abs(label_y - py_l) < 62:
                label_y = max(py_l - 66, 52) if label_y <= py_l else min(py_l + 66, canvas.shape[0] - 54)
        placed_labels.append((label_x, label_y))

        cv2.rectangle(canvas, (label_x, label_y - 14), (label_x + box_w_label, label_y + 49), (20, 20, 20), -1)
        cv2.rectangle(canvas, (label_x, label_y - 14), (label_x + box_w_label, label_y + 49), box_color, 1)

        cv2.putText(canvas, line1, (label_x + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, box_color, 1)
        cv2.putText(canvas, line2, (label_x + 4, label_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(canvas, line3, (label_x + 4, label_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 255, 255), 1)
        cv2.putText(canvas, line4, (label_x + 4, label_y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 220, 255), 1)

    jml_target = sum(1 for o in objects if o.is_inside_roi)
    jml_bukan = sum(1 for o in objects if not o.is_inside_roi)
    min_rec = f"{roi_manager.min_detected_cm:.0f}cm" if roi_manager.min_detected_cm is not None else "-"
    max_rec = f"{roi_manager.max_detected_cm:.0f}cm" if roi_manager.max_detected_cm is not None else "-"
    (b_min, b_max), (s_min, s_max) = roi_manager.get_krai_range_limits_cm()

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (15, 15, 15), -1)
    header_line1 = (
        f"KRAI 2027 (v9) FPS:{fps:.1f} | Mode:{KRAI_MODES[roi_manager.krai_mode_idx]} | "
        f"Rekor: Min={min_rec} Max={max_rec}"
    )
    header_line2 = (
        f"Batas [35x35]:{b_min:.0f}-{b_max:.0f}cm [20x20]:{s_min:.0f}-{s_max:.0f}cm | "
        f"[O] Ganti Ukuran KRAI [D] Kalibrasi Jarak [X] Reset [K] Biru"
    )
    cv2.putText(canvas, header_line1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    cv2.putText(canvas, header_line2, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (210, 255, 210), 1)
    return canvas


def print_console_report(objects: List[DetectedObject], roi_manager: FieldROIManager, fps: float) -> None:
    if not objects:
        return
    min_rec = f"{roi_manager.min_detected_cm:.1f}cm" if roi_manager.min_detected_cm is not None else "-"
    max_rec = f"{roi_manager.max_detected_cm:.1f}cm" if roi_manager.max_detected_cm is not None else "-"
    (b_min, b_max), (s_min, s_max) = roi_manager.get_krai_range_limits_cm()
    print("-" * 136)
    print(
        f"MODE KRAI 2027: {KRAI_MODES[roi_manager.krai_mode_idx]} | Rekor Terbaca -> Min: {min_rec} | Max: {max_rec} | "
        f"Jangkauan [35x35cm]: {b_min:.0f}-{b_max:.0f}cm ({b_max/100:.2f}m) | [20x20cm]: {s_min:.0f}-{s_max:.0f}cm ({s_max/100:.2f}m)"
    )
    print("-" * 136)
    print(
        f"{'ID':<2} | {'WARNA':<5} | {'JENIS OBJEK KRAI':<18} | {'STATUS':<12} | "
        f"{'JARAK UTAMA':<18} | {'REF 35x35':<10} | {'REF 20x20':<10} | {'SUDUT':<8} | {'KEYAKINAN'} (FPS:{fps:.1f})"
    )
    print("-" * 136)
    for o in objects:
        jarak_str = f"{o.distance_cm:5.1f}cm ({o.distance_m:4.2f}m)"
        r35_str = f"{o.dist_big_35_cm:5.1f}cm"
        r20_str = f"{o.dist_small_20_cm:5.1f}cm"
        sudut_str = f"{o.angle_deg:+5.1f}deg"
        print(
            f"{o.obj_id:<2} | {o.color_name:<5} | {o.krai_type:<18} | {o.label_status:<12} | "
            f"{jarak_str:<18} | {r35_str:<10} | {r20_str:<10} | {sudut_str:<8} | {o.confidence_desc}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi Objek & Pengukur Jarak Kamera Lomba KRAI 2027 (Kotak Besar 35x35 & Skyblock 20x20) - v9"
    )
    parser.add_argument("--simulasi", action="store_true", help="Jalankan mode simulasi")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI")
    parser.add_argument("--swap-rb", action="store_true", help="Balik kanal warna Merah dan Biru jika diperlukan")
    parser.add_argument("--panjang-lapangan", type=float, default=None, help="Panjang lapangan dalam meter (misal 1.0)")
    parser.add_argument("--lebar-lapangan", type=float, default=None, help="Lebar lapangan dalam meter (misal 1.0)")
    parser.add_argument("--jarak-kamera", type=float, default=None, help="Jarak referensi kalibrasi kamera ke objek (meter)")
    parser.add_argument(
        "--krai-mode",
        choices=["auto", "besar", "skyblock"],
        default=None,
        help="Pilih mode ukuran objek KRAI 2027: 'auto' (35x35 & 20x20), 'besar' (35x35 cm), atau 'skyblock' (20x20 cm)"
    )
    parser.add_argument("--self-test", action="store_true", help="Jalankan pengujian otomatis KRAI 2027")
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
    if args.krai_mode == "auto":
        roi_manager.krai_mode_idx = 0
    elif args.krai_mode == "besar":
        roi_manager.krai_mode_idx = 1
        roi_manager.object_width_cm = KRAI_BIG_BOX_CM
    elif args.krai_mode == "skyblock":
        roi_manager.krai_mode_idx = 2
        roi_manager.object_width_cm = KRAI_SMALL_SKYBLOCK_CM
    roi_manager._update_perspective_matrix()

    camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=args.simulasi or args.self_test)
    roi_tuner = ROISizeTrackbarWindow(roi_manager)
    hsv_tuner = HSVLightingTrackbarWindow(roi_manager)

    if args.self_test:
        ok, frame, _ = camera.read_latest(swap_rb=roi_manager.swap_rb)
        assert ok
        objs, _, _ = detect_square_objects(frame, roi_manager.hsv_ranges, roi_manager)
        print_console_report(objs, roi_manager, 155.0)
        targets = [o for o in objs if o.is_inside_roi]
        non_targets = [o for o in objs if not o.is_inside_roi]
        assert len(targets) == 1 and targets[0].color_name == "Biru"
        assert len(non_targets) == 1 and non_targets[0].color_name == "Merah"
        print("[SELF-TEST v9 KRAI 2027] SUKSES: Pengukuran Kotak Besar (35x35 cm) & Skyblock (20x20 cm) aktif!")
        camera.release()
        return

    window_name = "Raspi 3 NoIR V2 - KRAI 2027: Kotak Besar (35x35) & Skyblock (20x20) [v9]"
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
                    print_console_report(objects, roi_manager, fps_ema)
                    last_log_time = now

            if not args.headless:
                vis_frame = draw_visual_overlay(frame, objects, roi_manager, fps_ema)
                cv2.imshow(window_name, vis_frame)
                if show_masks:
                    cv2.imshow("Mask HSV Merah & Biru NoIR", cv2.bitwise_or(mask_red, mask_blue))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("o"):
                    roi_manager.cycle_krai_mode()
                elif key == ord("d"):
                    roi_manager.calibrate_distance_from_object(objects)
                elif key == ord("x"):
                    roi_manager.reset_distance_records()
                elif key == ord("k"):
                    roi_manager.auto_calibrate_blue_from_center(frame)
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
                    print(f"[INFO] Konfigurasi KRAI 2027 disimpan ke {CONFIG_FILE}")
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
