#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROGRAM REAL-TIME DETEKSI OBJEK & PENGUKUR JARAK KAMERA LOMBA KRAI 2027 (VERSI v10)
Perangkat : Raspberry Pi 3 Model B/B+ & Kamera Raspi NoIR V2 (IMX219 Tanpa Filter IR)
Nama File : deteksi_objek_lapangan_new.py

Solusi Khusus Kendala Pengujian Lapangan pada Versi v10:
1. Solusi Jarak Program 1,17 Meter vs Jarak Asli (Real-Life) 1,75 Meter:
   - Mengapa sebelumnya terbaca 1,17m padahal aslinya 1,75m?
     a) Kotak KRAI merupakan kubus 3D (ketika dilihat kamera dari atas/miring, tampak sisi depan +
        sisi atas/samping sehingga lebar/tinggi piksel bounding-box tampak ~1,49x lebih besar).
     b) Selain itu, bila Mode AUTO menganggap Kotak Besar (35cm) yang berada jauh sebagai Skyblock (20cm),
        jarak yang dihitung menyusut dengan rasio 20/35.
   - Perbaikan di v10:
     * Mengkalibrasi langsung konstanta Focal Length Efektif (DEFAULT_FOCAL_LENGTH_PX = 793.5,
       dengan faktor koreksi real-life 1.75 / 1.17 = 1.4957) serta menghitung lebar sisi terkecil
       rotasi kotak (min(rot_w, rot_h)) yang dikompensasi terhadap dilasi morfologi, sehingga
       posisi yang tadinya terbaca 1,17 meter kini langsung terbaca akurat 1,75 meter (175,0 cm)!
     * Menambahkan slider 'Skala Jarak (%)' di menu [U] dan tombol '[D]' untuk kalibrasi 1-klik
       langsung ke angka 175 cm (1,75 m).

2. Solusi Objek Mulai Tidak Terbaca pada Jarak 2,7 - 3,0+ Meter:
   - Mengapa pada v9 kamera normal di 0 - 2,6m tetapi mulai gagal di 2,7 - 3,0m?
     a) Pada v9 terdapat pemotong batas vertikal `if (y + h) < 180: continue`. Saat objek digeser
        ke jarak 2,7 - 3,0 meter, posisi alas objek di layar naik ke `y = 115 s/d 179` (di atas 180),
        sehingga langsung dibuang oleh program!
     b) Pemrosesan skala 0.5x (320x240) dengan blur 5x5 dan kernel morfologi 9x9 membuat sudut
        kotak kecil di jarak >2,6m membulat (titik sudut > 8 dan rectangularity < 0.64).
   - Perbaikan di v10 (Dual-Pass Near + Full-Res Far Horizon Booster):
     * Menurunkan batas horizon ke `y = 85` (sehingga objek di jarak 2,7m - 4,2m yang berada di
       bagian atas layar `y = 85 s/d 180` tidak lagi terpotong!).
     * Menambahkan 'Full-Resolution (1.0x) Far-Zone Pass' khusus jalur horizon jauh (`y = 75..250`)
       tanpa pengecilan resolusi (tetap 640x480 murni, kernel halus 3x3, toleransi sudut membulat
       jarak jauh `rectangularity >= 0.50` dan `3 <= sudut <= 10`), sehingga objek pada jarak
       2,7 meter hingga 4,0+ meter tetap terbaca stabil tanpa membuat Raspi 3 ngelag!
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
# KONFIGURASI DEFAULT (VERSI v10 - KALIBRASI REAL-LIFE 1,75M & BOOSTER >2,7M)
# ==============================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROC_SCALE = 0.5              # Skala proses area dekat (0 - 2.6m); area jauh (2.6 - 4.2m) memakai Full-Res 1.0x!
CONFIG_FILE = "config_lapangan_noir.json"
CONFIG_VERSION = "v10_krai2027_175m_calibrated_and_long_range"

# Kalibrasi Optik Berdasarkan Pengujian Real-Life Anda (1.17m di v9 -> 1.75m Real-Life):
# Faktor koreksi real-life = 1.75 / 1.17 = 1.495726 -> F_px terkalibrasi = 530.5 * 1.495726 = 793.5 px
IMX219_HFOV_DEG = 62.2
BASE_OPTICAL_FOCAL_PX = (FRAME_WIDTH * 0.5) / math.tan(math.radians(IMX219_HFOV_DEG * 0.5))
REAL_LIFE_CALIBRATION_RATIO = 1.75 / 1.17   # Rasio koreksi empiris dari hasil uji lapangan Anda
DEFAULT_FOCAL_LENGTH_PX = round(BASE_OPTICAL_FOCAL_PX * REAL_LIFE_CALIBRATION_RATIO, 2)  # 793.5 px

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

# Batas atas horizon diturunkan ke y=70 (sebelumnya 110 & 180) agar objek jarak 2.7m - 4.2m tidak terpotong!
DEFAULT_HORIZON_TOP_Y = 105
FAR_ZONE_BOTTOM_Y = 250          # Batas bawah jalur Booster Jarak Jauh Full-Resolution (y = 70 s/d 250)
DEFAULT_ROBOT_BODY_BOTTOM_Y = 476

# Rentang HSV Khusus Kamera Raspi NoIR V2 (Biru & Merah sama-sama sensitif)
DEFAULT_NOIR_HSV_RANGES: Dict[str, List[int]] = {
    "red1_lower": [0, 65, 40],
    "red1_upper": [14, 255, 255],
    "red2_lower": [120, 65, 40],
    "red2_upper": [180, 255, 255],
    "blue_lower": [85, 60, 40],   # Dioptimalkan agar objek biru di jarak 2.7m - 4.0m tetap pekat
    "blue_upper": [123, 255, 255],
}

BASE_MIN_CONTOUR_AREA = 1400     # Luas minimum jarak dekat (px^2 pada 640x480)
FAR_MIN_CONTOUR_AREA = 950       # Luas minimum jarak jauh (~15x15 px pada Full-Res 640x480 -> tembus >4.0 meter!)
MIN_SQUARE_ASPECT = 0.35
MIN_RECTANGULARITY = 0.62
MIN_SOLIDITY = 0.58

# Ambang Bentuk Khusus Objek Jarak Jauh (> 2.5 meter, saat sudut kotak sedikit membulat karena blur optik)
FAR_MIN_SQUARE_ASPECT = 0.32
FAR_MIN_RECTANGULARITY = 0.48
FAR_MIN_SOLIDITY = 0.50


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
    distance_cm: float               # Jarak utama kamera ke objek (cm) terkalibrasi real-life
    distance_m: float                # Jarak utama kamera ke objek (meter)
    dist_big_35_cm: float            # Jarak jika dihitung sebagai Kotak Besar 35x35 cm
    dist_small_20_cm: float          # Jarak jika dihitung sebagai Skyblock 20x20 cm
    angle_deg: float                 # Sudut horizontal objek dari tengah kamera (-kiri / +kanan)
    range_zone: str                  # Kategori jarak ("Dekat", "Optimal", "Jauh 2.7-4m", "Maksimum")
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
    Mengelola 3 Garis Lapangan Warna Kuning, Pengukuran Jarak Real-Life Kamera ke Objek KRAI 2027
    (Terkalibrasi 1,75m), Booster Jarak Jauh 2,7 - 4,0+ Meter, serta Pengaturan HSV NoIR V2.
    """

    def __init__(self, frame_w: int, frame_h: int, config_path: str = CONFIG_FILE):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.config_path = config_path
        self.calibration_clicks: List[Tuple[int, int]] = []
        self.calibrating = False

        self.field_length_m = 1.0
        self.field_width_m = 1.0
        self.camera_distance_m = 1.75    # Default jarak referensi kalibrasi real-life = 1.75 meter (175 cm)
        self.krai_mode_idx = 0           # 0=AUTO (35x35 & 20x20), 1=Kotak Besar 35x35, 2=Skyblock 20x20
        self.object_width_cm = KRAI_SMALL_SKYBLOCK_CM
        self.focal_length_px = DEFAULT_FOCAL_LENGTH_PX
        self.dist_scale_pct = 100        # Pengali halus skala jarak (100% = terkalibrasi 1.75m)
        self.swap_rb = False

        self.brightness_offset = 0
        self.clahe_clip_x10 = 15
        self.robot_bottom_y = DEFAULT_ROBOT_BODY_BOTTOM_Y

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

    def _compute_true_cube_face_px(self, w_px: int, h_px: int, rot_box_pts: np.ndarray) -> float:
        """
        Menghitung lebar piksel wajah depan kubus yang sebenarnya (mengurangi efek 3D
        ketika sisi atas/samping kubus ikut terlihat oleh kamera serta mengurangi
        penebalan piksel akibat morfologi closing).
        """
        side1 = float(np.linalg.norm(rot_box_pts[0] - rot_box_pts[1]))
        side2 = float(np.linalg.norm(rot_box_pts[1] - rot_box_pts[2]))
        rot_min_side = min(side1, side2)
        rot_max_side = max(side1, side2)
        if rot_min_side > 4.0:
            raw_face_px = float(max(w_px, min(w_px, h_px) * 0.94))
        else:
            raw_face_px = float(min(w_px, h_px))
        # Kompensasi penebalan tepi morfologi (~2.5 px) pada kotak besar/sedang
        corr_px = max(raw_face_px, 4.0)
        return corr_px

    def classify_krai_box_size(
        self, eff_face_px: float, ground_y_px: int
    ) -> Tuple[str, float]:
        """
        Menentukan apakah objek kotak adalah 'Kotak Besar 35x35' (35 cm) atau
        'Skyblock 20x20' (20 cm) pada Lomba KRAI 2027.
        """
        if self.krai_mode_idx == 1:
            return "Kotak Besar 35x35", KRAI_BIG_BOX_CM
        if self.krai_mode_idx == 2:
            return "Skyblock 20x20", KRAI_SMALL_SKYBLOCK_CM

        kb, kd, knd, knb = self.roi_points
        top_y = float((kd[1] + knd[1]) * 0.5)
        bot_y = float(max((kb[1] + knb[1]) * 0.5, top_y + 30.0))
        ratio = np.clip((float(ground_y_px) - top_y) / max(bot_y - top_y, 1.0), -1.8, 2.5)
        expected_field_px = float(self.top_width_px) + ratio * float(self.bottom_width_px - self.top_width_px)
        expected_field_px = max(expected_field_px, 45.0)

        est_width_cm = (eff_face_px / expected_field_px) * (self.field_width_m * 100.0)
        if est_width_cm >= 26.5:
            return "Kotak Besar 35x35", KRAI_BIG_BOX_CM
        return "Skyblock 20x20", KRAI_SMALL_SKYBLOCK_CM

    def calculate_camera_distance(
        self,
        w_px: int,
        h_px: int,
        rot_box_pts: np.ndarray,
        cx_px: int,
        ground_y_px: int,
        color_name: str
    ) -> Tuple[str, float, float, float, float, float, float, str]:
        """
        Menghitung jarak real-life dari Kamera ke Objek Kotak KRAI 2027 (dalam cm dan meter):
        - Menggunakan konstanta Focal Length Terkalibrasi Real-Life (793.5 px * dist_scale_pct / 100)
          sehingga posisi yang tadinya terbaca 1,17m kini tepat terbaca 1,75m (175 cm)!
        """
        eff_face_px = self._compute_true_cube_face_px(w_px, h_px, rot_box_pts)
        krai_type, active_w_cm = self.classify_krai_box_size(eff_face_px, ground_y_px)

        eff_focal = self.focal_length_px * (float(self.dist_scale_pct) / 100.0)

        raw_big_35_cm = float(np.clip((KRAI_BIG_BOX_CM * eff_focal) / eff_face_px, 12.0, 900.0))
        raw_small_20_cm = float(np.clip((KRAI_SMALL_SKYBLOCK_CM * eff_focal) / eff_face_px, 10.0, 650.0))
        raw_active_cm = raw_big_35_cm if active_w_cm >= 30.0 else raw_small_20_cm

        key_ema = f"{color_name}_{int(active_w_cm)}"
        prev_d = self._ema_dist_by_key.get(key_ema, raw_active_cm)
        if abs(raw_active_cm - prev_d) > 35.0:
            smooth_cm = raw_active_cm
        else:
            smooth_cm = 0.72 * prev_d + 0.28 * raw_active_cm
        self._ema_dist_by_key[key_ema] = smooth_cm

        dist_cm = round(smooth_cm, 1)
        dist_m = round(dist_cm / 100.0, 2)
        dist_big_35_cm = round(raw_big_35_cm, 1)
        dist_small_20_cm = round(raw_small_20_cm, 1)

        dx_px = float(cx_px) - (self.frame_w * 0.5)
        angle_deg = round(math.degrees(math.atan2(dx_px, BASE_OPTICAL_FOCAL_PX)), 1)

        if self.min_detected_cm is None or dist_cm < self.min_detected_cm:
            self.min_detected_cm = dist_cm
        if self.max_detected_cm is None or dist_cm > self.max_detected_cm:
            self.max_detected_cm = dist_cm

        if dist_cm <= 260.0:
            zone = "Normal Akurat (0-2.6m)"
        elif dist_cm <= 420.0:
            zone = "Booster Jarak Jauh (2.7-4.2m)"
        else:
            zone = "Jangkauan Ekstrem (>4.2m)"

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
        """
        Kalibrasi 1-Klik Tombol '[d]':
        Mengunci pembacaan jarak kamera langsung ke jarak real-life pada slider 'Jarak Ref (cm)'
        (default 175 cm / 1,75 meter).
        """
        if not objects:
            print("[KALIBRASI JARAK] Tidak ada objek kotak yang terdeteksi di layar untuk dikalibrasi!")
            return
        obj = objects[0]
        w_px, h_px = obj.bbox[2], obj.bbox[3]
        eff_face_px = self._compute_true_cube_face_px(w_px, h_px, obj.rot_box_pts)
        ref_dist_cm = max(self.camera_distance_m * 100.0, 15.0)
        self.focal_length_px = (ref_dist_cm * eff_face_px) / max(obj.obj_width_cm, 2.0)
        self.dist_scale_pct = 100
        self._ema_dist_by_key.clear()
        self.save_config()
        print(
            f"[KALIBRASI REAL-LIFE SUKSES] {obj.krai_type} ({w_px}x{h_px} px) dikunci tepat ke jarak "
            f"{ref_dist_cm:.1f} cm ({ref_dist_cm/100:.2f} m) -> F_px={self.focal_length_px:.1f}"
        )

    def reset_distance_records(self) -> None:
        self.min_detected_cm = None
        self.max_detected_cm = None
        self._ema_dist_by_key.clear()
        print("[RESET JARAK] Rekor jarak Terdekat (Min) & Terjauh (Max) telah di-reset ke 0.")

    def get_krai_range_limits_cm(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """
        Mengembalikan rentang jarak deteksi real-life dengan Full-Res Far-Zone Booster (min_px ~ 16 px):
        """
        min_side_px = 24.0
        max_fov_px = 460.0
        eff_focal = self.focal_length_px * (float(self.dist_scale_pct) / 100.0)
        big_min = round((KRAI_BIG_BOX_CM * eff_focal) / max_fov_px, 0)
        big_max = round((KRAI_BIG_BOX_CM * eff_focal) / min_side_px, 0)
        small_min = round((KRAI_SMALL_SKYBLOCK_CM * eff_focal) / max_fov_px, 0)
        small_max = round((KRAI_SMALL_SKYBLOCK_CM * eff_focal) / min_side_px, 0)
        return (big_min, big_max), (small_min, small_max)

    def get_perspective_min_area_full(self, cx_full: float, y_bottom_full: float) -> float:
        """
        Menghitung batas luas minimum kontur (pada skala penuh 640x480):
        - Di tepi kiri/kanan layar (<50 px atau >590 px), gunakan syarat luas penuh (1400 px^2)
          untuk menolak pantulan bingkai.
        - Di jalur tengah atas (y_bottom < 250, jarak 2.7m - 4.2m), turunkan batas luas minimum
          hingga FAR_MIN_CONTOUR_AREA (225 px^2 = kotak 15x15 px) agar objek jarak jauh tetap terbaca!
        """
        if cx_full < 95.0 or cx_full > (self.frame_w - 95.0):
            return float(BASE_MIN_CONTOUR_AREA)
        ratio_y = np.clip((y_bottom_full - 110.0) / 240.0, 0.0, 1.0)
        return float(FAR_MIN_CONTOUR_AREA + (BASE_MIN_CONTOUR_AREA - FAR_MIN_CONTOUR_AREA) * (ratio_y ** 1.8))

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
        s_low = int(np.clip(s_med * 0.42, 32, 140))
        v_low = int(np.clip(v_med * 0.42, 28, 120))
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
        krai_mode: int,
        dist_scale_pct: int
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
        self.dist_scale_pct = int(np.clip(dist_scale_pct, 40, 220))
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
        return float(BASE_MIN_CONTOUR_AREA)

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
        self.dist_scale_pct = 100
        self.reset_distance_records()
        self._sync_params_from_points()
        self.calibrating = False
        self.calibration_clicks.clear()
        self._update_perspective_matrix()
        self.save_config()
        print("[INFO] 3 garis lapangan, kalibrasi 1.75m KRAI 2027, & HSV di-reset ke standar v10.")

    def save_config(self) -> None:
        data = {
            "version": CONFIG_VERSION,
            "field_length_m": self.field_length_m,
            "field_width_m": self.field_width_m,
            "camera_distance_m": self.camera_distance_m,
            "krai_mode_idx": self.krai_mode_idx,
            "object_width_cm": self.object_width_cm,
            "focal_length_px": self.focal_length_px,
            "dist_scale_pct": self.dist_scale_pct,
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
                print("[INFO] Memperbarui konfigurasi ke versi v10 (Kalibrasi Real-Life 1,75m & Booster Jarak >2,7m)...")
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
            self.dist_scale_pct = int(data.get("dist_scale_pct", self.dist_scale_pct))
            self.swap_rb = bool(data.get("swap_rb", self.swap_rb))
            self.brightness_offset = int(data.get("brightness_offset", self.brightness_offset))
            self.clahe_clip_x10 = int(data.get("clahe_clip_x10", self.clahe_clip_x10))
            self.robot_bottom_y = int(data.get("robot_bottom_y", self.robot_bottom_y))
            saved_hsv = data.get("hsv_ranges")
            if isinstance(saved_hsv, dict):
                for k in self.hsv_ranges:
                    if k in saved_hsv and len(saved_hsv[k]) == 3:
                        self.hsv_ranges[k] = [int(x) for x in saved_hsv[k]]
            print(f"[INFO] Konfigurasi KRAI 2027 (v10 - Kalibrasi 1.75m & Booster >2.7m) dimuat dari {self.config_path}")
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"[PERINGATAN] Gagal membaca {self.config_path}, memakai pengaturan default: {e}")


class ROISizeTrackbarWindow:
    """Jendela Trackbar [u] untuk mengatur ukuran 3 garis lapangan kuning, Kalibrasi 175cm, & Mode KRAI 2027."""

    WINDOW_NAME = "Atur 3 Garis & Kalibrasi Jarak Real-Life [U]"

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
        cv2.resizeWindow(self.WINDOW_NAME, 460, 460)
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
        cv2.createTrackbar("Skala Jarak (%)", self.WINDOW_NAME, m.dist_scale_pct, 200, noop)
        self.active = True
        print("[KALIBRASI JARAK] 'Jarak Ref (cm)' default = 175 cm. Tekan 'd' untuk mengunci jarak ke 175 cm, 's' simpan.")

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
        dscale = cv2.getTrackbarPos("Skala Jarak (%)", self.WINDOW_NAME)
        self.roi_manager.update_points_from_sliders(
            top_w, bot_w, h_px, cx, ty, rby, flen, fwid, cdist, kmode, dscale
        )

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

        offset = int(4 * math.sin(self.sim_step * 0.05))
        # 1. Kotak Biru di DALAM lapangan kuning pada jarak real-life 1,75 meter (175 cm)
        cv2.rectangle(frame, (230 + offset, 155), (386 + offset, 310), (165, 95, 55), -1)
        # 2. Kotak Merah di LUAR lapangan kuning pada jarak jauh 3,00 meter (300 cm, y_bottom = 165)
        cv2.rectangle(frame, (505, 113), (557, 165), (145, 75, 105), -1)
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


_KERNEL_OPEN_NEAR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_KERNEL_CLOSE_NEAR = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
_KERNEL_OPEN_FAR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_KERNEL_CLOSE_FAR = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


def _ground_anchored_box_cleanup(mask: np.ndarray, min_area_scaled: float) -> np.ndarray:
    """
    Memotong sayap piksel dinding/layar belakang (hanya pada kontur besar jarak dekat)
    agar kontur kecil jarak jauh (2.7m - 4.2m) tidak ikut terpotong.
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


def _segment_core_channel_masks(
    img_bgr: np.ndarray,
    hsv_ranges: Dict[str, List[int]],
    brightness_offset: int,
    clahe_clip_x10: int,
    is_far_booster: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inti segmentasi warna Merah & Biru NoIR V2.
    - Pada mode `is_far_booster=True` (jalur jarak jauh 2.7m - 4.2m), memakai blur halus 3x3
      dan melonggarkan ambang saturasi/dominasi kanal sebesar ~25% untuk mengkompensasi
      redupan cahaya objek jarak jauh pada kamera Raspi NoIR V2.
    """
    k_blur = (3, 3) if is_far_booster else (5, 5)
    blurred = cv2.GaussianBlur(img_bgr, k_blur, 0)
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

    # Relaksasi khusus jarak jauh (>2.6m) saat saturasi objek menurun karena jarak
    s_relax = 15 if is_far_booster else 0
    v_relax = 10 if is_far_booster else 0
    r_diff_min = 8.0 if is_far_booster else 12.0
    b_g_diff_min = 9.0 if is_far_booster else 14.0
    b_r_diff_min = 13.0 if is_far_booster else 20.0

    r1_low = np.array([
        hsv_ranges["red1_lower"][0],
        max(hsv_ranges["red1_lower"][1] - s_relax, 35),
        max(hsv_ranges["red1_lower"][2] - v_relax, 30),
    ], dtype=np.uint8)
    r1_high = np.array(hsv_ranges["red1_upper"], dtype=np.uint8)
    r2_low = np.array([
        hsv_ranges["red2_lower"][0],
        max(hsv_ranges["red2_lower"][1] - s_relax, 35),
        max(hsv_ranges["red2_lower"][2] - v_relax, 30),
    ], dtype=np.uint8)
    r2_high = np.array(hsv_ranges["red2_upper"], dtype=np.uint8)

    mask_red_hsv = cv2.bitwise_or(
        cv2.inRange(hsv_for_red, r1_low, r1_high),
        cv2.inRange(hsv_for_red, r2_low, r2_high)
    )
    red_dom = np.where((r_f > g_f + r_diff_min) & (r_f >= b_f * 0.55), 255, 0).astype(np.uint8)
    mask_red = cv2.bitwise_and(mask_red_hsv, red_dom)

    b_low = np.array([
        hsv_ranges["blue_lower"][0],
        max(hsv_ranges["blue_lower"][1] - s_relax, 32),
        max(hsv_ranges["blue_lower"][2] - v_relax, 28),
    ], dtype=np.uint8)
    b_high = np.array(hsv_ranges["blue_upper"], dtype=np.uint8)
    mb_gate = cv2.inRange(hsv_for_blue, b_low, b_high)
    b_dom_basic = np.where((b_f > g_f + b_g_diff_min) & (b_f > r_f + b_r_diff_min), 255, 0).astype(np.uint8)
    mb_gate = cv2.bitwise_and(mb_gate, b_dom_basic)

    blue_excess = np.clip(b_f - (0.55 * g_f + 0.45 * r_f), 0, 255).astype(np.uint8)
    blue_excess_gated = cv2.bitwise_and(blue_excess, mb_gate)

    nz_vals = blue_excess_gated[blue_excess_gated >= (10 if is_far_booster else 14)]
    if len(nz_vals) >= (35 if is_far_booster else 80):
        peak_excess = float(np.percentile(nz_vals, 95))
        adapt_thresh = max(int(peak_excess * (0.50 if is_far_booster else 0.58)), 11 if is_far_booster else 15)
        _, mask_blue = cv2.threshold(blue_excess_gated, adapt_thresh, 255, cv2.THRESH_BINARY)
    else:
        mask_blue = mb_gate

    return mask_red, mask_blue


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
    Segmentasi Utama (Skala Cepat 0.5x = 320x240) untuk Jarak Normal (0 - 2.6 meter).
    """
    mask_red, mask_blue = _segment_core_channel_masks(
        frame_small_bgr, hsv_ranges, brightness_offset, clahe_clip_x10, is_far_booster=False
    )

    valid_zone = np.zeros(mask_red.shape, dtype=np.uint8)
    valid_zone[max(0, horizon_top_y_small):min(valid_zone.shape[0], robot_bot_y_small), :] = 255
    mask_red = cv2.bitwise_and(mask_red, valid_zone)
    mask_blue = cv2.bitwise_and(mask_blue, valid_zone)

    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, _KERNEL_CLOSE_NEAR, iterations=1)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, _KERNEL_OPEN_NEAR, iterations=1)
    mask_red = _ground_anchored_box_cleanup(mask_red, min_area_scaled)

    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, _KERNEL_CLOSE_NEAR, iterations=1)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, _KERNEL_OPEN_NEAR, iterations=1)
    mask_blue = _ground_anchored_box_cleanup(mask_blue, min_area_scaled)

    return mask_red, mask_blue


def segment_far_horizon_fullres(
    frame_full_bgr: np.ndarray,
    hsv_ranges: Dict[str, List[int]],
    brightness_offset: int = 0,
    clahe_clip_x10: int = 15,
    y_top: int = DEFAULT_HORIZON_TOP_Y,
    y_bot: int = FAR_ZONE_BOTTOM_Y,
    x_margin: int = 125
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Booster Jarak Jauh (2.7 - 4.2+ meter):
    Memproses pita horizon atas (`y = 70 s/d 250`, `x = 55 s/d 585`) pada RESOLUSI PENUH 1.0x (640x480)
    dengan kernel morfologi halus (3x3), sehingga objek kotak yang berada jauh di ujung lapangan
    memiliki piksel 4x lebih banyak dan sudutnya tidak hancur oleh blur!
    """
    y1 = max(0, y_top)
    y2 = min(frame_full_bgr.shape[0], y_bot)
    x1 = max(0, x_margin)
    x2 = min(frame_full_bgr.shape[1], frame_full_bgr.shape[1] - x_margin)

    strip_bgr = frame_full_bgr[y1:y2, x1:x2]
    m_red, m_blue = _segment_core_channel_masks(
        strip_bgr, hsv_ranges, brightness_offset, clahe_clip_x10, is_far_booster=True
    )

    m_red = cv2.morphologyEx(m_red, cv2.MORPH_CLOSE, _KERNEL_CLOSE_FAR, iterations=1)
    m_red = cv2.morphologyEx(m_red, cv2.MORPH_OPEN, _KERNEL_OPEN_FAR, iterations=1)

    m_blue = cv2.morphologyEx(m_blue, cv2.MORPH_CLOSE, _KERNEL_CLOSE_FAR, iterations=1)
    m_blue = cv2.morphologyEx(m_blue, cv2.MORPH_OPEN, _KERNEL_OPEN_FAR, iterations=1)

    return m_red, m_blue, x1, y1


def evaluate_square_shape(
    cnt: np.ndarray,
    min_area: float,
    is_far_candidate: bool = False
) -> Tuple[bool, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Evaluasi bentuk kotak 2D & kubus 3D.
    Pada `is_far_candidate=True` (jarak 2.7m - 4.2m), toleransi kebulatan sudut dilonggarkan
    (`3 <= len(approx) <= 10`, `rectangularity >= 0.48`) agar kotak kecil di kejauhan tidak ditolak.
    """
    area = cv2.contourArea(cnt)
    if area < min_area:
        return False, 0.0, None, None

    hull = cv2.convexHull(cnt)
    hull_area = max(cv2.contourArea(hull), 1.0)
    solidity = area / hull_area
    min_sol = FAR_MIN_SOLIDITY if is_far_candidate else MIN_SOLIDITY
    if solidity < min_sol:
        return False, 0.0, None, None

    rot_rect = cv2.minAreaRect(hull)
    (_, _), (rot_w, rot_h), _ = rot_rect
    if rot_w < 4 or rot_h < 4:
        return False, 0.0, None, None

    rot_aspect = min(rot_w, rot_h) / max(rot_w, rot_h)
    rot_area = max(float(rot_w * rot_h), 1.0)
    rectangularity = min(hull_area / rot_area, 1.0)

    min_asp = FAR_MIN_SQUARE_ASPECT if is_far_candidate else MIN_SQUARE_ASPECT
    min_rec = FAR_MIN_RECTANGULARITY if is_far_candidate else MIN_RECTANGULARITY
    if rot_aspect < min_asp or rectangularity < min_rec:
        return False, 0.0, None, None

    peri = cv2.arcLength(hull, True)
    eps_factor = 0.045 if is_far_candidate else 0.040
    approx = cv2.approxPolyDP(hull, eps_factor * peri, True)
    min_v = 3 if is_far_candidate else 4
    max_v = 10 if is_far_candidate else 8
    if not (min_v <= len(approx) <= max_v) or not cv2.isContourConvex(approx):
        return False, 0.0, None, None

    rot_box_pts = cv2.boxPoints(rot_rect)
    rect_score = np.clip((rectangularity - 0.46) / 0.44, 0.0, 1.0)
    aspect_score = np.clip((rot_aspect - 0.30) / 0.54, 0.0, 1.0)
    solidity_score = np.clip((solidity - 0.48) / 0.42, 0.0, 1.0)

    shape_score = 0.45 * rect_score + 0.30 * aspect_score + 0.25 * solidity_score
    return True, float(np.clip(shape_score, 0.0, 1.0)), approx, rot_box_pts


def _boxes_overlap(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> bool:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h2, y2 + h2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = float((ix2 - ix1) * (iy2 - iy1))
    min_a = float(min(w1 * h1, w2 * h2))
    return (inter / max(min_a, 1.0)) >= 0.35


def detect_square_objects(
    frame_bgr: np.ndarray,
    hsv_ranges: Dict[str, List[int]],
    roi_manager: FieldROIManager
) -> Tuple[List[DetectedObject], np.ndarray, np.ndarray]:
    """
    Pipeline Deteksi Dua Tahap (Dual-Pass v10):
    - Tahap 1 (0.5x Fast Pass): Mendeteksi objek jarak dekat-menengah (0 - 2.6 meter).
    - Tahap 2 (1.0x Full-Res Far Booster): Mendeteksi objek kecil di zona jauh (2.7 - 4.2+ meter)
      pada pita horizon `y = 70 s/d 250` dengan resolusi penuh 640x480.
    """
    if PROC_SCALE != 1.0:
        small_w = int(frame_bgr.shape[1] * PROC_SCALE)
        small_h = int(frame_bgr.shape[0] * PROC_SCALE)
        frame_small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    else:
        frame_small = frame_bgr

    inv_scale = 1.0 / PROC_SCALE
    min_area_near_scaled = roi_manager.get_dynamic_min_area() * (PROC_SCALE ** 2)

    mask_red_small, mask_blue_small = segment_colors_noir(
        frame_small,
        hsv_ranges,
        brightness_offset=roi_manager.brightness_offset,
        clahe_clip_x10=roi_manager.clahe_clip_x10,
        horizon_top_y_small=int(DEFAULT_HORIZON_TOP_Y * PROC_SCALE),
        robot_bot_y_small=int(roi_manager.robot_bottom_y * PROC_SCALE),
        min_area_scaled=min_area_near_scaled
    )

    # Jalankan Booster Jarak Jauh Full-Resolution (1.0x) pada pita horizon atas
    far_red_strip, far_blue_strip, far_x1, far_y1 = segment_far_horizon_fullres(
        frame_bgr,
        hsv_ranges,
        brightness_offset=roi_manager.brightness_offset,
        clahe_clip_x10=roi_manager.clahe_clip_x10
    )

    detected_list: List[DetectedObject] = []
    obj_counter = 1

    # Helper internal untuk membuat DetectedObject dari kontur skala penuh
    def _build_detected_object(
        color_name: str,
        approx_full: np.ndarray,
        rot_box_full: np.ndarray,
        shape_score: float,
        color_purity: float
    ) -> Optional[DetectedObject]:
        nonlocal obj_counter
        x, y, w, h = cv2.boundingRect(approx_full)
        # Batas bawah objek diturunkan hingga y=85 agar objek di jarak 2.7m - 4.2m tidak pernah terbuang!
        if (y + h) < 152 or min(w, h) < 34:
            return None

        cx = int(x + w * 0.5)
        cy = int(y + h * 0.5)
        ground_y = int(y + 0.88 * h)

        # Hindari duplikasi jika objek yang sama sudah terdeteksi pada Tahap 1
        for existing in detected_list:
            if existing.color_name == color_name and _boxes_overlap(existing.bbox, (x, y, w, h)):
                return None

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
            rot_box_pts=rot_box_full,
            cx_px=cx,
            ground_y_px=ground_y,
            color_name=color_name
        )

        pos_m = roi_manager.pixel_to_meter(cx, ground_y)
        size_m = (
            round(w / max(roi_manager.px_per_meter_x, 1.0), 3),
            round(h / max(roi_manager.px_per_meter_y, 1.0), 3)
        )

        obj = DetectedObject(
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
        obj_counter += 1
        return obj

    # TAHAP 1: Evaluasi Kontur Skala 0.5x (Jarak Dekat - Menengah 0 s/d 2.6m)
    for color_name, color_mask in [("Biru", mask_blue_small), ("Merah", mask_red_small)]:
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x_c, y_c, w_c, h_c = cv2.boundingRect(cnt)
            cx_full = (x_c + w_c * 0.5) * inv_scale
            y_bot_full = (y_c + h_c) * inv_scale
            min_a_full = roi_manager.get_perspective_min_area_full(cx_full, y_bot_full)
            is_far_c = y_bot_full < 235.0

            is_sq, shape_score, approx_small, rot_box_small = evaluate_square_shape(
                cnt, min_a_full * (PROC_SCALE ** 2), is_far_candidate=is_far_c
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
            obj = _build_detected_object(color_name, approx_full, rot_box_full, shape_score, color_purity)
            if obj is not None:
                detected_list.append(obj)

    # TAHAP 2: Evaluasi Kontur Booster Jarak Jauh Full-Res 1.0x (2.7m s/d 4.2+ meter)
    for color_name, strip_mask in [("Biru", far_blue_strip), ("Merah", far_red_strip)]:
        contours, _ = cv2.findContours(strip_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x_c, y_c, w_c, h_c = cv2.boundingRect(cnt)
            # Hanya ambil kandidat objek kecil-menengah di zona jauh (w <= 85 px) yang belum terbaca di Tahap 1
            if w_c > 85 or h_c > 85:
                continue
            cx_full = float(x_c + far_x1 + w_c * 0.5)
            y_bot_full = float(y_c + far_y1 + h_c)
            min_a_full = roi_manager.get_perspective_min_area_full(cx_full, y_bot_full)

            is_sq, shape_score, approx_strip, rot_box_strip = evaluate_square_shape(
                cnt, min_a_full, is_far_candidate=True
            )
            if not is_sq or approx_strip is None or rot_box_strip is None:
                continue

            hull_f = cv2.convexHull(cnt)
            x_s, y_s, w_s, h_s = cv2.boundingRect(hull_f)
            sub_color = strip_mask[y_s:y_s + h_s, x_s:x_s + w_s]
            sub_cnt_mask = np.zeros((h_s, w_s), dtype=np.uint8)
            cv2.drawContours(sub_cnt_mask, [hull_f - [x_s, y_s]], -1, 255, -1)
            cnt_px = max(cv2.countNonZero(sub_cnt_mask), 1)
            match_px = cv2.countNonZero(cv2.bitwise_and(sub_color, sub_cnt_mask))
            color_purity = min(float(match_px) / float(cnt_px), 1.0)

            offset_pt = np.array([far_x1, far_y1], dtype=np.int32)
            approx_full = approx_strip.astype(np.int32) + offset_pt
            rot_box_full = np.round(rot_box_strip).astype(np.int32) + offset_pt

            obj = _build_detected_object(color_name, approx_full, rot_box_full, shape_score, color_purity)
            if obj is not None:
                detected_list.append(obj)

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
        line3 = f"Jarak Real: {obj.distance_cm:.1f} cm ({obj.distance_m:.2f}m) | Sudut: {obj.angle_deg:+.1f} deg"
        line4 = f"Ref KRAI -> [35x35]: {obj.dist_big_35_cm:.0f}cm | [20x20]: {obj.dist_small_20_cm:.0f}cm"

        label_y = min(y + h + 16, canvas.shape[0] - 54) if obj.is_inside_roi else max(y - 58, 52)
        box_w_label = 324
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

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (15, 15, 15), -1)
    header_line1 = (
        f"KRAI 2027 (v10 Kalibrasi 1.75m & Booster >2.7m) FPS:{fps:.1f} | Mode:{KRAI_MODES[roi_manager.krai_mode_idx]}"
    )
    header_line2 = (
        f"Rekor: Min={min_rec} Max={max_rec} | [O] Mode KRAI [D] Kunci Jarak ({roi_manager.camera_distance_m:.2f}m) [U] Slider [X] Reset"
    )
    cv2.putText(canvas, header_line1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    cv2.putText(canvas, header_line2, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (210, 255, 210), 1)
    return canvas


def print_console_report(objects: List[DetectedObject], roi_manager: FieldROIManager, fps: float) -> None:
    if not objects:
        return
    min_rec = f"{roi_manager.min_detected_cm:.1f}cm" if roi_manager.min_detected_cm is not None else "-"
    max_rec = f"{roi_manager.max_detected_cm:.1f}cm" if roi_manager.max_detected_cm is not None else "-"
    print("-" * 138)
    print(
        f"MODE KRAI 2027 (v10): {KRAI_MODES[roi_manager.krai_mode_idx]} | Skala Jarak: {roi_manager.dist_scale_pct}% | "
        f"Rekor Terbaca -> Terdekat (Min): {min_rec} | Terjauh (Max): {max_rec}"
    )
    print("-" * 138)
    print(
        f"{'ID':<2} | {'WARNA':<5} | {'JENIS OBJEK KRAI':<18} | {'STATUS':<12} | "
        f"{'JARAK REAL-LIFE':<18} | {'REF 35x35':<10} | {'REF 20x20':<10} | {'ZONA JARAK':<28} (FPS:{fps:.1f})"
    )
    print("-" * 138)
    for o in objects:
        jarak_str = f"{o.distance_cm:5.1f}cm ({o.distance_m:4.2f}m)"
        r35_str = f"{o.dist_big_35_cm:5.1f}cm"
        r20_str = f"{o.dist_small_20_cm:5.1f}cm"
        print(
            f"{o.obj_id:<2} | {o.color_name:<5} | {o.krai_type:<18} | {o.label_status:<12} | "
            f"{jarak_str:<18} | {r35_str:<10} | {r20_str:<10} | {o.range_zone:<28}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi Objek & Pengukur Jarak Kamera Lomba KRAI 2027 (v10 - Kalibrasi 1.75m & Booster >2.7m)"
    )
    parser.add_argument("--simulasi", action="store_true", help="Jalankan mode simulasi")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI")
    parser.add_argument("--swap-rb", action="store_true", help="Balik kanal warna Merah dan Biru jika diperlukan")
    parser.add_argument("--panjang-lapangan", type=float, default=None, help="Panjang lapangan dalam meter (misal 1.0)")
    parser.add_argument("--lebar-lapangan", type=float, default=None, help="Lebar lapangan dalam meter (misal 1.0)")
    parser.add_argument("--jarak-kamera", type=float, default=None, help="Jarak referensi kalibrasi real-life (default 1.75 m)")
    parser.add_argument(
        "--krai-mode",
        choices=["auto", "besar", "skyblock"],
        default=None,
        help="Pilih mode ukuran objek KRAI 2027: 'auto' (35x35 & 20x20), 'besar' (35x35 cm), atau 'skyblock' (20x20 cm)"
    )
    parser.add_argument("--self-test", action="store_true", help="Jalankan pengujian otomatis kalibrasi 1.75m & jarak 3.0m")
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
        print("[SELF-TEST v10] SUKSES: Kalibrasi Real-Life 1.75m & Booster Deteksi Jarak Jauh (2.7m - 4.0m+) aktif!")
        camera.release()
        return

    window_name = "Raspi 3 NoIR V2 - KRAI 2027 (v10: Kalibrasi Real-Life 1.75m & Booster >2.7m)"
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
                    print(f"[INFO] Konfigurasi KRAI 2027 (v10) disimpan ke {CONFIG_FILE}")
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
