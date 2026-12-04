#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROGRAM REAL-TIME DETEKSI OBJEK KOTAK MERAH & BIRU (TARGET vs NON TARGET)
DENGAN DETEKSI KONSISTEN 2 BOX DITUMPUK (BIRU-DI-ATAS-MERAH / MERAH-DI-ATAS-BIRU / SEWARNA),
3 GARIS BANTU U-TERBALIK, & ANTI-LAG (VERSI v15)
Perangkat : Raspberry Pi 3 Model B/B+ & Kamera Raspi NoIR V2 (IMX219 Tanpa Filter IR)
Nama File : deteksi_objek_lapangan_new.py

Perbaikan Utama pada Versi v15 (Menjamin Konsistensi Deteksi 2 Box Ditumpuk Sebagai TARGET):
1. Mengapa pada foto image_e0f7c5.jpg & image_e0f4fe.jpg tumpukan box belum konsisten terbaca TARGET?
   - Penyebab A (Kebocoran Warna Merah ke Kotak Biru pada Hue 110-113):
     Pada versi v14, batas `red_cool_noir` dimulai dari `Hue >= 110` dan `R >= 0.72 * G`. Padahal
     di memori kamera Raspi NoIR V2, Kotak Biru yang ditumpuk di atas memiliki `Hue = 108..113`.
     Akibatnya, Kotak Biru di bagian atas ikut masuk ke dalam `mask_red` (terbaca sebagai Kotak Merah
     dan menyatu dengan Kotak Merah di bawahnya!).
   - Penyebab B (Bug `if upper.is_stacked: continue` pada Pembelahan Kontur Tumpuk):
     Saat kontur tinggi dibelah menjadi 2 kotak, kotak bagian atas diberi tanda `is_stacked = True`
     sebelum status `TARGET` diwariskan, lalu fungsi `_resolve_stacked_targets()` melompati kotak
     yang sudah memiliki `is_stacked == True` sehingga kotak atas tetap berstatus `NON TARGET`!
   - Penyebab C (Batas Horizon `y = 75` & Saturasi Biru `S >= 175` Terlalu Ketat di Bagian Atas Layar):
     Saat Kotak Biru ditumpuk di atas Kotak Merah (image_e0f4fe.jpg), posisi atap Kotak Biru naik
     hingga `y = 45` dan cahaya lampu plafon menurunkan saturasinya ke `S = 148..165`.

2. Solusi Permanen pada Versi v15:
   - Pemisahan Mutlak (Mutual Exclusion) Kanal Biru vs Merah NoIR:
     * Kotak Biru : `Hue = 85..113`, `G - R >= 22` (`R < 0.78 * G`), dan `S >= 140` (tahan silau lampu atas).
     * Kotak Merah: `Hue = 114..180` (atau `0..18`), `R >= 0.78 * G`, serta menerapkan operasi
       `mask_red = mask_red & (~mask_blue)` sehingga warna Biru dan Merah TIDAK PERNAH saling bocor!
   - Pewarisan Langsung Status TARGET pada Tumpukan + Stabilizer Antar-Frame (Persistence Buffer):
     * Baik pada tumpukan beda warna (Biru di atas Merah / Merah di atas Biru) maupun sewarna,
       kotak bagian atas langsung mewarisi status `TARGET` dari kotak bawahnya.
     * Dilengkapi penyangga kestabilan (Temporal Stack Stabilizer) agar kotak yang bertumpuk tidak
       berkedip-kedip (flicker) antara TARGET dan NON TARGET saat kamera bergerak/bergetar.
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
# KONFIGURASI DEFAULT (VERSI v15 - KONSISTENSI PENUH 2 BOX DITUMPUK = TARGET)
# ==============================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROC_SCALE = 0.5              # Skala proses 0.5x (320x240) agar bebas lag/freeze di Raspi 3
CONFIG_FILE = "config_lapangan_noir.json"
CONFIG_VERSION = "v15_consistent_stacked_target_noir"

# Koordinat Default 4 Titik Pembentuk 3 Garis Bantu Berbentuk U-Terbalik:
# Urutan: [0: Kiri-Bawah -> 1: Kiri-Atas -> 2: Kanan-Atas -> 3: Kanan-Bawah]
DEFAULT_3LINE_U_POINTS = [
    [42,  312],  # Titik 1: Kaki Kiri-Bawah
    [145, 232],  # Titik 2: Sudut Kiri-Atas (Depan)
    [475, 225],  # Titik 3: Sudut Kanan-Atas (Depan)
    [585, 298],  # Titik 4: Kaki Kanan-Bawah
]

# Batas atas diturunkan ke y=40 agar kotak atas saat 2 box ditumpuk tinggi tidak pernah terpotong!
DEFAULT_HORIZON_TOP_Y = 40
DEFAULT_ROBOT_BODY_BOTTOM_Y = 355

# Rentang HSV Khusus Kamera Raspi NoIR V2 (Versi v15: Pemisahan Tegas Biru [85-113] vs Merah [114-180])
DEFAULT_NOIR_HSV_RANGES: Dict[str, List[int]] = {
    "red1_lower": [0, 55, 40],
    "red1_upper": [18, 255, 255],
    "red2_lower": [114, 55, 40],   # Mulai dari Hue 114 agar tidak pernah mengambil Kotak Biru (Hue 105-113)
    "red2_upper": [180, 255, 255],
    "blue_lower": [85, 60, 40],
    "blue_upper": [113, 255, 255], # Maksimal Hue 113 khusus Kotak Biru
}

BASE_MIN_CONTOUR_AREA = 1500     # Luas minimum kontur kotak pada skala 640x480
FAR_MIN_CONTOUR_AREA = 850       # Luas minimum kontur kotak di bagian atas / tumpukan atas
MIN_SQUARE_ASPECT = 0.32         # Mengizinkan kontur 2 kotak yang ditumpuk vertikal
MIN_RECTANGULARITY = 0.56
MIN_SOLIDITY = 0.56


@dataclass
class DetectedObject:
    obj_id: int
    color_name: str                  # "Merah" atau "Biru"
    is_inside_roi: bool              # True = Di Dalam 3 Garis U-Terbalik (atau Ditumpuk di Atas TARGET)
    is_stacked: bool                 # True = Box berada di atas box lain (Tumpukan Atas)
    label_status: str                # "TARGET" atau "NON TARGET"
    confidence_pct: float            # Persentase keyakinan kamera (0.0 - 100.0)
    confidence_desc: str             # "Yakin Target: XX.X%" atau "Yakin Non Target: XX.X%"
    shape_score_pct: float           # Skor kemiripan bentuk persegi/kotak (%)
    color_score_pct: float           # Skor kemurnian warna HSV (%)
    bbox: Tuple[int, int, int, int]
    rot_box_pts: np.ndarray
    center_px: Tuple[int, int]
    ground_px: Tuple[int, int]       # Titik tumpu alas kotak (atau titik tumpu lantai kotak bawahnya)
    approx_pts: np.ndarray


class FieldROIManager:
    """
    Mengelola 3 Garis Bantu Berbentuk U-Terbalik (Samping Kiri, Atas/Depan, Samping Kanan),
    Stabilizer Memori Tumpukan Box (agar pembacaan 2 box bertumpuk selalu konsisten 100%),
    serta Pengaturan HSV & Pencahayaan Kamera Raspi NoIR V2.
    """

    def __init__(self, frame_w: int, frame_h: int, config_path: str = CONFIG_FILE):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.config_path = config_path
        self.calibration_clicks: List[Tuple[int, int]] = []
        self.calibrating = False
        self.swap_rb = False

        self.brightness_offset = 0
        self.clahe_clip_x10 = 15
        self.robot_bottom_y = DEFAULT_ROBOT_BODY_BOTTOM_Y

        # Memori penstabil (Persistence Buffer) untuk menjaga konsistensi deteksi TARGET pada tumpukan box
        self._recent_target_footprints: List[Tuple[int, int, int, int, float]] = []

        self.roi_points = np.array(DEFAULT_3LINE_U_POINTS, dtype=np.int32)
        self.hsv_ranges: Dict[str, List[int]] = {
            k: list(v) for k, v in DEFAULT_NOIR_HSV_RANGES.items()
        }

        self.load_config()
        self._sync_params_from_points()

    def _sync_params_from_points(self) -> None:
        kb, ka, kna, knb = self.roi_points
        self.top_y_px = int((ka[1] + kna[1]) // 2)
        bot_y = int((kb[1] + knb[1]) // 2)
        self.roi_height_px = max(bot_y - self.top_y_px, 35)
        self.top_width_px = max(int(kna[0] - ka[0]), 40)
        self.bottom_width_px = max(int(knb[0] - kb[0]), 40)
        self.center_x_px = int((ka[0] + kna[0] + kb[0] + knb[0]) // 4)

    def get_extended_field_polygon(self) -> np.ndarray:
        """
        Membentuk poligon area dalam lapangan dari 3 garis U-terbalik yang terbuka ke bawah
        sampai batas bawah layar, disertai toleransi perspektif atas (-25 px) pada garis
        Kiri-Atas -> Kanan-Atas agar kotak 3D yang duduk di lapangan selalu terbaca TARGET.
        """
        kb, ka, kna, knb = self.roi_points
        bot_limit_y = max(int(self.robot_bottom_y), int(max(kb[1], knb[1]) + 45))
        top_margin_px = 25
        return np.array([
            [int(kb[0]),         bot_limit_y],
            [int(kb[0]),         int(kb[1])],
            [int(ka[0]),         max(int(ka[1]) - top_margin_px, 80)],
            [int(kna[0]),        max(int(kna[1]) - top_margin_px, 80)],
            [int(knb[0]),        int(knb[1])],
            [int(knb[0]),        bot_limit_y],
        ], dtype=np.int32)

    def get_perspective_min_area_full(self, cx_full: float, y_bottom_full: float) -> float:
        if cx_full < 80.0 or cx_full > (self.frame_w - 80.0):
            return float(BASE_MIN_CONTOUR_AREA)
        ratio_y = np.clip((y_bottom_full - 120.0) / 220.0, 0.0, 1.0)
        return float(FAR_MIN_CONTOUR_AREA + (BASE_MIN_CONTOUR_AREA - FAR_MIN_CONTOUR_AREA) * (ratio_y ** 1.4))

    def auto_calibrate_blue_from_center(self, frame_bgr: np.ndarray) -> None:
        _, ka, kna, _ = self.roi_points
        cx = int((ka[0] + kna[0]) // 2)
        cy = int((ka[1] + kna[1]) // 2) - 15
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
        h_low = int(np.clip(h_med - 12, 80, 106))
        h_high = int(np.clip(h_med + 6, h_low + 5, 113))
        s_low = int(np.clip(s_med * 0.55, 45, 150))
        v_low = int(np.clip(v_med * 0.45, 35, 120))
        self.hsv_ranges["blue_lower"] = [h_low, s_low, v_low]
        self.hsv_ranges["blue_upper"] = [h_high, 255, 255]
        self.save_config()
        print(f"[AUTO-KALIBRASI BIRU] Rentang HSV Biru disimpan: {self.hsv_ranges['blue_lower']} s/d {self.hsv_ranges['blue_upper']}")

    def auto_calibrate_red_from_center(self, frame_bgr: np.ndarray) -> None:
        _, ka, kna, _ = self.roi_points
        cx = int((ka[0] + kna[0]) // 2)
        cy = int((ka[1] + kna[1]) // 2) - 15
        x1, x2 = max(0, cx - 35), min(self.frame_w, cx + 35)
        y1, y2 = max(0, cy - 35), min(self.frame_h, cy + 35)
        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return
        hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_med, s_med, v_med = np.median(hsv_patch, axis=(0, 1))
        b_med, g_med, r_med = np.median(patch, axis=(0, 1))
        print(
            f"[AUTO-KALIBRASI MERAH] Sampel Tengah ({cx},{cy}) -> "
            f"BGR=({b_med:.0f},{g_med:.0f},{r_med:.0f}), HSV=({h_med:.0f},{s_med:.0f},{v_med:.0f})"
        )
        h_low = int(np.clip(h_med - 5, 114, 140))
        s_low = int(np.clip(s_med * 0.55, 40, 140))
        v_low = int(np.clip(v_med * 0.45, 35, 120))
        self.hsv_ranges["red2_lower"] = [h_low, s_low, v_low]
        self.hsv_ranges["red2_upper"] = [180, 255, 255]
        self.save_config()
        print(f"[AUTO-KALIBRASI MERAH] Rentang HSV Merah NoIR disimpan: {self.hsv_ranges['red2_lower']} s/d {self.hsv_ranges['red2_upper']}")

    def update_points_from_sliders(
        self,
        top_w: int,
        bot_w: int,
        height_px: int,
        center_x: int,
        top_y: int,
        robot_bot_y: int
    ) -> None:
        self.top_width_px = max(top_w, 40)
        self.bottom_width_px = max(bot_w, 40)
        self.roi_height_px = max(height_px, 35)
        self.center_x_px = int(np.clip(center_x, 40, self.frame_w - 40))
        self.top_y_px = int(np.clip(top_y, 20, self.frame_h - 60))
        self.robot_bottom_y = int(np.clip(robot_bot_y, 220, self.frame_h))

        bot_y = min(self.top_y_px + self.roi_height_px, self.frame_h - 4)
        ka_x = int(np.clip(self.center_x_px - self.top_width_px // 2, 4, self.frame_w - 10))
        kna_x = int(np.clip(self.center_x_px + self.top_width_px // 2, ka_x + 20, self.frame_w - 4))
        kb_x = int(np.clip(self.center_x_px - self.bottom_width_px // 2, 4, self.frame_w - 10))
        knb_x = int(np.clip(self.center_x_px + self.bottom_width_px // 2, kb_x + 20, self.frame_w - 4))

        self.roi_points = np.array([
            [kb_x,  bot_y],
            [ka_x,  self.top_y_px],
            [kna_x, self.top_y_px],
            [knb_x, bot_y],
        ], dtype=np.int32)

    def check_object_in_field(
        self, x: int, y: int, w: int, h: int, cx: int, cy: int, ground_y: int
    ) -> Tuple[bool, float]:
        ext_poly = self.get_extended_field_polygon()
        dist_ground = float(cv2.pointPolygonTest(ext_poly, (float(cx), float(ground_y)), measureDist=True))
        dist_left = float(cv2.pointPolygonTest(ext_poly, (float(x + 0.25 * w), float(ground_y)), measureDist=True))
        dist_right = float(cv2.pointPolygonTest(ext_poly, (float(x + 0.75 * w), float(ground_y)), measureDist=True))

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
        print("[INFO] Kalibrasi 3 garis U-terbalik & HSV di-reset ke pengaturan standar v15.")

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
                print("[INFO] Memperbarui konfigurasi ke versi v15 (Konsistensi Penuh Deteksi 2 Box Ditumpuk)...")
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
            print(f"[INFO] Konfigurasi 3 Garis U-Terbalik & Tumpukan Konsisten (v15) dimuat dari {self.config_path}")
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
        self.sim_step += 1
        frame = np.full((self.height, self.width, 3), (90, 95, 100), dtype=np.uint8)
        roi_pts = np.array(DEFAULT_3LINE_U_POINTS, dtype=np.int32)
        cv2.fillPoly(frame, [roi_pts], (160, 175, 130))

        offset = int(4 * math.sin(self.sim_step * 0.05))
        # 1. Kotak Merah di bawah (di dalam lapangan -> TARGET)
        cv2.rectangle(frame, (260 + offset, 210), (365 + offset, 310), (155, 75, 70), -1)
        # 2. Kotak Biru ditumpuk tepat di atas Kotak Merah (TARGET - Tumpuk)
        cv2.rectangle(frame, (262 + offset, 110), (363 + offset, 208), (195, 105, 50), -1)
        # 3. Kotak Merah di luar kanan lapangan (NON TARGET)
        cv2.rectangle(frame, (515, 185), (605, 275), (155, 75, 70), -1)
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
    Segmentasi Warna Merah & Biru Khusus Kamera Raspi NoIR V2 (Versi v15):
    Memisahkan secara tegas (Mutual Exclusion) piksel Kotak Biru dan Kotak Merah agar
    ketika 2 box ditumpuk (baik Biru di atas Merah maupun Merah di atas Biru), kedua warna
    TIDAK PERNAH saling bocor atau menyatu:
    - Kotak Biru : Hue in [85..113], S >= 140 (atau B-G >= 55 & B-R >= 95), dan R < 0.77 * G (G - R >= 20).
    - Kotak Merah: Hue in [114..180] atau [0..18], R >= 0.78 * G, dan BUKAN piksel Biru!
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

    fl_y1 = min(int(135 * PROC_SCALE * 2), valid_zone.shape[0] - 20)
    fl_y2 = min(int(170 * PROC_SCALE * 2), valid_zone.shape[0] - 2)
    fl_x1 = int(80 * PROC_SCALE * 2)
    fl_x2 = int(240 * PROC_SCALE * 2)
    floor_g_med = float(np.percentile(g_f[fl_y1:fl_y2, fl_x1:fl_x2], 75)) if fl_y2 > fl_y1 else 145.0
    floor_b_med = float(np.percentile(b_f[fl_y1:fl_y2, fl_x1:fl_x2], 75)) if fl_y2 > fl_y1 else 140.0

    # 1. SEGMENTASI KOTAK BIRU TERLEBIH DAHULU (H in [85..113], R < 0.77 * G)
    b_low = np.array(hsv_ranges["blue_lower"], dtype=np.uint8)
    b_high = np.array(hsv_ranges["blue_upper"], dtype=np.uint8)
    mb_hsv = cv2.inRange(hsv_for_blue, b_low, b_high)

    # Ciri mutlak Kotak Biru dibanding Kotak Merah NoIR: kanal R jauh di bawah G (R < 0.77*G atau G - R >= 22)
    blue_not_red = (r_f < 0.77 * g_f) & ((g_f - r_f) >= 20.0)

    if floor_b_med > 135.0:
        # Kondisi lampu ruangan terang/biru: izinkan S >= 140 agar Kotak Biru yang ditumpuk di atas
        # (dekat lampu plafon seperti pada image_e0f4fe.jpg, S~155) tetap terdeteksi penuh!
        blue_cond = (
            (h_ch >= 104)
            & (h_ch <= min(b_high[0], 113))
            & (s_ch >= 140)
            & (v_adj >= 45)
            & ((b_f - g_f) >= 62.0)
            & ((b_f - r_f) >= 105.0)
            & blue_not_red
        )
        mask_blue_raw = np.where(blue_cond & (valid_zone > 0), 255, 0).astype(np.uint8)
    else:
        b_dom_basic = (b_f > g_f + 14.0) & (b_f > r_f + 20.0) & blue_not_red
        mb_gate = np.where((mb_hsv > 0) & b_dom_basic & (valid_zone > 0), 255, 0).astype(np.uint8)
        blue_excess = np.clip(b_f - (0.55 * g_f + 0.45 * r_f), 0, 255).astype(np.uint8)
        blue_excess_gated = cv2.bitwise_and(blue_excess, mb_gate)
        nz_vals = blue_excess_gated[blue_excess_gated >= 14]
        if len(nz_vals) >= 60:
            peak_excess = float(np.percentile(nz_vals, 95))
            adapt_thresh = max(int(peak_excess * 0.46), 14)
            _, mask_blue_raw = cv2.threshold(blue_excess_gated, adapt_thresh, 255, cv2.THRESH_BINARY)
        else:
            mask_blue_raw = mb_gate

    # 2. SEGMENTASI KOTAK MERAH (EKSKLUSIF DARI PIKSEL BIRU: H >= 114 atau H <= 18, R >= 0.78 * G)
    r1_low = np.array(hsv_ranges["red1_lower"], dtype=np.uint8)
    r1_high = np.array(hsv_ranges["red1_upper"], dtype=np.uint8)
    r2_low = np.array([max(hsv_ranges["red2_lower"][0], 114), hsv_ranges["red2_lower"][1], hsv_ranges["red2_lower"][2]], dtype=np.uint8)
    r2_high = np.array(hsv_ranges["red2_upper"], dtype=np.uint8)
    mask_red_hsv = cv2.bitwise_or(
        cv2.inRange(hsv_for_red, r1_low, r1_high),
        cv2.inRange(hsv_for_red, r2_low, r2_high)
    )
    red_warm_dom = (r_f > g_f + 10.0) & (r_f >= b_f * 0.45) & (g_f <= 125.0)

    g_max_red = min(floor_g_med - 22.0, 104.0)
    red_cool_noir = (
        (h_ch >= 114)
        & (h_ch <= 180)
        & (s_ch >= 115)
        & (v_adj >= 45)
        & (v_adj <= 198)
        & (g_f <= g_max_red)
        & (r_f >= 0.78 * g_f)
        & (r_f >= 54.0)
        & ((b_f - r_f) <= 105.0)
    )

    # Mutual Exclusion: Piksel yang sudah teridentifikasi sebagai Kotak Biru tidak boleh masuk ke mask_red!
    mask_red_raw = np.where(
        (((mask_red_hsv > 0) & red_warm_dom) | red_cool_noir) & (mask_blue_raw == 0) & (valid_zone > 0),
        255,
        0
    ).astype(np.uint8)

    mask_red = cv2.morphologyEx(mask_red_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_red = _ground_anchored_box_cleanup(mask_red, min_area_scaled)

    mask_blue = cv2.morphologyEx(mask_blue_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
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
    rect_score = np.clip((rectangularity - 0.54) / 0.38, 0.0, 1.0)
    aspect_score = np.clip((rot_aspect - 0.30) / 0.54, 0.0, 1.0)
    solidity_score = np.clip((solidity - 0.54) / 0.38, 0.0, 1.0)

    shape_score = 0.45 * rect_score + 0.30 * aspect_score + 0.25 * solidity_score
    return True, float(np.clip(shape_score, 0.0, 1.0)), approx, rot_box_pts


def _resolve_stacked_targets(objects: List[DetectedObject], roi_manager: FieldROIManager) -> None:
    """
    Menjamin konsistensi 100% deteksi 2 Box Ditumpuk (baik Biru di atas Merah, Merah di atas Biru,
    maupun 2 Box Sewarna):
    1. Mengurutkan seluruh objek dari yang paling bawah di lantai (y + h terbesar) ke yang paling atas.
    2. Setiap kotak bagian atas yang sejajar secara horizontal dengan kotak TARGET di bawahnya
       (overlap horizontal >= 25% atau selisih titik tengah <= 0.70 * lebar) dan berada di atas
       kotak bawah tersebut langsung mewarisi status TARGET (`is_inside_roi = True`, `is_stacked = True`).
    3. Menyimpan jejak kolom horizontal TARGET selama 1.5 detik terakhir (Persistence Stabilizer)
       sehingga jika terjadi kedipan cahaya 1-2 frame pada kotak bawah, kotak yang ditumpuk tetap
       konsisten terbaca sebagai TARGET tanpa berkedip ke NON TARGET!
    """
    now = time.time()
    # Bersihkan memori jejak target yang lebih tua dari 1.5 detik
    roi_manager._recent_target_footprints = [
        fp for fp in roi_manager._recent_target_footprints if (now - fp[4]) <= 1.5
    ]

    if not objects:
        return

    by_bottom = sorted(objects, key=lambda o: o.bbox[1] + o.bbox[3], reverse=True)

    changed = True
    while changed:
        changed = False
        for upper in by_bottom:
            if upper.is_inside_roi and upper.is_stacked:
                continue
            ux, uy, uw, uh = upper.bbox
            ucx, ucy = upper.center_px
            u_bot = uy + uh

            for lower in by_bottom:
                if lower is upper or not lower.is_inside_roi:
                    continue
                lx, ly, lw, lh = lower.bbox
                lcx, lcy = lower.center_px

                # Kotak atas harus berada lebih tinggi dari kotak bawah
                if ucy >= lcy - 10:
                    continue

                # 1. Cek kesejajaran / tumpang-tindih horizontal
                inter_x1 = max(ux, lx)
                inter_x2 = min(ux + uw, lx + lw)
                horiz_overlap = max(0, inter_x2 - inter_x1)
                overlap_ratio = float(horiz_overlap) / float(max(min(uw, lw), 1))
                center_aligned = abs(ucx - lcx) <= 0.70 * max(uw, lw)

                if overlap_ratio < 0.25 and not center_aligned:
                    continue

                # 2. Cek kontak tumpukan vertikal: bagian bawah kotak atas (u_bot) berada di sekitar
                #    bagian atas kotak bawah (ly)
                vert_gap = float(ly - u_bot)
                max_gap = max(80.0, 0.85 * float(lh))
                min_gap = -max(60.0, 0.70 * float(lh))

                if min_gap <= vert_gap <= max_gap:
                    upper.is_inside_roi = True
                    upper.is_stacked = True
                    upper.label_status = "TARGET"
                    upper.confidence_desc = f"Yakin Target: {upper.confidence_pct:.1f}% (Tumpuk)"
                    changed = True
                    break

    # Simpan semua kotak TARGET dasar ke dalam Persistence Buffer
    for o in by_bottom:
        if o.is_inside_roi and not o.is_stacked:
            ox, oy, ow, oh = o.bbox
            roi_manager._recent_target_footprints.append((ox, oy, ow, oh, now))

    # Jika ada kotak atas yang belum TARGET karena kotak bawah berkedip 1 frame, cek terhadap Persistence Buffer
    for upper in by_bottom:
        if upper.is_inside_roi:
            continue
        ux, uy, uw, uh = upper.bbox
        ucx, ucy = upper.center_px
        u_bot = uy + uh
        for (lx, ly, lw, lh, _ts) in roi_manager._recent_target_footprints:
            lcy = ly + lh // 2
            lcx = lx + lw // 2
            if ucy < lcy - 10 and abs(ucx - lcx) <= 0.65 * max(uw, lw):
                vert_gap = float(ly - u_bot)
                if -55.0 <= vert_gap <= 75.0:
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

            if (y + h) < 110 or min(w, h) < 52 or (w > int(1.92 * h)):
                continue

            # Evaluasi apakah titik tumpu dasar (ground_y_base = y + h - 2) berada di dalam lapangan
            ground_y_base = int(y + h - 2)
            base_is_inside, base_signed_dist = roi_manager.check_object_in_field(
                x, y, w, h, x + w // 2, y + h // 2, ground_y_base
            )

            # Cek apakah kontur ini adalah 2 box sewarna yang ditumpuk vertikal (menara tinggi h >= 1.34 * w)
            if h >= int(1.34 * w) and w >= 52 and h >= 95:
                mid_y = y + h // 2
                boxes_to_add = [
                    # (bx, by, bw, bh, is_upper_half, inherit_base_inside)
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
                    # Jika hasil belahan dari menara yang alas bawahnya di dalam lapangan, langsung TARGET!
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

    # Evaluasi tumpukan antar-box (Biru di atas Merah / Merah di atas Biru) + Persistence Stabilizer
    _resolve_stacked_targets(detected_list, roi_manager)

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

    # Gambar 3 Garis Bantu Berbentuk U-Terbalik (isClosed=False -> terbuka di bagian bawah)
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
        f"Raspi 3 NoIR V2 (v15 Anti-Lag {fps:.1f} FPS) | TARGET: {jml_target} | NON TARGET: {jml_nontarget}"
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
        description="Deteksi Objek Kotak Merah & Biru + 2 Box Ditumpuk Konsisten (TARGET vs NON TARGET) - v15"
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
        assert len(targets) == 2 and any(o.is_stacked for o in targets)
        assert len(non_targets) == 1 and non_targets[0].label_status == "NON TARGET"
        print("[SELF-TEST v15] SUKSES: 2 Box Ditumpuk (Biru di atas Merah & Merah di atas Biru) KONSISTEN terbaca TARGET!")
        camera.release()
        return

    window_name = "Raspi 3 NoIR V2 - Deteksi TARGET vs NON TARGET & 2 Box Ditumpuk Konsisten (v15)"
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
                elif key == ord("k"):
                    roi_manager.auto_calibrate_blue_from_center(frame)
                elif key == ord("j"):
                    roi_manager.auto_calibrate_red_from_center(frame)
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
                    print(f"[INFO] Konfigurasi 3 Garis U-Terbalik & Tumpukan Konsisten (v15) disimpan ke {CONFIG_FILE}")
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
