"""Konstanta bawaan kamera & deteksi (versi v53). Nilai dapat ditimpa lewat config JSON/YAML."""

from __future__ import annotations

import os

# Ketersediaan pustaka kamera Raspberry Pi (dideteksi sekali saat impor modul).
try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:  # pragma: no cover - bergantung platform
    Picamera2 = None
    PICAMERA2_AVAILABLE = False

from typing import Dict
import cv2

# Ambang waktu tanpa frame sebelum kamera ditutup dan dibuka ulang (detik).
CAMERA_RECONNECT_AFTER_S = 2.0


FRAME_WIDTH = 640

FRAME_HEIGHT = 480

PROC_SCALE = 0.5  # Pemrosesan cepat di 320x240 agar Raspi 3 bebas lag/freeze

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_FILENAME = os.path.join(SCRIPT_DIR, "config_lapangan_noir.json")

CONFIG_VERSION = "v53_noir_full_red_box_top_glare_and_predawn_fix"

DEFAULT_FIELD_POLYGON_POINTS = [
    [98, 314],
    [128, 258],
    [160, 248],
    [455, 250],
    [492, 282],
    [502, 314],
]

DEFAULT_HORIZON_TOP_Y = 75

DEFAULT_ROBOT_BODY_BOTTOM_Y = 472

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
    "biru_s_min": 60,        # Biru S min (055/255) - Tahan bayangan tumpukan sewarna
    "biru_v_min": 40,
    # Pengaturan Kotak Merah NoIR V2 (Jendela "Deteksi Merah/Biru + LAPANGAN")
    "merah_h": 152,          # Merah H tengah (152/179) - Stabil untuk Merah Atas & Bawah
    "merah_lebar": 28,       # Merah lebar (28/40) -> Hue 124..180
    "merah_s_min": 45,       # Merah S min (045/255) - Tahan cahaya lampu plafon pada Merah Atas
    "merah_v_min": 34,
}

BASE_MIN_CONTOUR_AREA = 1350

MIN_SOLIDITY = 0.58

MIN_RECTANGULARITY = 0.52

MIN_SQUARE_ASPECT = 0.30

STD_BOX_SIZE_CM = 35.0               # Ukuran fisik BOX BIRU & BOX MERAH: 35 x 35 cm

SKYBLOCK_SIZE_CM = 20.0              # Ukuran fisik SKYBLOCK: 20 x 20 cm (rasio = 20/35 = 0.571)

SKYBLOCK_SIZE_RATIO_THRESH = 0.64    # Ambang kurva lantai (rasio fisik 20/35 = 0.571; toleransi 0.64)

_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

_KERNEL_FIELD = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))

