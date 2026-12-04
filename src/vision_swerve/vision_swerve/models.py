"""Struktur data hasil deteksi (``DetectedObject``) dan statistik per frame (``DetectionStats``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class DetectedObject:
    """Struktur data hasil deteksi objek kotak beserta status, keyakinan, dan urutan ambil."""
    obj_id: int
    color_name: str          # "BIRU" atau "MERAH"
    is_inside_field: bool    # True = TARGET (di dalam lapangan), False = NON TARGET (di luar lapangan)
    is_stacked: bool         # True = Objek berada di ATAS tumpukan kotak lain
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
    track_id: int = 0                       # Tracking ID persisten antar-frame (TRK-01, TRK-02, ...)
    priority_id: int = 0                    # Priority ID urutan pengambilan (#1, #2, #3 untuk TARGET; 0 untuk NON TARGET)
    pickup_order: int = 0                   # Alias dari priority_id (1, 2, 3... untuk TARGET; 0 untuk NON TARGET)
    pickup_priority_label: str = ""         # Penjelasan urutan pengambilan (Atas Tumpukan / Baris Terdekat)
    stack_role: str = "TUNGGAL"             # "ATAS TUMPUKAN", "BAWAH TUMPUKAN", atau "BARIS TUNGGAL"
    row_distance_rank: int = 0              # 1 = Baris Terdekat Kamera, 2 = Baris Ke-2, 3 = Baris Ke-3
    base_ground_y: int = 0                  # Posisi Y dasar tumpukan/kotak pada lantai (semakin besar = semakin dekat kamera)
    size_ratio_to_std: float = 1.0          # Rasio ukuran tampak terhadap BOX standar 35x35 pada posisi lantai yang sama
    is_tower: bool = False                  # True = Tumpukan 3 tingkat yang dibaca sebagai 1 kesatuan TOWER (tanpa Priority ID)
    tower_desc: str = ""                    # Susunan 3 tingkat TOWER (mis. "SKYBLOCK + MERAH + BIRU")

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
    skyblock_warna: int = 0
    skyblock_bentuk: int = 0
    skyblock_target: int = 0
    skyblock_luar: int = 0
    tower_target: int = 0
    tower_luar: int = 0
    kuning_frame_pct: float = 0.0

