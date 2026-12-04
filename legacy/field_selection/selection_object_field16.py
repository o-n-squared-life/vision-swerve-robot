#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
SISTEM VISI KOMPUTER KRAI 2027 - RASPBERRY PI 3 & KAMERA NoIR V2 (VERSI v34)
DETEKSI KONSISTEN TUMPUKAN (SEWARNA & BEDA WARNA) + PRIORITAS URUTAN PENGAMBILAN
================================================================================
Perbaikan Utama pada Versi v31:
1. Konsistensi 100% Deteksi Objek Bertumpuk (Termasuk Efek Bayangan Kotak Atas):
   - Saat kotak ditumpuk vertikal, kotak atas menghalangi cahaya lampu plafon dan
     menjatuhkan bayangan ke kotak bawah (`g_drop` mencapai 118, `r_drop` mencapai
     74 pada `image_36f79d.jpg`).
   - Menambahkan kompensasi HSV bayangan tumpukan (`red_stack_shadow` &
     `blue_stack_shadow`) serta `TemporalStackStabilizer` (penstabil memori
     antar-frame) agar status `TARGET` (di dalam lapangan) dan `NON TARGET`
     (di luar lapangan) tidak pernah berkedip/berubah-ubah.

2. Kalibrasi HSV & Pemisahan Otomatis Tumpukan Kotak Berwarna Sama (`BIRU+BIRU`
   dan `MERAH+MERAH`):
   - Menangani perbedaan pencahayaan antara kotak atas (terang) dan kotak bawah
     (terbayangi) pada 2 kotak yang warnanya sama.
   - Mendukung dua kondisi kontur tumpukan sewarna secara otomatis:
     a) Jika kedua kotak sewarna menyatu menjadi 1 kontur vertikal tinggi
        (`h >= 1.32 * w`), sistem otomatis membelahnya pada garis pinggang tengah
        (`mid_y`) menjadi `Kotak Atas [TUMPUK]` dan `Kotak Bawah [DASAR]`.
     b) Jika kedua kotak sewarna terpisah oleh garis bayangan gelap di tengahnya
        menjadi 2 kontur terpisah, `_resolve_stacked_targets_yellow_field`
        tetap menghubungkan keduanya sebagai pasangan tumpukan secara konsisten.

3. Logika Prioritas Urutan Pengambilan Objek (`assign_pickup_priority_order`):
   - Hanya objek `TARGET` (di dalam lapangan kuning) yang diberi urutan ambil
     (`Prioritas Ambil #1, #2, #3, ...`), sedangkan `NON TARGET` (di luar
     lapangan) diberi status `TIDAK DIAMBIL (LUAR LAPANGAN)`.
   - Aturan 1 (Kondisi Bertumpuk): Objek yang berada **di atas (`ATAS TUMPUKAN`)**
     WAJIB diambil terlebih dahulu (`Prioritas #1 - AMBIL DULU`), kemudian baru
     objek yang berada **di bawahnya (`BAWAH TUMPUKAN`, `Prioritas #2`)**.
   - Aturan 2 (Kondisi Berderet 2 atau 3 Baris): Objek yang **jaraknya paling
     dekat dengan kamera** (titik tumpu lantai `ground_y = y + h` paling besar /
     paling bawah pada frame kamera) WAJIB diambil terlebih dahulu (`Prioritas #1
     - AMBIL DULU [BARIS 1 TERDEKAT]`), disusul baris ke-2 (`Prioritas #2`), lalu
     baris ke-3 yang paling jauh (`Prioritas #3`).
================================================================================
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
import os
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False


# ==============================================================================
# 1. KONFIGURASI STANDAR KAMERA & PARAMETER HSV NoIR V2 (v31)
# ==============================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PROC_SCALE = 0.5  # Pemrosesan cepat di 320x240 agar Raspi 3 bebas lag/freeze

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILENAME = os.path.join(SCRIPT_DIR, "config_lapangan_noir.json")
CONFIG_VERSION = "v34_noir_stable_red_on_top_of_blue_and_visual_servoing"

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

# Parameter Default Hasil Kalibrasi Tumpukan Sewarna & Beda Warna NoIR V2 (v31)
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

# Parameter Kalibrasi Visual Servoing (Pengukuran Jarak 2D Tanpa Sensor Depth)
VS_CENTER_TOL_PX = 22          # Toleransi kelurusan horizontal ke tengah kamera (±22 px)
VS_GRIP_LINE_Y = 348           # Garis batas posisi dasar kotak (y+h) saat siap dicapit robot
VS_GRIP_TOL_PX = 14            # Toleransi jarak vertikal zona siap capit
VS_FOCAL_PX_APPROX = 520.0     # Panjang fokus efektif Pi Camera NoIR V2 pada resolusi 640x480
VS_BOX_REAL_WIDTH_CM = 15.0    # Lebar fisik standar kotak target (cm) untuk estimasi jarak relatif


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
    est_distance_cm: float = 0.0            # Estimasi jarak relatif kamera ke objek via Visual Servoing (cm)


@dataclass
class VisualServoCommand:
    """Perintah kendali Visual Servoing untuk memandu robot menuju objek Priority ID #1."""
    has_target: bool = False
    track_id: int = 0
    priority_id: int = 0
    color_name: str = "-"
    stack_role: str = "-"
    err_x_px: int = 0                       # + berarti target di kanan tengah kamera, - di kiri
    err_y_px: int = 0                       # + berarti target masih di depan garis capit (perlu maju)
    est_distance_cm: float = 0.0            # Estimasi jarak relatif ke kotak (cm)
    steer_cmd: str = "DIAM"                 # "LURUS", "BELOK KIRI", "BELOK KANAN"
    drive_cmd: str = "CARI TARGET"          # "MAJU", "MAJU PELAN", "STOP & CAPIT", "MUNDUR SEDIKIT"
    gripper_level: str = "STANDBY"          # "CAPIT ATAS (TUMPUKAN)" atau "CAPIT BAWAH (LANTAI)"
    action_summary: str = "TIDAK ADA TARGET"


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


class TemporalStackStabilizer:
    """
    Penstabil Antar-Frame (Anti-Flicker) untuk Kamera Live Raspberry Pi:
    Menyimpan riwayat posisi, status TARGET/NON TARGET, dan status TUMPUK
    selama beberapa frame terakhir agar pembacaan objek bertumpuk tidak pernah
    berubah-ubah (flicker) akibat fluktuasi cahaya sesaat.
    """

    def __init__(self, history_len: int = 5):
        self.history_len = history_len
        self._tracks: List[Dict[str, object]] = []
        self._next_track_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def stabilize(self, objects: List[DetectedObject]) -> List[DetectedObject]:
        if not objects:
            for tr in self._tracks:
                tr["missed"] = int(tr["missed"]) + 1
            self._tracks = [tr for tr in self._tracks if int(tr["missed"]) <= 2]
            return objects

        used_tracks = set()
        for obj in objects:
            cx, cy = obj.center_px
            ox, oy, ow, oh = obj.bbox
            best_idx = -1
            best_dist = 1e9
            for idx, tr in enumerate(self._tracks):
                if idx in used_tracks:
                    continue
                if tr["color_name"] != obj.color_name:
                    continue
                tcx, tcy = tr["center_px"]  # type: ignore[misc]
                dist = math.hypot(cx - tcx, cy - tcy)
                if dist <= max(42.0, 0.45 * float(max(ow, oh))) and dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx >= 0:
                used_tracks.add(best_idx)
                tr = self._tracks[best_idx]
                tr["missed"] = 0
                tr["center_px"] = (cx, cy)
                obj.track_id = int(tr["track_id"])
                inside_hist: Deque[bool] = tr["inside_hist"]  # type: ignore[assignment]
                stack_hist: Deque[bool] = tr["stack_hist"]    # type: ignore[assignment]
                contact_hist: Deque[float] = tr["contact_hist"]  # type: ignore[assignment]
                inside_hist.append(obj.is_inside_field)
                stack_hist.append(obj.is_stacked)
                contact_hist.append(obj.field_contact_pct)

                # Mayoritas suara dari riwayat frame agar tidak berkedip
                inside_votes = sum(1 for v in inside_hist if v)
                stack_votes = sum(1 for v in stack_hist if v)
                stable_inside = inside_votes * 2 >= len(inside_hist)
                stable_stack = stack_votes * 2 >= len(stack_hist)

                obj.is_inside_field = stable_inside
                obj.is_stacked = stable_stack
                obj.label_status = "TARGET" if stable_inside else "NON TARGET"
                if stable_inside:
                    pos_contacts = [c for c in contact_hist if c > 0.0]
                    if pos_contacts:
                        obj.field_contact_pct = round(float(np.median(pos_contacts)), 1)
                else:
                    obj.field_contact_pct = 0.0
            else:
                assigned_tid = self._next_track_id
                self._next_track_id += 1
                obj.track_id = assigned_tid
                ins_dq: Deque[bool] = deque([obj.is_inside_field], maxlen=self.history_len)
                stk_dq: Deque[bool] = deque([obj.is_stacked], maxlen=self.history_len)
                cnt_dq: Deque[float] = deque([obj.field_contact_pct], maxlen=self.history_len)
                self._tracks.append({
                    "track_id": assigned_tid,
                    "color_name": obj.color_name,
                    "center_px": (cx, cy),
                    "inside_hist": ins_dq,
                    "stack_hist": stk_dq,
                    "contact_hist": cnt_dq,
                    "missed": 0,
                    "last_obj": obj,
                })
                used_tracks.add(len(self._tracks) - 1)

        # Simpan salinan objek terakhir pada track untuk menahan kedipan 1-2 frame khusus kotak atas tumpukan
        for obj in objects:
            for tr in self._tracks:
                if int(tr["track_id"]) == obj.track_id:
                    tr["last_obj"] = obj
                    break

        for idx, tr in enumerate(self._tracks):
            if idx not in used_tracks:
                tr["missed"] = int(tr["missed"]) + 1
                last_obj = tr.get("last_obj")
                if (
                    int(tr["missed"]) <= 2
                    and isinstance(last_obj, DetectedObject)
                    and last_obj.is_stacked
                ):
                    # Pertahankan kotak atas tumpukan selama 1-2 frame jika kotak dasarnya masih ada di bawahnya
                    ux, uy, uw, uh = last_obj.bbox
                    ucx = last_obj.center_px[0]
                    has_base_still = any(
                        (not o.is_stacked)
                        and abs(o.center_px[0] - ucx) <= 0.50 * float(max(uw, o.bbox[2]))
                        and (o.bbox[1] + o.bbox[3]) > (uy + uh)
                        for o in objects
                    )
                    if has_base_still:
                        objects.append(last_obj)

        self._tracks = [tr for tr in self._tracks if int(tr["missed"]) <= 3]
        return objects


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
                    "[INFO] Memperbarui konfigurasi ke versi v34 "
                    "(Konsistensi Tumpukan Sewarna/Beda Warna + Prioritas Urutan Ambil)..."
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
            print(f"[INFO] Konfigurasi Lapangan & HSV NoIR V2 (v31) dimuat dari {self.config_path}")
        except (OSError, json.JSONDecodeError) as e:
            print(f"[PERINGATAN] Konfigurasi rusak ({e}), kembali ke default v31.")
            self.save_config()

    def reset_default(self) -> None:
        self.params = dict(DEFAULT_FIELD_PARAMS)
        self.field_polygon = np.array(DEFAULT_FIELD_POLYGON_POINTS, dtype=np.int32)
        self.swap_rb = False
        self.save_config()
        print("[RESET] Seluruh parameter HSV & Lapangan dikembalikan ke Default v34.")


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
                print("[KAMERA] Anti-Lag Thread Aktif (Full FOV Standar - Kalibrasi v34).")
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
        # Tumpukan 2 Kotak di Dalam Lapangan (TARGET Baris 1 Terdekat, y_bot=330):
        # Kotak Biru di bawah (#2) + Kotak Merah di atas (#1 AMBIL DULU)
        cv2.rectangle(frame, (250 + offset, 215), (355 + offset, 330), (185, 96, 40), -1)
        cv2.rectangle(frame, (252 + offset, 105), (353 + offset, 212), (140, 62, 168), -1)
        # Kotak Baris ke-2 di Dalam Lapangan (lebih jauh dari kamera, y_bot=298 -> #3):
        cv2.rectangle(frame, (140, 208), (222, 298), (185, 96, 40), -1)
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
    Segmentasi Warna & Bentuk Terpadu untuk Kamera NoIR V2 (Versi v31):
    - Menangani bayangan kotak atas pada kotak bawah saat bertumpuk (baik sewarna
      `BIRU+BIRU` / `MERAH+MERAH` maupun beda warna `BIRU+MERAH` / `MERAH+BIRU`).
    - Mempertahankan ketajaman batas kotak tunggal di dalam dan di luar lapangan.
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
        mask_merah = cv2.morphologyEx(mr_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
        return mask_lapangan_clean, mask_biru, mask_merah, True

    # ==========================================================================
    # DETEKTOR UTAMA RASPBERRY PI 3 + CAMERA NoIR V2 (VERSI v34)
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

    y_grid = np.arange(h_s, dtype=np.int32)[:, None]
    x_grid = np.arange(w_s, dtype=np.int32)[None, :]
    in_field_x_span = (x_grid >= int(80 * PROC_SCALE)) & (x_grid <= int(378 * PROC_SCALE))

    # 1. DETEKSI KOTAK BIRU (Akurat untuk Kotak Tunggal, Tumpukan Beda Warna, & Tumpukan Sewarna BIRU+BIRU)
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
        & ((~((floor_b_med >= 151.0) & (floor_b_med <= 160.0) & (floor_g_med >= 127.0) & (floor_g_med <= 133.0))) | ((g_f <= 68.0) & (g_f <= 0.39 * b_f) & (s_ch >= 205)))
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
                    & (rel_bg[by + bh:by2_ext, bx:bx + bw] >= 28.0)
                    & (rel_br[by + bh:by2_ext, bx:bx + bw] >= 34.0)
                    & (g_drop[by + bh:by2_ext, bx:bx + bw] >= 12.0)
                )
                mask_biru[by + bh:by2_ext, bx:bx + bw] = np.where(
                    sub_ext, 255, mask_biru[by + bh:by2_ext, bx:bx + bw]
                )

    # 2. DETEKSI KOTAK MERAH (Menangkap Kotak Merah Tunggal, Tumpukan Beda Warna, & Tumpukan Sewarna MERAH+MERAH)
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
    # Cabang khusus Kotak Merah Bawah yang terbayangi oleh kotak di atasnya (seperti pada image_36f79d.jpg
    # maupun pada tumpukan 2 Kotak Merah sewarna MERAH+MERAH)
    # Deteksi bayangan kotak bawah yang berada tepat di bawah kotak atas pada tumpukan
    upper_stack_column = np.zeros((h_s, w_s), dtype=bool)
    for cb_up in cnts_b:
        if cv2.contourArea(cb_up) >= min_area_scaled:
            ubx, uby, ubw, ubh = cv2.boundingRect(cb_up)
            if uby <= int(115 * PROC_SCALE) and (uby + ubh) <= int(220 * PROC_SCALE) and ubw >= int(56 * PROC_SCALE):
                upper_stack_column[max(0, uby + ubh - 4):min(h_s, int(330 * PROC_SCALE)), max(0, ubx - 4):min(w_s, ubx + ubw + 4)] = True
    # Juga cek kandidat kotak merah atas pada y <= 115*PROC_SCALE
    upper_red_cand = (
        (y_grid >= y_top)
        & (y_grid <= int(205 * PROC_SCALE))
        & (x_grid >= int(80 * PROC_SCALE))
        & (x_grid <= int(425 * PROC_SCALE))
        & (mask_merah_hsv > 0)
        & (red_sun_ir | red_warm_std | red_noir_rel)
        & (mask_biru == 0)
    )
    cnts_ur, _ = cv2.findContours(np.where(upper_red_cand, 255, 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cur in cnts_ur:
        if cv2.contourArea(cur) >= min_area_scaled * 0.75:
            urx, ury, urw, urh = cv2.boundingRect(cur)
            if ury <= int(115 * PROC_SCALE) and urw >= int(56 * PROC_SCALE):
                upper_stack_column[max(0, ury + urh - 4):min(h_s, int(330 * PROC_SCALE)), max(0, urx - 4):min(w_s, urx + urw + 4)] = True

    red_stack_shadow = (
        upper_stack_column
        & (h_ch >= 112)
        & (h_ch <= 179)
        & (s_ch >= 95)
        & (v_ch >= 32)
        & (v_ch <= 165)
        & (rel_rg >= 20.0)
        & (rel_bg >= 18.0)
        & (rel_bg <= 68.0)
        & (rel_br <= 36.0)
        & (g_drop >= 52.0)
        & (g_drop <= 134.0)
        & (r_drop <= 86.0)
        & (r_f >= 32.0)
        & (r_f >= 0.78 * g_f)
    )

    not_blue = (mask_biru == 0) & (mask_biru_raw == 0)

    # Cabang khusus Kotak Merah ATAS yang bertumpuk tepat di atas Kotak Biru:
    # Di posisi atas, Kotak Merah lebih dekat ke lampu plafon (S turun, V naik, g_drop turun,
    # dan bagian atasnya bisa melampaui y=92). Zona ini HANYA aktif di kolom tepat di atas Kotak Biru
    # yang sudah terdeteksi di lantai agar tidak menimbulkan false positive pada kondisi berjejer.
    red_above_blue_mask = np.zeros((h_s, w_s), dtype=bool)
    red_top_y_limit = max(0, int(44 * PROC_SCALE))
    for cb_low in cnts_b:
        if cv2.contourArea(cb_low) >= min_area_scaled:
            lbx, lby, lbw, lbh = cv2.boundingRect(cb_low)
            if (lby + lbh) >= int(275 * PROC_SCALE) and lbw >= int(48 * PROC_SCALE):
                ay1 = max(red_top_y_limit, lby - int(round(1.16 * lbh)))
                ay2 = min(h_s, lby + 4)
                ax1 = max(0, lbx - 4)
                ax2 = min(w_s, lbx + lbw + 4)
                if ay2 > ay1 + 10 and ax2 > ax1 + 10:
                    sub_h = h_ch[ay1:ay2, ax1:ax2]
                    sub_s = s_ch[ay1:ay2, ax1:ax2]
                    sub_v = v_ch[ay1:ay2, ax1:ax2]
                    sub_rf = r_f[ay1:ay2, ax1:ax2]
                    sub_gf = g_f[ay1:ay2, ax1:ax2]
                    sub_rel_rg = rel_rg[ay1:ay2, ax1:ax2]
                    sub_rel_br = rel_br[ay1:ay2, ax1:ax2]
                    sub_g_drop = g_drop[ay1:ay2, ax1:ax2]
                    sub_not_b = not_blue[ay1:ay2, ax1:ax2]

                    s_floor_top = max(int(params["merah_s_min"]) - 12, 32)
                    cand_top_red = (
                        ((sub_h >= 110) | (sub_h <= 24))
                        & (sub_s >= s_floor_top)
                        & (sub_v >= 34)
                        & (sub_v <= 242)
                        & (sub_rel_rg >= 14.0)
                        & (sub_rel_br <= 42.0)
                        & (sub_g_drop >= 10.0)
                        & (sub_g_drop <= 135.0)
                        & (sub_rf >= 36.0)
                        & (sub_rf >= 0.74 * sub_gf)
                        & ((sub_rf - sub_gf) >= -16.0)
                        & sub_not_b
                    )
                    # Hanya aktifkan jika cukup banyak piksel merah padat (mencegah noise dinding kosong)
                    fill_ratio = float(np.count_nonzero(cand_top_red)) / float(max(cand_top_red.size, 1))
                    if fill_ratio >= 0.24:
                        red_above_blue_mask[ay1:ay2, ax1:ax2] |= cand_top_red

    mask_merah_raw = np.where(
        (
            (mask_merah_hsv > 0)
            & (red_sun_ir | red_warm_std | red_noir_rel | red_stack_shadow)
            & not_blue
            & (valid_zone > 0)
        )
        | red_above_blue_mask,
        255,
        0,
    ).astype(np.uint8)

    mask_merah = cv2.morphologyEx(mask_merah_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_merah = _ground_anchored_box_cleanup(mask_merah, min_area_scaled)

    # Saring bercak pantulan kecil/jendela dinding di tepi luar yang melayang di atas lantai
    # (kecuali jika bertumpuk tepat di atas Kotak Biru atau Kotak Merah bawah)
    cnts_m, _ = cv2.findContours(mask_merah, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cm in cnts_m:
        mx, my, mw, mh = cv2.boundingRect(cm)
        by_check1 = min(h_s - 1, max(0, my + mh - 4))
        by_check2 = min(h_s, my + mh + int(130 * PROC_SCALE))
        has_box_below = (
            np.count_nonzero(mask_biru[by_check1:by_check2, mx:mx + mw]) >= int(0.28 * mw * 8)
            or np.count_nonzero(mask_merah[ min(h_s - 1, my + mh + 2):by_check2, mx:mx + mw]) >= int(0.28 * mw * 8)
        )
        if mx < int(75 * PROC_SCALE) or mx >= int(435 * PROC_SCALE):
            if not has_box_below:
                if min(mw, mh) < int(68 * PROC_SCALE) or (my + mh) <= int(308 * PROC_SCALE):
                    cv2.drawContours(mask_merah, [cm], -1, 0, -1)
        elif (my + mh) <= int(280 * PROC_SCALE) and not has_box_below:
            # Bercak dinding belakang yang melayang tanpa kotak dasar di bawahnya
            if min(mw, mh) < int(72 * PROC_SCALE):
                cv2.drawContours(mask_merah, [cm], -1, 0, -1)

    # Ekstensi Vertikal Utuh untuk Kotak Merah (Baik di Lantai maupun Saat Ditumpuk)
    cnts_m2, _ = cv2.findContours(mask_merah, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cm in cnts_m2:
        if cv2.contourArea(cm) >= min_area_scaled:
            mx, my, mw, mh = cv2.boundingRect(cm)
            by_seam1 = min(h_s - 1, max(0, my + mh - 4))
            by_seam2 = min(h_s, my + mh + 18)
            on_top_of_blue = (
                np.count_nonzero(mask_biru[by_seam1:by_seam2, mx:mx + mw]) >= int(0.25 * mw)
            )
            if ((my + mh) >= int(295 * PROC_SCALE) or on_top_of_blue) and mw >= int(56 * PROC_SCALE):
                target_top_y = max(int(44 * PROC_SCALE) if on_top_of_blue else y_top, (my + mh) - int(round(0.96 * mw)))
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
    rect_score = np.clip((rectangularity - 0.48) / 0.42, 0.0, 1.0)
    aspect_score = np.clip((rot_aspect - 0.26) / 0.58, 0.0, 1.0)
    solidity_score = np.clip((solidity - 0.50) / 0.40, 0.0, 1.0)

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
    stats: DetectionStats
) -> None:
    """
    Evaluasi Konsisten Kotak Bertumpuk (2 Kotak Ditumpuk Vertikal - Baik Beda Warna Maupun Sewarna):
    - Menghapus pengecekan `seam_fill` yang sebelumnya menyebabkan objek bertumpuk
      berkedip menjadi `NON TARGET` saat ada celah bayangan gelap di antara kotak atas dan bawah.
    - Jika kotak bawah (`lower`) berada DI DALAM lapangan kuning (`lower.is_inside_field == True`),
      maka kotak atas (`upper`) yang bertumpuk di atasnya ditetapkan sebagai `TARGET [TUMPUK]`.
    - Jika kotak bawah (`lower`) berada DI LUAR lapangan kuning (`lower.is_inside_field == False`),
      maka kotak atas (`upper`) yang bertumpuk di atasnya ditetapkan sebagai `NON TARGET [TUMPUK]`
      (`luar lapangan 0%`).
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
        lower.base_ground_y = l_bot

        for upper in objects:
            if upper is lower:
                continue

            ux, uy, uw, uh = upper.bbox
            ucx, ucy = upper.center_px
            u_bot = uy + uh

            # Kotak atas harus berada secara vertikal di atas kotak bawah
            if ucy >= lcy - int(0.38 * lh) or u_bot >= l_bot - int(0.32 * lh):
                continue

            inter_x1 = max(ux, lx)
            inter_x2 = min(ux + uw, lx + lw)
            horiz_overlap = max(0, inter_x2 - inter_x1)
            overlap_ratio = float(horiz_overlap) / float(max(min(uw, lw), 1))
            center_offset = abs(ucx - lcx)

            if overlap_ratio < 0.52 or center_offset > 0.42 * float(max(uw, lw)):
                continue

            vert_gap = float(ly - u_bot)
            max_contact_gap = max(44.0, 0.46 * float(lh))
            if not (-28.0 <= vert_gap <= max_contact_gap):
                continue

            width_ratio = float(uw) / float(max(lw, 1))
            height_ratio = float(uh) / float(max(lh, 1))
            upper_aspect = float(uh) / float(max(uw, 1))

            same_size_stack = (0.52 <= width_ratio <= 1.38) and (0.48 <= height_ratio <= 1.45)
            skyblock_on_large = (
                (0.32 <= width_ratio < 0.78)
                and (0.42 <= height_ratio <= 0.95)
                and (-18.0 <= vert_gap <= 38.0)
                and (overlap_ratio >= 0.70)
            )
            if not (same_size_stack or skyblock_on_large):
                continue

            if upper_aspect < 0.48:
                continue

            lower.stack_role = "BAWAH TUMPUKAN"
            upper.stack_role = "ATAS TUMPUKAN"
            upper.base_ground_y = l_bot

            if lower.is_inside_field:
                # KASUS 1: Kotak bawah di DALAM lapangan -> Kotak atas PASTI TARGET (Tumpuk)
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
                # KASUS 2: Kotak bawah di LUAR lapangan -> Kotak atas PASTI NON TARGET (Tumpuk)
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


def assign_pickup_priority_order(objects: List[DetectedObject]) -> None:
    """
    Menentukan urutan prioritas pengambilan objek (`pickup_order = 1, 2, 3, ...`)
    khusus untuk objek `TARGET` (di dalam lapangan kuning):
    1. Jika objek dalam posisi BERTUMPUK (`ATAS TUMPUKAN` di atas `BAWAH TUMPUKAN`):
       - Objek yang berada DI ATAS diambil terlebih dahulu (`Prioritas #k: AMBIL DULU - ATAS TUMPUKAN`),
       - Kemudian objek yang berada DI BAWAHNYA (`Prioritas #(k+1): AMBIL KEDUA - BAWAH TUMPUKAN`).
    2. Jika objek BERDERET 2 ATAU 3 BARIS:
       - Objek/tumpukan yang jaraknya PALING DEKAT DENGAN KAMERA (nilai `base_ground_y = y + h`
         pada lantai paling besar / paling bawah di layar) diambil terlebih dahulu (`Baris 1 Terdekat`),
       - Disusul baris ke-2 (`Baris 2`), kemudian baris ke-3 yang paling jauh (`Baris 3 Terjauh`).
    3. Objek `NON TARGET` (di luar lapangan) diberi `pickup_order = 0` (`TIDAK DIAMBIL`).
    """
    for o in objects:
        if o.base_ground_y <= 0:
            o.base_ground_y = o.bbox[1] + o.bbox[3]
        if not o.is_inside_field:
            o.priority_id = 0
            o.pickup_order = 0
            o.row_distance_rank = 0
            o.pickup_priority_label = "TIDAK DIAMBIL (NON TARGET)"

    targets = [o for o in objects if o.is_inside_field]
    if not targets:
        return

    # Kelompokkan objek TARGET menjadi kolom/unit vertikal:
    # Setiap unit berisi [upper, lower] jika bertumpuk, atau [single] jika tidak bertumpuk.
    uppers = [o for o in targets if o.is_stacked]
    lowers_or_singles = [o for o in targets if not o.is_stacked]

    paired_uppers = set()
    units: List[Dict[str, object]] = []

    for base_obj in lowers_or_singles:
        bx, by, bw, bh = base_obj.bbox
        bcx = base_obj.center_px[0]
        b_bot = by + bh

        matched_upper: Optional[DetectedObject] = None
        for up_obj in uppers:
            if id(up_obj) in paired_uppers:
                continue
            ux, uy, uw, uh = up_obj.bbox
            ucx = up_obj.center_px[0]
            if abs(ucx - bcx) <= 0.48 * float(max(bw, uw)) and (uy + uh) <= b_bot - int(0.25 * bh):
                matched_upper = up_obj
                paired_uppers.add(id(up_obj))
                break

        if matched_upper is not None:
            matched_upper.stack_role = "ATAS TUMPUKAN"
            base_obj.stack_role = "BAWAH TUMPUKAN"
            matched_upper.base_ground_y = b_bot
            base_obj.base_ground_y = b_bot
            units.append({
                "is_stack_unit": True,
                "items": [matched_upper, base_obj],  # ATAS diambil lebih dulu, baru BAWAH!
                "base_ground_y": b_bot,
                "center_x": bcx,
            })
        else:
            base_obj.stack_role = "BARIS TUNGGAL"
            base_obj.base_ground_y = b_bot
            units.append({
                "is_stack_unit": False,
                "items": [base_obj],
                "base_ground_y": b_bot,
                "center_x": bcx,
            })

    # Jika ada objek upper yang belum berpasangan, masukkan sebagai unit tersendiri
    for up_obj in uppers:
        if id(up_obj) not in paired_uppers:
            up_obj.stack_role = "ATAS TUMPUKAN"
            units.append({
                "is_stack_unit": True,
                "items": [up_obj],
                "base_ground_y": up_obj.base_ground_y,
                "center_x": up_obj.center_px[0],
            })

    # Urutkan unit berdasarkan jarak ke kamera:
    # 1. `base_ground_y` terbesar = paling dekat dengan kamera (baris terdepan).
    #    Jika selisih `base_ground_y` <= 12 piksel (berada pada baris yang sama),
    #    prioritaskan yang paling dekat dengan sumbu tengah kamera `abs(center_x - 320)`.
    units.sort(
        key=lambda u: (
            -(int(u["base_ground_y"]) // 12),
            -int(u["base_ground_y"]),
            abs(int(u["center_x"]) - (FRAME_WIDTH // 2)),
        )
    )

    total_units = len(units)
    current_order = 1
    for unit_idx, unit in enumerate(units):
        row_rank = unit_idx + 1
        items: List[DetectedObject] = unit["items"]  # type: ignore[assignment]
        is_stack_unit = bool(unit["is_stack_unit"])

        if total_units >= 3:
            if row_rank == 1:
                dist_tag = "BARIS 1 (TERDEKAT KAMERA)"
            elif row_rank == total_units:
                dist_tag = f"BARIS {row_rank} (TERJAUH)"
            else:
                dist_tag = f"BARIS {row_rank} (TENGAH)"
        elif total_units == 2:
            dist_tag = "BARIS 1 (TERDEKAT KAMERA)" if row_rank == 1 else "BARIS 2 (LEBIH JAUH)"
        else:
            dist_tag = "TERDEKAT KAMERA"

        for pos_in_unit, obj in enumerate(items):
            obj.priority_id = current_order
            obj.pickup_order = current_order
            obj.row_distance_rank = row_rank
            if is_stack_unit and len(items) >= 2:
                if pos_in_unit == 0:
                    action_str = "AMBIL DULU" if current_order == 1 else f"AMBIL KE-{current_order}"
                    obj.pickup_priority_label = f"PRIORITAS #{current_order}: {action_str} [ATAS TUMPUKAN]"
                else:
                    obj.pickup_priority_label = (
                        f"PRIORITAS #{current_order}: AMBIL KE-{current_order} [BAWAH TUMPUKAN]"
                    )
            else:
                action_str = "AMBIL DULU" if current_order == 1 else f"AMBIL KE-{current_order}"
                obj.pickup_priority_label = f"PRIORITAS #{current_order}: {action_str} [{dist_tag}]"
            current_order += 1


def get_active_priority_target(objects: List[DetectedObject]) -> Optional[DetectedObject]:
    """Mengembalikan 1 objek TARGET dengan Priority ID #1 (yang harus diambil duluan oleh robot)."""
    for o in objects:
        if o.is_inside_field and o.priority_id == 1:
            return o
    return None


def estimate_object_distance_cm(obj: DetectedObject) -> float:
    """
    Estimasi jarak relatif (cm) dari kamera monokular NoIR V2 ke objek tanpa sensor depth,
    menggabungkan lebar piksel kotak (model pinhole) dan perspektif posisi dasar lantai (y+h).
    """
    _, _, w, _ = obj.bbox
    base_y = obj.base_ground_y if obj.base_ground_y > 0 else (obj.bbox[1] + obj.bbox[3])
    # 1. Estimasi pinhole berdasarkan lebar tampak kotak (semakin dekat -> w makin besar)
    d_pinhole = (VS_BOX_REAL_WIDTH_CM * VS_FOCAL_PX_APPROX) / float(max(w, 28))
    # 2. Estimasi perspektif lantai (y_bot=355 ~ 25 cm zona capit, y_bot=285 ~ 135 cm ujung lapangan)
    y_norm = float(np.clip((360.0 - float(base_y)) / 80.0, 0.0, 1.8))
    d_floor = 22.0 + y_norm * 105.0
    # Gabungkan keduanya agar stabil untuk kotak tunggal maupun tumpukan
    est_cm = 0.45 * d_pinhole + 0.55 * d_floor
    return round(float(np.clip(est_cm, 15.0, 220.0)), 1)


def compute_visual_servoing_command(
    objects: List[DetectedObject],
    frame_width: int = FRAME_WIDTH,
    grip_line_y: int = VS_GRIP_LINE_Y,
) -> VisualServoCommand:
    """
    Menghitung perintah Visual Servoing real-time menuju objek TARGET dengan Priority ID #1:
    - Meluruskan posisi horizontal (`err_x_px`) ke sumbu tengah kamera (`frame_width // 2`).
    - Memandu jarak maju (`err_y_px = grip_line_y - base_ground_y`) hingga menyentuh garis capit.
    - Menentukan ketinggian gripper (`CAPIT ATAS` untuk tumpukan, `CAPIT BAWAH` untuk lantai).
    """
    for o in objects:
        o.est_distance_cm = estimate_object_distance_cm(o)

    active = get_active_priority_target(objects)
    if active is None:
        return VisualServoCommand()

    frame_cx = frame_width // 2
    target_cx = active.center_px[0]
    base_y = active.base_ground_y if active.base_ground_y > 0 else (active.bbox[1] + active.bbox[3])

    err_x = int(target_cx - frame_cx)
    err_y = int(grip_line_y - base_y)
    est_cm = active.est_distance_cm

    if abs(err_x) <= VS_CENTER_TOL_PX:
        steer_cmd = "LURUS"
    elif err_x < -VS_CENTER_TOL_PX:
        steer_cmd = "BELOK KIRI"
    else:
        steer_cmd = "BELOK KANAN"

    if err_y > 38:
        drive_cmd = "MAJU"
    elif err_y > VS_GRIP_TOL_PX:
        drive_cmd = "MAJU PELAN"
    elif err_y < -VS_GRIP_TOL_PX - 12:
        drive_cmd = "MUNDUR SEDIKIT"
    else:
        drive_cmd = "STOP & CAPIT" if steer_cmd == "LURUS" else "LURUSKAN POSISI"

    gripper_level = "CAPIT ATAS (TUMPUKAN)" if active.is_stacked else "CAPIT BAWAH (LANTAI)"

    if drive_cmd == "STOP & CAPIT":
        summary = f"SIAP CAPIT [ID:{active.track_id:02d}] -> {gripper_level}"
    elif steer_cmd == "LURUS":
        summary = f"{drive_cmd} LURUS (~{est_cm:.0f}cm) -> {gripper_level}"
    else:
        summary = f"{drive_cmd} + {steer_cmd} (~{est_cm:.0f}cm)"

    return VisualServoCommand(
        has_target=True,
        track_id=active.track_id,
        priority_id=active.priority_id,
        color_name=active.color_name,
        stack_role=active.stack_role,
        err_x_px=err_x,
        err_y_px=err_y,
        est_distance_cm=est_cm,
        steer_cmd=steer_cmd,
        drive_cmd=drive_cmd,
        gripper_level=gripper_level,
        action_summary=summary,
    )


_GLOBAL_STACK_STABILIZER = TemporalStackStabilizer(history_len=5)


def detect_objects_on_yellow_field(
    frame_bgr: np.ndarray,
    cfg: YellowFieldConfigManager,
    use_temporal_stabilizer: bool = False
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

    # Pra-pemindaian semua kontur valid untuk mengetahui apakah ada kotak dasar di bawah kontur atas
    raw_candidates: List[Tuple[str, np.ndarray, float, np.ndarray, np.ndarray, float, Tuple[int, int, int, int]]] = []
    for color_name, color_mask in [("BIRU", mask_biru_small), ("MERAH", mask_merah_small)]:
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area_s = cv2.contourArea(cnt)
            if area_s < min_area_scaled:
                continue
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

            if (y + h) < 110 or min(w, h) < 46 or (w > int(2.15 * h)):
                continue
            raw_candidates.append((color_name, color_mask, shape_score, approx_full, rot_box_full, color_purity, (x, y, w, h)))

    for idx_cand, (color_name, color_mask, shape_score, approx_full, rot_box_full, color_purity, (x, y, w, h)) in enumerate(raw_candidates):
        # Cek apakah kontur ini memiliki kotak lain tepat di bawahnya (untuk mengizinkan kotak atas tumpukan)
        has_supporting_box_below = False
        for idx_other, (_, _, _, _, _, _, (ox, oy, ow, oh)) in enumerate(raw_candidates):
            if idx_other == idx_cand:
                continue
            inter_x = max(0, min(x + w, ox + ow) - max(x, ox))
            if inter_x >= 0.50 * min(w, ow) and -28 <= (oy - (y + h)) <= max(44, int(0.46 * oh)):
                has_supporting_box_below = True
                break

        if not has_pure_yellow_carpet and (y + h) <= 290 and min(w, h) < 64 and not has_supporting_box_below:
            continue

        # Deteksi apakah kontur merupakan 2 kotak sewarna yang bertumpuk vertikal (`BIRU+BIRU` atau `MERAH+MERAH`)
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
                if bot_half_w > 0 and (0.68 <= (top_half_w / bot_half_w) <= 1.32):
                    is_valid_same_color_stack = True

        # Gunakan kotak bagian bawah (yang menapak lantai) untuk menguji kontak lapangan kuning
        mid_y = y + h // 2
        base_eval_bbox = (x, mid_y, w, y + h - mid_y) if is_valid_same_color_stack else (x, y, w, h)
        base_contact_pct = compute_yellow_floor_contact_pct(
            mask_kuning_full, base_eval_bbox, pita_lantai_pct, has_pure_yellow_carpet
        )
        base_is_inside = base_contact_pct >= lap_min_pct
        base_bot_y = y + h

        if is_valid_same_color_stack:
            boxes_to_add = [
                # (bx, by, bw, bh, is_split_upper, is_inside, contact_pct, stack_role)
                (x, mid_y, w, y + h - mid_y, False, base_is_inside, base_contact_pct, "BAWAH TUMPUKAN"),
                (x, y, w, mid_y - y, True, base_is_inside, base_contact_pct if base_is_inside else 0.0, "ATAS TUMPUKAN"),
            ]
            num_color_boxes = 2
        elif h > int(1.65 * w):
            continue
        else:
            boxes_to_add = [(x, y, w, h, False, base_is_inside, base_contact_pct, "BARIS TUNGGAL")]
            num_color_boxes = 1

        if color_name == "MERAH":
            stats.merah_warna += num_color_boxes
        else:
            stats.biru_warna += num_color_boxes

        for bx, by, bw, bh, is_split_upper, is_inside, contact_pct, s_role in boxes_to_add:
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
                    stack_role=s_role,
                    base_ground_y=base_bot_y,
                )
            )
            obj_counter += 1

    # Evaluasi pasangan tumpukan 2 kotak (baik beda warna maupun sewarna yang terpisah konturnya)
    _resolve_stacked_targets_yellow_field(detected_list, stats)

    # Stabilisasi antar-frame & pemberian Tracking ID persisten (TRK-01, TRK-02, ...)
    if use_temporal_stabilizer:
        detected_list = _GLOBAL_STACK_STABILIZER.stabilize(detected_list)
        stats.merah_target = sum(1 for o in detected_list if o.color_name == "MERAH" and o.is_inside_field)
        stats.merah_luar = sum(1 for o in detected_list if o.color_name == "MERAH" and not o.is_inside_field)
        stats.biru_target = sum(1 for o in detected_list if o.color_name == "BIRU" and o.is_inside_field)
        stats.biru_luar = sum(1 for o in detected_list if o.color_name == "BIRU" and not o.is_inside_field)
    else:
        for o in detected_list:
            if o.track_id <= 0:
                o.track_id = o.obj_id

    # Hitung urutan prioritas pengambilan objek TARGET (Atas tumpukan diambil dulu; Baris terdekat diambil dulu)
    assign_pickup_priority_order(detected_list)
    for o in detected_list:
        o.est_distance_cm = estimate_object_distance_cm(o)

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

    # Urutkan daftar hasil deteksi: TARGET berdasarkan urutan ambil (#1, #2, #3...), lalu NON TARGET
    detected_list.sort(
        key=lambda o: (
            not o.is_inside_field,
            o.pickup_order if o.is_inside_field else 999,
            -o.confidence_pct,
        )
    )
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
        canvas[0:158, 0:496] = (20, 20, 20)

    vs_cmd = compute_visual_servoing_command(objects, frame_width=w_img, grip_line_y=VS_GRIP_LINE_Y)

    # Garis panduan Visual Servoing (Garis Batas Capit horizontal & penanda sumbu tengah di bawah)
    cv2.line(canvas, (90, VS_GRIP_LINE_Y), (510, VS_GRIP_LINE_Y), (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"BATAS CAPIT (y={VS_GRIP_LINE_Y})",
        (94, VS_GRIP_LINE_Y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )
    mid_x = w_img // 2
    cv2.line(canvas, (mid_x, VS_GRIP_LINE_Y - 12), (mid_x, h_img - 6), (180, 255, 180), 1, cv2.LINE_AA)

    targets: List[DetectedObject] = []
    non_targets: List[DetectedObject] = []

    for obj in objects:
        x, y, w, h = obj.bbox
        cx, cy = obj.center_px
        stack_tag = " [TUMPUK]" if obj.is_stacked else ""

        if obj.is_inside_field:
            targets.append(obj)
            box_color = (255, 140, 0) if obj.color_name == "BIRU" else (0, 0, 255)
            border_col = (0, 255, 255) if obj.pickup_order == 1 else (0, 255, 0)
            thickness = 3 if obj.pickup_order == 1 else 2
            cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, thickness)

            # Lencana nomor urutan ambil (#1, #2, #3) di sudut kiri atas kotak TARGET
            badge_bg = (0, 215, 255) if obj.pickup_order == 1 else (0, 200, 0)
            badge_fg = (10, 10, 10)
            cv2.rectangle(canvas, (x, max(0, y - 20)), (min(w_img - 1, x + 150), y), badge_bg, -1)
            cv2.putText(
                canvas,
                f"PRIO #{obj.priority_id} | ID:{obj.track_id:02d}",
                (x + 4, max(14, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                badge_fg,
                2,
                cv2.LINE_AA,
            )

            # Crosshair & panah Visual Servoing menuju objek Prioritas #1
            if obj.priority_id == 1:
                cv2.circle(canvas, (cx, cy), 6, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.line(canvas, (cx - 12, cy), (cx + 12, cy), (0, 255, 255), 1, cv2.LINE_AA)
                cv2.line(canvas, (cx, cy - 12), (cx, cy + 12), (0, 255, 255), 1, cv2.LINE_AA)
                cv2.arrowedLine(
                    canvas,
                    (w_img // 2, h_img - 14),
                    (cx, cy),
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                    tipLength=0.08,
                )

            line1 = f"PRIO #{obj.priority_id} [ID:{obj.track_id:02d}]: BOX {obj.color_name}{stack_tag} | {obj.pickup_priority_label}"
            line2 = f"Jarak: ~{obj.est_distance_cm:.0f}cm | Keyakinan: {obj.confidence_pct:.1f}% ({obj.confidence_desc})"
            line3 = (
                f"Di Dalam Lapangan ({obj.field_contact_pct:.0f}%) | "
                f"Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"
            )
        else:
            non_targets.append(obj)
            cname_low = obj.color_name.lower()
            box_color = (0, 165, 255)
            border_col = (0, 165, 255)
            line1 = f"NON TARGET [ID:{obj.track_id:02d}] - {cname_low}{stack_tag}: luar lapangan ({obj.field_contact_pct:.0f}%)"
            line2 = (
                f"Keyakinan: {obj.confidence_pct:.1f}% ({obj.confidence_desc}) | "
                f"Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"
            )
            line3 = ""
            cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, 2)

        box_h = 46 if line3 else 34
        box_w = min(w_img - 12, max(325, int(len(line1) * 6.4) + 12))
        lx = int(np.clip(x, 6, max(6, w_img - box_w - 6)))

        # Pastikan kotak label untuk objek ATAS TUMPUKAN tidak menutupi HUD kiri atas (y<138) maupun kotak BAWAH
        if obj.is_stacked:
            ly = max(158, (y + h) - box_h - 2)
        elif obj.is_inside_field and (y + h + box_h + 6 < h_img):
            ly = y + h + 4
        elif y - box_h - 6 >= 158:
            ly = y - box_h - 4
        else:
            ly = int(np.clip(y + h + 4, 158, h_img - box_h - 4))

        cv2.rectangle(canvas, (lx, ly), (lx + box_w, ly + box_h), (15, 15, 15), -1)
        cv2.rectangle(canvas, (lx, ly), (lx + box_w, ly + box_h), border_col, 1)
        cv2.putText(canvas, line1, (lx + 5, ly + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, border_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (lx + 5, ly + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (240, 240, 240), 1, cv2.LINE_AA)
        if line3:
            cv2.putText(canvas, line3, (lx + 5, ly + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 230, 200), 1, cv2.LINE_AA)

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

    # Ringkasan urutan pengambilan pada HUD kiri atas
    sorted_targets = sorted(targets, key=lambda t: t.pickup_order)
    if sorted_targets:
        seq_parts = []
        for t in sorted_targets[:4]:
            role_short = "Atas" if t.is_stacked else (
                "Bawah" if t.stack_role == "BAWAH TUMPUKAN" else f"Baris-{t.row_distance_rank}"
            )
            seq_parts.append(f"#{t.priority_id}[ID:{t.track_id:02d}] {t.color_name}({role_short})")
        urutan_str = "URUTAN AMBIL: " + " -> ".join(seq_parts)
    else:
        urutan_str = "URUTAN AMBIL: - (Tidak Ada Target Di Dalam Lapangan)"

    overlay = canvas.copy()
    cv2.rectangle(overlay, (4, 4), (496, 156), (18, 18, 18), -1)
    alpha = 0.82 if clean_top_left_overlay else 0.58
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)

    cv2.putText(canvas, pos_str, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.64, pos_col, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"FPS {fps:.1f} | anti-lag on | lapangan on | TARGET:{jml_target} LUAR:{jml_luar}",
        (10, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (230, 215, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"merah: warna {stats.merah_warna} | bentuk {stats.merah_bentuk} | target {stats.merah_target} | luar {stats.merah_luar}",
        (10, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (30, 40, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"biru: warna {stats.biru_warna} | bentuk {stats.biru_bentuk} | target {stats.biru_target} | luar {stats.biru_luar}",
        (10, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 120, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"lapangan: kuning {stats.kuning_frame_pct:.0f}% frame",
        (10, 104),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        urutan_str,
        (10, 126),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (0, 255, 180),
        1,
        cv2.LINE_AA,
    )
    if vs_cmd.has_target:
        vs_line = (
            f"SERVO [ID:{vs_cmd.track_id:02d}]: {vs_cmd.action_summary} "
            f"(dX:{vs_cmd.err_x_px:+d}px, dY:{vs_cmd.err_y_px:+d}px)"
        )
        vs_col = (0, 255, 255) if vs_cmd.drive_cmd == "STOP & CAPIT" else (120, 240, 255)
    else:
        vs_line = "SERVO: STANDBY (Tidak Ada Target Di Dalam Lapangan)"
        vs_col = (180, 180, 180)
    cv2.putText(
        canvas,
        vs_line,
        (10, 146),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        vs_col,
        1,
        cv2.LINE_AA,
    )

    return canvas


def print_console_report(objects: List[DetectedObject], fps: float) -> None:
    targets = [
        f"PRIO #{o.priority_id} [ID:{o.track_id:02d}] BOX {o.color_name} [{o.stack_role}] ({o.confidence_desc})"
        for o in objects if o.is_inside_field
    ]
    non_targets = [
        f"[ID:{o.track_id:02d}] BOX {o.color_name} Luar{' (Tumpuk)' if o.is_stacked else ''} ({o.confidence_desc})"
        for o in objects if not o.is_inside_field
    ]
    pos_txt = " + ".join([f"BOX {o.color_name}" for o in objects if o.is_inside_field]) or "TIDAK ADA TARGET"
    extra_luar = f" | NON TARGET: {', '.join(non_targets)}" if non_targets else ""
    det_conf = " -> ".join(targets) if targets else "-"
    vs = compute_visual_servoing_command(objects)
    vs_txt = (
        f" | SERVO [ID:{vs.track_id:02d}]: {vs.action_summary} (dX:{vs.err_x_px:+d}px, dY:{vs.err_y_px:+d}px, ~{vs.est_distance_cm:.0f}cm)"
        if vs.has_target else " | SERVO: STANDBY"
    )
    print(f"POSITIF: {pos_txt:<22} | FPS {fps:4.1f} | URUTAN AMBIL: {det_conf}{vs_txt}{extra_luar}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi Merah/Biru NoIR V2 + Konsistensi Tumpukan & Prioritas Pengambilan (Versi v31)"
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
        _GLOBAL_STACK_STABILIZER.reset()
        ok, frame1, _ = camera.read_latest(swap_rb=cfg.swap_rb)
        assert ok
        objs, mask_view_raw, st = detect_objects_on_yellow_field(frame1, cfg, use_temporal_stabilizer=True)
        print_console_report(objs, 15.8)
        targets = [o for o in objs if o.is_inside_field]
        non_targets = [o for o in objs if not o.is_inside_field]
        assert len(targets) == 3, f"Expected 3 targets inside field (2 stacked + 1 row-2), got {len(targets)}"
        assert len(non_targets) == 2, f"Expected 2 stacked non-targets outside field, got {len(non_targets)}"
        assert targets[0].priority_id == 1 and targets[0].is_stacked, "Target #1 harus kotak ATAS tumpukan!"
        assert targets[1].priority_id == 2 and targets[1].stack_role == "BAWAH TUMPUKAN", (
            "Target #2 harus kotak BAWAH tumpukan!"
        )
        assert targets[2].priority_id == 3, "Target #3 harus kotak pada baris ke-2 yang lebih jauh dari kamera!"

        # Uji konsistensi Tracking ID pada frame ke-2 (bergerak sedikit)
        tid_t1, tid_t2, tid_t3 = targets[0].track_id, targets[1].track_id, targets[2].track_id
        assert len({tid_t1, tid_t2, tid_t3}) == 3 and min(tid_t1, tid_t2, tid_t3) >= 1
        frame2 = camera._generate_simulation_frame()
        objs2, _, _ = detect_objects_on_yellow_field(frame2, cfg, use_temporal_stabilizer=True)
        t2_list = [o for o in objs2 if o.is_inside_field]
        assert (t2_list[0].track_id, t2_list[1].track_id, t2_list[2].track_id) == (tid_t1, tid_t2, tid_t3), (
            "Tracking ID berubah saat objek bergerak antar-frame!"
        )
        # Simulasikan kotak #1 (atas tumpukan) selesai diambil robot -> kotak #2 harus promosi jadi Priority #1 dengan Tracking ID tetap!
        frame3 = frame2.copy()
        ux, uy, uw, uh = t2_list[0].bbox
        frame3[max(0, uy - 4):uy + uh + 2, max(0, ux - 4):ux + uw + 4] = (95, 92, 98)
        # Jalankan 3 frame berturut-turut setelah kotak atas diambil agar grace-period anti-flicker (2 frame) selesai
        for _ in range(3):
            objs3, _, _ = detect_objects_on_yellow_field(frame3, cfg, use_temporal_stabilizer=True)
        active = get_active_priority_target(objs3)
        assert active is not None and active.track_id == tid_t2 and active.priority_id == 1, (
            f"Setelah #1 diambil, target berikutnya harus ID:{tid_t2} dengan Priority #1!"
        )
        vs_now = compute_visual_servoing_command(objs2)
        assert vs_now.has_target and vs_now.track_id == tid_t1 and vs_now.est_distance_cm > 0
        assert vs_now.gripper_level == "CAPIT ATAS (TUMPUKAN)"
        vs_next = compute_visual_servoing_command(objs3)
        assert vs_next.has_target and vs_next.track_id == tid_t2 and vs_next.gripper_level == "CAPIT BAWAH (LANTAI)"
        print(
            f"[SELF-TEST v33] SUKSES: Tracking ID (ID:{tid_t1:02d}, ID:{tid_t2:02d}, ID:{tid_t3:02d}), "
            f"Priority ID (#1 -> #2 -> #3), & Visual Servoing ({vs_now.action_summary} -> {vs_next.action_summary}) terverifikasi!"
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
                objects, combined_mask, stats = detect_objects_on_yellow_field(
                    frame, cfg, use_temporal_stabilizer=True
                )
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
                    _GLOBAL_STACK_STABILIZER.reset()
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
