"""Estimasi jarak kandidat tunggal (pinhole) untuk kotak KRAI 35x35 cm dan SKYBLOCK 20x20 cm.

Di-port dari ``detection_space.py`` versi v11 ("Kalibrasi Ujung Depan Kotak 190cm / 1,90m")
yang merupakan satu-satunya revisi proyek dengan estimasi jarak nyata. Rumus aslinya:

    D_cm = (Lebar_Asli_Kotak_cm * Focal_Length_px) / Lebar_Piksel_Efektif

Asumsi yang harus dipenuhi sebelum nilai jarak dipakai robot (lihat ``docs/CALIBRATION.md``):

* objek adalah kotak datar (bukan bola/silinder) dengan lebar fisik 35 cm atau 20 cm;
* ``focal_length_px`` sudah dikalibrasi untuk rig kamera yang dipakai (nilai bawaan berasal
  dari kalibrasi penulis di 190 cm, bukan hasil ukur rig ini);
* kamera tidak di-zoom/di-crop (NoIR V2 full-FOV, 640x480, ``ScalerCrop`` penuh).

Modul ini **tidak** menyimpan konfigurasi ke berkas apa pun. Versi v11 menulis ulang berkas
konfigurasi bila versinya tidak cocok (``save_config`` saat mismatch), sehingga menunjuk
``config_lapangan_noir.json`` ke sana akan menimpa kalibrasi v53. Di sini kalibrasi murni
lewat parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Optional, Tuple

import numpy as np

from .constants import FRAME_HEIGHT, FRAME_WIDTH

# --- Basis optik kamera IMX219 NoIR V2 (dari kalibrasi v11) ---------------------
IMX219_HFOV_DEG = 62.2
BASE_OPTICAL_FOCAL_PX = FRAME_WIDTH * 0.5 / math.tan(math.radians(IMX219_HFOV_DEG * 0.5))
# Rasio koreksi rig penulis: (1.75/1.17) * (190/200) -> memetakan 200 cm -> 190 cm.
REAL_LIFE_CALIBRATION_RATIO = 1.75 / 1.17 * (190.0 / 200.0)
DEFAULT_FOCAL_LENGTH_PX = round(BASE_OPTICAL_FOCAL_PX * REAL_LIFE_CALIBRATION_RATIO, 2)

KRAI_BIG_BOX_CM = 35.0
KRAI_SMALL_SKYBLOCK_CM = 20.0
KRAI_MODES = ("AUTO (35x35 & 20x20)", "KOTAK BESAR (35x35cm)", "SKYBLOCK (20x20cm)")
_EMA_ALPHA = 0.28  # v11: smooth = 0.72*prev + 0.28*raw
_JUMP_RESET_CM = 35.0


@dataclass
class DistanceResult:
    """Hasil satu pengukuran jarak untuk satu objek."""

    krai_type: str
    object_width_cm: float
    front_cm: float
    front_m: float
    center_3d_cm: float
    dist_big_35_cm: float
    dist_small_20_cm: float
    angle_deg: float
    zone: str


@dataclass
class DistanceCalibration:
    """Parameter kalibrasi jarak; semuanya dapat diisi dari YAML/parameter ROS 2.

    ``roi_points`` (4 titik: kiri-bawah, kiri-atas, kanan-atas, kanan-bawah) hanya dipakai
    untuk mode AUTO guna memutuskan objek 35 cm vs 20 cm berdasarkan lebar bidang di lantai.
    """

    focal_length_px: float = DEFAULT_FOCAL_LENGTH_PX
    dist_scale_pct: float = 100.0
    front_edge_offset_cm: float = 0.0
    krai_mode_idx: int = 0
    field_width_m: float = 1.0
    field_length_m: float = 1.0
    roi_points: Tuple[Tuple[float, float], ...] = ()
    big_box_cm: float = KRAI_BIG_BOX_CM
    small_box_cm: float = KRAI_SMALL_SKYBLOCK_CM


class DistanceEstimator:
    """Estimator jarak pinhole dengan penyaringan EMA per (warna, ukuran kotak).

    Contoh::

        est = DistanceEstimator(DistanceCalibration(focal_length_px=753.8))
        r = est.estimate(w_px=120, h_px=118, cx_px=320, ground_y_px=430, color_name="BIRU")
        r.front_cm, r.zone
    """

    def __init__(self, calibration: Optional[DistanceCalibration] = None, frame_width: int = FRAME_WIDTH):
        self.cal = calibration or DistanceCalibration()
        self.frame_w = frame_width
        self._ema_dist_by_key: Dict[str, float] = {}
        self.min_detected_cm: Optional[float] = None
        self.max_detected_cm: Optional[float] = None

    # -- geometri bantu ---------------------------------------------------------
    def _field_metrics(self) -> Tuple[float, float, float, float]:
        """(top_y, bot_y, top_width_px, bottom_width_px) dari ``roi_points``."""
        pts = self.cal.roi_points
        if not pts or len(pts) != 4:
            return (100.0, 440.0, 320.0, 520.0)
        kb, kd, knd, knb = pts
        top_y = float((kd[1] + knd[1]) * 0.5)
        bot_y = float(max((kb[1] + knb[1]) * 0.5, top_y + 30.0))
        top_w = max(float(knd[0] - kd[0]), 40.0)
        bot_w = max(float(knb[0] - kb[0]), 40.0)
        return (top_y, bot_y, top_w, bot_w)

    def _compute_true_cube_face_px(self, w_px: int, h_px: int, rot_box_pts: Optional[np.ndarray] = None) -> float:
        """Lebar muka kubus yang benar (kompensasi tampak miring). Rumus v11."""
        raw_face_px = float(max(w_px, min(w_px, h_px) * 0.94))
        return max(raw_face_px, 4.0)

    def classify_krai_box_size(self, eff_face_px: float, ground_y_px: int) -> Tuple[str, float]:
        """Tentukan 35x35 cm vs 20x20 cm (hanya bermakna untuk mode AUTO)."""
        if self.cal.krai_mode_idx == 1:
            return ("Kotak Besar 35x35", self.cal.big_box_cm)
        if self.cal.krai_mode_idx == 2:
            return ("Skyblock 20x20", self.cal.small_box_cm)
        top_y, bot_y, top_w, bot_w = self._field_metrics()
        ratio = float(np.clip((float(ground_y_px) - top_y) / max(bot_y - top_y, 1.0), -1.8, 2.5))
        expected_field_px = max(float(top_w) + ratio * float(bot_w - top_w), 45.0)
        est_width_cm = eff_face_px / expected_field_px * (self.cal.field_width_m * 100.0)
        if est_width_cm >= 26.5:
            return ("Kotak Besar 35x35", self.cal.big_box_cm)
        return ("Skyblock 20x20", self.cal.small_box_cm)

    # -- pengukuran ------------------------------------------------------------
    def estimate(
        self,
        w_px: int,
        h_px: int,
        cx_px: int,
        ground_y_px: int,
        color_name: str,
        rot_box_pts: Optional[np.ndarray] = None,
    ) -> DistanceResult:
        """Hitung jarak ke ujung depan kotak (cm & m) dan ke pusat 3D-nya."""
        eff_face_px = self._compute_true_cube_face_px(w_px, h_px, rot_box_pts)
        krai_type, active_w_cm = self.classify_krai_box_size(eff_face_px, ground_y_px)
        eff_focal = self.cal.focal_length_px * (float(self.cal.dist_scale_pct) / 100.0)
        raw_big = float(np.clip(self.cal.big_box_cm * eff_focal / eff_face_px + self.cal.front_edge_offset_cm, 10.0, 900.0))
        raw_small = float(np.clip(self.cal.small_box_cm * eff_focal / eff_face_px + self.cal.front_edge_offset_cm, 8.0, 650.0))
        raw_active = raw_big if active_w_cm >= 30.0 else raw_small
        key = f"{color_name}_{int(active_w_cm)}"
        prev = self._ema_dist_by_key.get(key, raw_active)
        if abs(raw_active - prev) > _JUMP_RESET_CM:
            smooth = raw_active
        else:
            smooth = (1.0 - _EMA_ALPHA) * prev + _EMA_ALPHA * raw_active
        self._ema_dist_by_key[key] = smooth
        front_cm = round(smooth, 1)
        front_m = round(front_cm / 100.0, 2)
        center_cm = round(front_cm + 0.5 * active_w_cm, 1)
        dx_px = float(cx_px) - self.frame_w * 0.5
        angle_deg = round(math.degrees(math.atan2(dx_px, BASE_OPTICAL_FOCAL_PX)), 1)
        if self.min_detected_cm is None or front_cm < self.min_detected_cm:
            self.min_detected_cm = front_cm
        if self.max_detected_cm is None or front_cm > self.max_detected_cm:
            self.max_detected_cm = front_cm
        if front_cm <= 260.0:
            zone = "Normal Akurat (0-2.6m)"
        elif front_cm <= 420.0:
            zone = "Booster Jarak Jauh (2.7-4.2m)"
        else:
            zone = "Jangkauan Ekstrem (>4.2m)"
        return DistanceResult(
            krai_type=krai_type,
            object_width_cm=float(active_w_cm),
            front_cm=front_cm,
            front_m=front_m,
            center_3d_cm=center_cm,
            dist_big_35_cm=round(raw_big, 1),
            dist_small_20_cm=round(raw_small, 1),
            angle_deg=angle_deg,
            zone=zone,
        )

    def calibrate_from_reference(self, eff_face_px: float, ref_distance_cm: float, object_width_cm: float) -> float:
        """Set ``focal_length_px`` dari satu pengukuran referensi (1-klik kalibrasi cara v11).

        ``focal = ref_distance_cm * eff_face_px / object_width_cm``; juga mereset
        ``dist_scale_pct`` ke 100 dan ``front_edge_offset_cm`` ke 0.
        """
        if object_width_cm <= 2.0 or eff_face_px <= 0.0:
            raise ValueError("object_width_cm harus > 2 dan eff_face_px > 0")
        self.cal.focal_length_px = float(ref_distance_cm) * float(eff_face_px) / float(object_width_cm)
        self.cal.dist_scale_pct = 100.0
        self.cal.front_edge_offset_cm = 0.0
        self._ema_dist_by_key.clear()
        return self.cal.focal_length_px

    def range_limits_cm(self, min_side_px: float = 34.0, max_fov_px: float = 460.0) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Batas jarak yang masih terdeteksi untuk masing-masing ukuran kotak (rumus v11)."""
        eff_focal = self.cal.focal_length_px * (float(self.cal.dist_scale_pct) / 100.0)
        big = (round(self.cal.big_box_cm * eff_focal / max_fov_px, 0), round(self.cal.big_box_cm * eff_focal / min_side_px, 0))
        small = (round(self.cal.small_box_cm * eff_focal / max_fov_px, 0), round(self.cal.small_box_cm * eff_focal / min_side_px, 0))
        return (big, small)

    def reset(self) -> None:
        self._ema_dist_by_key.clear()
        self.min_detected_cm = None
        self.max_detected_cm = None
