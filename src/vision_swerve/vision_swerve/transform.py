"""Transformasi koordinat: piksel kamera -> bidang lantai (meter) -> kerangka robot.

Konvensi kerangka yang dipakai modul ini (didokumentasikan, bukan diasumsikan):

``vision_field`` (2D, bidang lantai, tangan-kanan)
    * ``+x`` ke KANAN gambar kamera;
    * ``+y`` MENJAUH dari kamera (ke dalam lapangan);
    * ``+z`` ke ATAS (tegak lurus lantai).
    Origin = titik tengah tepi-bawah ROI lapangan. Sumbu ``x,y,z`` memenuhi aturan tangan
    kanan (``x`` × ``y`` = ``z``).

``base_link`` (REP-103 / REP-105)
    * ``+x`` ke DEPAN robot, ``+y`` ke KIRI, ``+z`` ke ATAS.

Pemetaan ``vision_field`` -> ``base_link`` (setelah diputar sebesar ``mount_yaw_rad`` milik
kamera terhadap ``base_link`` dan digeser ``mount_x_m`` / ``mount_y_m``)::

    rel_x = field_x - mount_x_m
    rel_y = field_y - mount_y_m
    forward =  rel_y                    # sumbu maju kamera
    left    = -rel_x                    # sumbu kiri kamera (KANAN gambar = KANAN robot)
    base_x = forward * cos(mount_yaw) - left * sin(mount_yaw)
    base_y = forward * sin(mount_yaw) + left * cos(mount_yaw)

Untuk kamera yang menghadap tepat ke depan (``mount_yaw = 0``) ini menjadi
``base_x = field_y`` (jarak di depan robot) dan ``base_y = -field_x``: objek di KANAN
gambar memperoleh ``base_y < 0``, yaitu KANAN robot sesuai REP-103 (``+y`` = kiri).
Gunakan ``mount_x_m``/``mount_y_m`` untuk memindahkan origin ke titik proyeksi kamera
di lantai. Tanda inilah yang diuji ``test/test_transform.py::test_base_link_sign_convention``.

Penting: jarak ``z`` tidak diukur oleh homografi (bidang lantai 2D). Tinggi objek harus
dianggap 0 pada bidang lantai (``ground_px``), bukan titik tengah bounding box.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

FIELD_FRAME_ID = "vision_field"


@dataclass
class FieldGeometry:
    """4 titik ROI pada gambar + ukuran fisik lapangan.

    Urutan titik mengikuti v11: kiri-bawah, kiri-atas, kanan-atas, kanan-bawah.
    """

    image_points: np.ndarray  # (4,2) float32
    field_width_m: float = 1.0
    field_length_m: float = 1.0

    @classmethod
    def from_polygon(cls, polygon: Sequence[Sequence[float]], field_width_m: float = 1.0, field_length_m: float = 1.0) -> "FieldGeometry":
        """Bangun dari poligon 4 titik (urutan seperti :attr:`image_points`)."""
        pts = np.asarray(polygon, dtype=np.float32)
        if pts.shape != (4, 2):
            raise ValueError(f"poligon harus 4 titik (4,2), diterima {pts.shape}")
        return cls(image_points=pts, field_width_m=float(field_width_m), field_length_m=float(field_length_m))


class GroundPlaneProjector:
    """Homografi piksel gambar -> meter bidang lantai (port dari v11 ``_update_perspective_matrix``/``pixel_to_meter``)."""

    def __init__(self, geometry: FieldGeometry, frame_width: int, frame_height: int):
        self.geom = geometry
        self.frame_w = int(frame_width)
        self.frame_h = int(frame_height)
        self.perspective_matrix: Optional[np.ndarray] = None
        self.px_per_meter_x: float = 0.0
        self.px_per_meter_y: float = 0.0
        self.update()

    def update(self) -> None:
        kb, kd, knd, knb = self.geom.image_points
        bot_y = max(int(kb[1]), int(knb[1]), int(kd[1]) + 120)
        src = np.array(
            [
                [float(kb[0]), float(bot_y)],
                [float(kd[0]), float(kd[1])],
                [float(knd[0]), float(knd[1])],
                [float(knb[0]), float(bot_y)],
            ],
            dtype=np.float32,
        )
        dst = np.array(
            [
                [0.0, self.geom.field_length_m],
                [0.0, 0.0],
                [self.geom.field_width_m, 0.0],
                [self.geom.field_width_m, self.geom.field_length_m],
            ],
            dtype=np.float32,
        )
        self.perspective_matrix = cv2.getPerspectiveTransform(src, dst)
        width_px_top = float(np.linalg.norm(src[2] - src[1]))
        width_px_bot = float(np.linalg.norm(src[3] - src[0]))
        height_px_left = float(np.linalg.norm(src[0] - src[1]))
        height_px_right = float(np.linalg.norm(src[3] - src[2]))
        self.px_per_meter_x = max((width_px_top + width_px_bot) / 2.0 / max(self.geom.field_width_m, 0.1), 1.0)
        self.px_per_meter_y = max((height_px_left + height_px_right) / 2.0 / max(self.geom.field_length_m, 0.1), 1.0)

    def pixel_to_field(self, px: float, py: float) -> Tuple[float, float]:
        """(x_m ke kanan, y_m menjauh) pada bidang lantai; dibulatkan 2 desimal seperti v11."""
        if self.perspective_matrix is None:
            raise RuntimeError("perspective_matrix belum dihitung")
        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.perspective_matrix)
        return (round(float(transformed[0][0][0]), 2), round(float(transformed[0][0][1]), 2))

    def is_inside_frame(self, px: float, py: float) -> bool:
        return 0 <= px < self.frame_w and 0 <= py < self.frame_h


@dataclass
class CameraMount:
    """Ekstrinsik kamera terhadap ``base_link`` (harus diukur, tidak ada nilai bawaan yang valid)."""

    mount_x_m: float = 0.0
    mount_y_m: float = 0.0
    mount_yaw_rad: float = 0.0

    def field_to_base_link(self, field_x_m: float, field_y_m: float) -> Tuple[float, float]:
        """Petakan titik lantai ``vision_field`` ke ``(x_fwd, y_left)`` pada ``base_link``."""
        rel_x = field_x_m - self.mount_x_m
        rel_y = field_y_m - self.mount_y_m
        c, s = math.cos(self.mount_yaw_rad), math.sin(self.mount_yaw_rad)
        forward = rel_y          # field +y = menjauh dari kamera = maju
        left = -rel_x            # field +x = kanan gambar = kanan robot = -y pada base_link
        base_x = forward * c - left * s
        base_y = forward * s + left * c
        return (round(base_x, 4), round(base_y, 4))
