"""Uji transformasi koordinat: homografi lantai dan konvensi tanda REP-103."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vision_swerve.constants import DEFAULT_FIELD_POLYGON_POINTS, FRAME_HEIGHT, FRAME_WIDTH  # noqa: E402
from vision_swerve.transform import CameraMount, FieldGeometry, GroundPlaneProjector  # noqa: E402

ROI = [(100.0, 300.0), (170.0, 250.0), (470.0, 250.0), (540.0, 300.0)]  # kb, kd, knd, knb
BOT_Y = 370  # max(kb.y, knb.y, kd.y + 120) sesuai update()


def make_projector(width_m: float = 1.0, length_m: float = 1.0) -> GroundPlaneProjector:
    geometry = FieldGeometry(
        image_points=np.asarray(ROI, dtype=np.float32),
        field_width_m=width_m,
        field_length_m=length_m,
    )
    return GroundPlaneProjector(geometry, FRAME_WIDTH, FRAME_HEIGHT)


class TestFieldGeometry(unittest.TestCase):
    def test_requires_four_points(self):
        with self.assertRaises(ValueError):
            FieldGeometry.from_polygon(DEFAULT_FIELD_POLYGON_POINTS, 1.0, 1.0)
        geometry = FieldGeometry.from_polygon(ROI, 2.0, 3.0)
        self.assertEqual(geometry.image_points.shape, (4, 2))
        self.assertEqual((geometry.field_width_m, geometry.field_length_m), (2.0, 3.0))

    def test_projector_needs_thirty_something(self):
        geometry = FieldGeometry(np.asarray(ROI, dtype=np.float32), 1.0, 1.0)
        projector = GroundPlaneProjector(geometry, FRAME_WIDTH, FRAME_HEIGHT)
        self.assertIsNotNone(projector.perspective_matrix)
        self.assertGreater(projector.px_per_meter_x, 0.0)
        self.assertGreater(projector.px_per_meter_y, 0.0)


class TestGroundPlaneProjection(unittest.TestCase):
    def setUp(self):
        self.projector = make_projector()

    def test_corners_map_to_field_extent(self):
        self.assertAlmostEqual(self.projector.pixel_to_field(170, 250)[0], 0.0, delta=0.02)
        self.assertAlmostEqual(self.projector.pixel_to_field(170, 250)[1], 0.0, delta=0.02)
        self.assertAlmostEqual(self.projector.pixel_to_field(470, 250)[0], 1.0, delta=0.02)
        self.assertAlmostEqual(self.projector.pixel_to_field(470, 250)[1], 0.0, delta=0.02)
        self.assertAlmostEqual(self.projector.pixel_to_field(100, BOT_Y)[0], 0.0, delta=0.02)
        self.assertAlmostEqual(self.projector.pixel_to_field(100, BOT_Y)[1], 1.0, delta=0.02)
        self.assertAlmostEqual(self.projector.pixel_to_field(540, BOT_Y)[0], 1.0, delta=0.02)
        self.assertAlmostEqual(self.projector.pixel_to_field(540, BOT_Y)[1], 1.0, delta=0.02)

    def test_field_size_scales_with_calibration(self):
        wide = make_projector(width_m=4.0, length_m=3.0)
        self.assertAlmostEqual(wide.pixel_to_field(470, 250)[0], 4.0, delta=0.05)
        self.assertAlmostEqual(wide.pixel_to_field(100, BOT_Y)[1], 3.0, delta=0.05)

    def test_far_pixel_is_farther_than_near_pixel(self):
        near = self.projector.pixel_to_field(320, 360)[1]
        far = self.projector.pixel_to_field(320, 252)[1]
        self.assertLess(far, near)

    def test_is_inside_frame(self):
        self.assertTrue(self.projector.is_inside_frame(0, 0))
        self.assertTrue(self.projector.is_inside_frame(FRAME_WIDTH - 1, FRAME_HEIGHT - 1))
        self.assertFalse(self.projector.is_inside_frame(-1, 10))
        self.assertFalse(self.projector.is_inside_frame(10, FRAME_HEIGHT))


class TestBaseLinkConvention(unittest.TestCase):
    """REP-103: +x depan, +y kiri. Kanan gambar harus menjadi -y pada base_link."""

    def test_sign_convention(self):
        mount = CameraMount()
        x_fwd, y_left = mount.field_to_base_link(0.5, 2.0)
        self.assertAlmostEqual(x_fwd, 2.0, delta=1e-6)
        self.assertAlmostEqual(y_left, -0.5, delta=1e-6)

    def test_mount_offsets_shift_origin(self):
        mount = CameraMount(mount_x_m=0.1, mount_y_m=0.2)
        x_fwd, y_left = mount.field_to_base_link(0.5, 2.0)
        self.assertAlmostEqual(x_fwd, 1.8, delta=1e-6)
        self.assertAlmostEqual(y_left, -0.4, delta=1e-6)

    def test_camera_yaw_rotates_into_robot_frame(self):
        straight = CameraMount()
        left = CameraMount(mount_yaw_rad=math.pi / 2)
        behind = CameraMount(mount_yaw_rad=math.pi)
        self.assertAlmostEqual(straight.field_to_base_link(0.0, 1.0)[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(left.field_to_base_link(0.0, 1.0)[1], 1.0, delta=1e-6)
        self.assertAlmostEqual(behind.field_to_base_link(0.0, 1.0)[0], -1.0, delta=1e-6)

    def test_rotated_camera_maps_straight_ahead_to_front_left(self):
        """Kamera diputar 45 derajat ke kiri: objek tepat di depannya tampak di kiri-depan robot."""
        mount = CameraMount(mount_yaw_rad=math.pi / 4)
        x_fwd, y_left = mount.field_to_base_link(0.0, 1.0)
        self.assertAlmostEqual(x_fwd, math.sqrt(0.5), delta=1e-4)
        self.assertAlmostEqual(y_left, math.sqrt(0.5), delta=1e-4)

    def test_object_on_image_right_is_on_robot_right(self):
        """Kamera menghadap depan: kanan gambar = kanan robot (base_link -y)."""
        self.assertLess(CameraMount().field_to_base_link(1.0, 1.0)[1], 0.0)


if __name__ == "__main__":
    unittest.main()
