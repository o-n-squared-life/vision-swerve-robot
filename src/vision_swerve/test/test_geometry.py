"""Uji helper geometri lapangan yang dipakai deteksi dan klasifikasi ukuran."""

import sys
import unittest
from pathlib import Path

import cv2

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vision_swerve.config import YellowFieldConfigManager  # noqa: E402
from vision_swerve.detection import detect_objects_on_yellow_field  # noqa: E402
from vision_swerve.geometry import (  # noqa: E402
    apply_size_criteria_for_skyblock,
    expected_std_box_px_at_y,
)


class TestExpectedStdBoxSize(unittest.TestCase):
    def test_size_increases_as_ground_line_moves_down(self):
        """Semakin bawah garis lantai objek (semakin dekat), ukuran acuan semakin besar."""
        values = [expected_std_box_px_at_y(y) for y in range(200, 441, 40)]
        self.assertTrue(all(v > 0 for v in values))
        for far, near in zip(values, values[1:]):
            self.assertGreater(near, far, f"ukuran acuan tidak naik mendekat: {values}")


class TestSizeCriteriaForSkyblock(unittest.TestCase):
    def test_runs_on_real_detections_without_changing_them_wrongly(self):
        cfg = YellowFieldConfigManager()
        image = cv2.imread(str(DATA_DIR / "sim_frame_00.png"))
        objects, _, stats = detect_objects_on_yellow_field(image, cfg, use_temporal_stabilizer=False)
        before = [(o.obj_id, o.size_ratio_to_std) for o in objects]

        self.assertIsNone(apply_size_criteria_for_skyblock(objects, stats, True, "noir"))

        self.assertEqual(len(objects), len(before))
        self.assertEqual([o.obj_id for o in objects], [b[0] for b in before])
        self.assertTrue(all(isinstance(o.color_name, str) and o.color_name for o in objects))


if __name__ == "__main__":
    unittest.main()
