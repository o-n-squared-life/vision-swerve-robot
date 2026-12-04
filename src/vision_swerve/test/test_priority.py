"""Uji prioritas pengambilan: urutan, target aktif, dan promosi setelah target diambil."""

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
from vision_swerve.priority import assign_pickup_priority_order, get_active_priority_target  # noqa: E402
from vision_swerve.tracking import _GLOBAL_STACK_STABILIZER  # noqa: E402


class TestPickupPriority(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = YellowFieldConfigManager()
        image = cv2.imread(str(DATA_DIR / "sim_frame_00.png"))
        _GLOBAL_STACK_STABILIZER.reset()
        cls.objects = detect_objects_on_yellow_field(image, cls.cfg, use_temporal_stabilizer=False)[0]

    def test_order_starts_at_one_and_is_contiguous(self):
        orders = sorted(o.pickup_order for o in self.objects if getattr(o, "pickup_order", 0) > 0)
        self.assertEqual(orders, list(range(1, len(orders) + 1)))

    def test_active_target_is_first_priority(self):
        active = get_active_priority_target(self.objects)
        self.assertIsNotNone(active)
        self.assertEqual(active.pickup_order, 1)
        self.assertEqual(active.track_id, 5)

    def test_targets_are_the_first_three_priorities(self):
        targets = [o for o in self.objects if o.pickup_order in (1, 2, 3)]
        self.assertEqual(len(targets), 3)
        self.assertTrue(all("Luar" not in str(o.priority_id) for o in targets))

    def test_priority_is_promoted_after_target_removed(self):
        first = get_active_priority_target(self.objects)
        second_before = next(o for o in self.objects if o.pickup_order == 2)

        remaining = [o for o in self.objects if o.obj_id != first.obj_id]
        assign_pickup_priority_order(remaining)

        self.assertEqual(second_before.pickup_order, 1)
        self.assertIs(get_active_priority_target(remaining), second_before)


if __name__ == "__main__":
    unittest.main()
