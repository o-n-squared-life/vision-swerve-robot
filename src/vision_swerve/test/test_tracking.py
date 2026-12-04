"""Uji pelacakan identitas: kapan ``track_id`` benar-benar identitas, kapan hanya indeks."""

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
from vision_swerve.tracking import _GLOBAL_STACK_STABILIZER  # noqa: E402


def nearest_center(objects, center, tolerance: float = 6.0):
    for obj in objects:
        dx = float(obj.center_px[0]) - center[0]
        dy = float(obj.center_px[1]) - center[1]
        if (dx * dx + dy * dy) ** 0.5 <= tolerance:
            return obj
    return None


class TestTrackingIdentity(unittest.TestCase):
    """Satu kotak dihapus di antara dua frame: identitas harus bertahan hanya dengan stabilizer."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = YellowFieldConfigManager()
        cls.frame0 = cv2.imread(str(DATA_DIR / "sim_frame_00.png"))
        _GLOBAL_STACK_STABILIZER.reset()
        cls.objects0 = detect_objects_on_yellow_field(
            cls.frame0, cls.cfg, use_temporal_stabilizer=False
        )[0]
        cls.victim = next(o for o in cls.objects0 if o.obj_id == 1)
        cls.survivors = [o for o in cls.objects0 if o.obj_id != cls.victim.obj_id]
        x, y, w, h = cls.victim.bbox
        cls.frame1 = cls.frame0.copy()
        cls.frame1[y : y + h + 6, x : x + w + 6] = cls.frame1[5, 5]

    def test_track_id_stable_with_stabilizer(self):
        _GLOBAL_STACK_STABILIZER.reset()
        detect_objects_on_yellow_field(self.frame0, self.cfg, use_temporal_stabilizer=True)
        objects1 = detect_objects_on_yellow_field(
            self.frame1, self.cfg, use_temporal_stabilizer=True
        )[0]

        self.assertEqual(len(objects1), len(self.objects0) - 1)
        self.assertIsNone(nearest_center(objects1, self.victim.center_px))
        for obj0 in self.survivors:
            again = nearest_center(objects1, obj0.center_px)
            self.assertIsNotNone(again, f"objek pada {obj0.center_px} hilang dari frame 1")
            self.assertEqual(
                again.track_id,
                obj0.track_id,
                f"identitas objek di {obj0.center_px} berubah (indeks, bukan identitas)",
            )

    def test_track_id_is_only_an_index_without_stabilizer(self):
        _GLOBAL_STACK_STABILIZER.reset()
        detect_objects_on_yellow_field(self.frame0, self.cfg, use_temporal_stabilizer=False)
        objects1 = detect_objects_on_yellow_field(
            self.frame1, self.cfg, use_temporal_stabilizer=False
        )[0]

        moved = [
            obj0
            for obj0 in self.survivors
            if nearest_center(objects1, obj0.center_px) is not None
            and nearest_center(objects1, obj0.center_px).track_id != obj0.track_id
        ]
        self.assertTrue(
            moved,
            "tanpa stabilizer pun track_id tidak berubah: uji ini tidak lagi membuktikan "
            "perbedaan identitas vs indeks, periksa kembali implementasi track_id",
        )


if __name__ == "__main__":
    unittest.main()
