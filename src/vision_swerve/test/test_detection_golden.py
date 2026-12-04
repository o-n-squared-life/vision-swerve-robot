"""Uji paritas mutlak terhadap implementasi v53 lama pada citra acuan.

Ini uji terpenting dari refactor: hasil deteksi, prioritas pengambilan, label status,
dan statistik lapangan harus identik dengan v53 lama untuk citra yang sama. Acuan dibaca
dari ``test/data/golden_detections.json`` yang dihasilkan ``test/tools/make_golden.py``.
"""

import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vision_swerve.config import YellowFieldConfigManager  # noqa: E402
from vision_swerve.detection import detect_objects_on_yellow_field  # noqa: E402
from vision_swerve.tracking import _GLOBAL_STACK_STABILIZER  # noqa: E402

FIELDS = (
    "obj_id",
    "color_name",
    "bbox",
    "center_px",
    "ground_px",
    "pickup_order",
    "priority_id",
    "stack_role",
    "label_status",
    "confidence_pct",
    "confidence_desc",
    "color_score_pct",
    "shape_score_pct",
    "field_contact_pct",
    "size_ratio_to_std",
    "is_inside_field",
    "is_stacked",
    "is_tower",
    "tower_desc",
    "row_distance_rank",
    "track_id",
)


def normalise(value):
    """Normalisasi nilai seperti pada generator acuan (tuple/np -> JSON)."""
    if isinstance(value, (tuple, list)):
        return [normalise(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    return value


def object_dict(obj) -> dict:
    out = {}
    for name in FIELDS:
        value = getattr(obj, name, None)
        if value is None:
            continue
        out[name] = normalise(value)
    return out


class TestGoldenParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads((DATA_DIR / "golden_detections.json").read_text(encoding="utf-8"))
        cls.cfg = YellowFieldConfigManager()

    def test_golden_has_three_frames(self):
        self.assertEqual(len(self.golden["frames"]), 3)
        for entry in self.golden["frames"]:
            self.assertEqual(len(entry["stabilizer_off"]["objects"]), 5)

    def test_detections_match_v53(self):
        _GLOBAL_STACK_STABILIZER.reset()
        for entry in self.golden["frames"]:
            image = cv2.imread(str(DATA_DIR / entry["image"]))
            self.assertIsNotNone(image, f"citra acuan hilang: {entry['image']}")

            objects_off, _, stats_off = detect_objects_on_yellow_field(
                image, self.cfg, use_temporal_stabilizer=False
            )
            self.assertEqual(
                [object_dict(o) for o in objects_off],
                entry["stabilizer_off"]["objects"],
                f"deteksi berbeda dari acuan pada {entry['image']}",
            )
            self.assertEqual(
                {k: normalise(v) for k, v in vars(stats_off).items()},
                entry["stabilizer_off"]["stats"],
                f"statistik berbeda dari acuan pada {entry['image']}",
            )

            objects_on, _, stats_on = detect_objects_on_yellow_field(
                image, self.cfg, use_temporal_stabilizer=True
            )
            self.assertEqual(
                [object_dict(o) for o in objects_on],
                entry["stabilizer_on"]["objects"],
                f"deteksi (stabilizer) berbeda dari acuan pada {entry['image']}",
            )
            self.assertEqual(
                {k: normalise(v) for k, v in vars(stats_on).items()},
                entry["stabilizer_on"]["stats"],
            )

    def test_masks_reported_by_detection_are_full_frame(self):
        image = cv2.imread(str(DATA_DIR / self.golden["frames"][0]["image"]))
        _, mask, _ = detect_objects_on_yellow_field(image, self.cfg, use_temporal_stabilizer=False)
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertEqual(mask.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
