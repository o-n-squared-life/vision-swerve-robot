"""Uji estimator jarak: rumus pinhole, klasifikasi ukuran kotak, dan penyaringan EMA."""

import sys
import unittest
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vision_swerve.distance import (  # noqa: E402
    DEFAULT_FOCAL_LENGTH_PX,
    DistanceCalibration,
    DistanceEstimator,
)

EMA_ALPHA = 0.28
JUMP_RESET_CM = 35.0


def raw_cm(width_cm: float, face_px: float, focal_px: float = DEFAULT_FOCAL_LENGTH_PX) -> float:
    """Rumus acuan bebas dari implementasi: D = lebar_asli * f / lebar_piksel_efektif."""
    value = width_cm * focal_px / face_px
    return min(max(value, 10.0), 900.0)


class TestDistanceEstimator(unittest.TestCase):
    def setUp(self):
        self.est = DistanceEstimator(DistanceCalibration(focal_length_px=DEFAULT_FOCAL_LENGTH_PX))
        self.forced35 = DistanceEstimator(
            DistanceCalibration(focal_length_px=DEFAULT_FOCAL_LENGTH_PX, krai_mode_idx=1)
        )

    def test_default_focal_matches_v11_optical_model(self):
        self.assertAlmostEqual(DEFAULT_FOCAL_LENGTH_PX, 753.77, delta=0.5)

    def test_distance_is_inversely_proportional_to_box_width(self):
        near = self.est.estimate(240, 240, 320, 430, "BIRU")
        self.est.reset()
        far = self.est.estimate(120, 120, 320, 300, "BIRU")
        self.assertGreater(far.front_cm, near.front_cm)
        self.assertAlmostEqual(far.front_cm / near.front_cm, raw_cm(35, 120) / raw_cm(35, 240), delta=0.05)

    def test_front_m_is_front_cm_in_metres(self):
        result = self.est.estimate(200, 200, 320, 430, "MERAH")
        self.assertAlmostEqual(result.front_m, round(result.front_cm / 100.0, 2), delta=0.005)

    def test_center_3d_is_half_a_box_beyond_the_front_edge(self):
        result = self.est.estimate(200, 200, 320, 430, "MERAH")
        self.assertAlmostEqual(
            result.center_3d_cm,
            round(result.front_cm + 0.5 * result.object_width_cm, 1),
            delta=0.05,
        )

    def test_big_and_small_box_results_differ_by_size_ratio(self):
        result = self.est.estimate(200, 200, 320, 430, "BIRU")
        self.assertAlmostEqual(result.dist_big_35_cm / result.dist_small_20_cm, 35.0 / 20.0, delta=0.05)

    def test_auto_mode_picks_box_size_from_apparent_width(self):
        big = self.est.estimate(200, 200, 320, 430, "BIRU")
        self.est.reset()
        small = self.est.estimate(60, 60, 320, 430, "BIRU")
        self.assertEqual(big.object_width_cm, 35.0)
        self.assertEqual(small.object_width_cm, 20.0)

    def test_ema_smooths_small_change(self):
        first = self.forced35.estimate(200, 200, 320, 430, "BIRU")
        second = self.forced35.estimate(210, 210, 320, 430, "BIRU")
        raw_second = raw_cm(35, 210)
        expected = (1.0 - EMA_ALPHA) * first.front_cm + EMA_ALPHA * raw_second
        self.assertLess(abs(raw_second - first.front_cm), JUMP_RESET_CM)
        self.assertAlmostEqual(second.front_cm, expected, delta=0.2)

    def test_jump_resets_smoothing(self):
        self.forced35.estimate(200, 200, 320, 430, "BIRU")
        jumped = self.forced35.estimate(60, 60, 320, 430, "BIRU")
        self.assertAlmostEqual(jumped.front_cm, raw_cm(35, 60), delta=0.2)

    def test_reset_clears_history(self):
        self.forced35.estimate(200, 200, 320, 430, "BIRU")
        self.forced35.reset()
        self.assertEqual(self.forced35._ema_dist_by_key, {})
        fresh = self.forced35.estimate(210, 210, 320, 430, "BIRU")
        self.assertAlmostEqual(fresh.front_cm, raw_cm(35, 210), delta=0.2)

    def test_distance_is_clamped_to_sane_bounds(self):
        huge = self.est.estimate(4000, 4000, 320, 430, "BIRU")
        self.assertGreaterEqual(huge.front_cm, 10.0)
        self.est.reset()
        tiny = self.est.estimate(6, 6, 320, 430, "BIRU")
        self.assertLessEqual(tiny.front_cm, 900.0)
        self.assertGreater(tiny.front_cm, huge.front_cm)

    def test_krai_mode_overrides_size_classification(self):
        big = DistanceEstimator(DistanceCalibration(krai_mode_idx=1))
        small = DistanceEstimator(DistanceCalibration(krai_mode_idx=2))
        self.assertEqual(big.classify_krai_box_size(200.0, 430)[0], "Kotak Besar 35x35")
        self.assertEqual(small.classify_krai_box_size(200.0, 430)[0], "Skyblock 20x20")

    def test_zone_and_krai_type_are_reported(self):
        result = self.est.estimate(200, 200, 320, 430, "MERAH")
        self.assertIn(result.krai_type, ("Kotak Besar 35x35", "Skyblock 20x20"))
        self.assertTrue(result.zone)
        self.assertLessEqual(result.front_cm, 260.0)
        self.assertEqual(result.zone, "Normal Akurat (0-2.6m)")


if __name__ == "__main__":
    unittest.main()
