"""Uji pipa pemrosesan: kontrak VisionResult, gating keluaran opsional, dan step()."""

import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vision_swerve.camera import ThreadedCameraStream  # noqa: E402
from vision_swerve.config import YellowFieldConfigManager  # noqa: E402
from vision_swerve.constants import FRAME_HEIGHT, FRAME_WIDTH  # noqa: E402
from vision_swerve.distance import DistanceCalibration, DistanceEstimator  # noqa: E402
from vision_swerve.pipeline import VisionPipeline, VisionResult  # noqa: E402
from vision_swerve.transform import CameraMount, FieldGeometry  # noqa: E402

ROI = [(100.0, 300.0), (170.0, 250.0), (470.0, 250.0), (540.0, 300.0)]
FRAME = None


def frame() -> np.ndarray:
    global FRAME
    if FRAME is None:
        FRAME = cv2.imread(str(DATA_DIR / "sim_frame_00.png"))
    return FRAME.copy()


def make_pipeline(**kwargs) -> VisionPipeline:
    return VisionPipeline(cfg=YellowFieldConfigManager(), **kwargs)


class TestProcessContract(unittest.TestCase):
    def test_result_fields_and_target(self):
        pipeline = make_pipeline()
        pipeline.reset_tracking()
        result = pipeline.process(frame(), frame_id=7)
        self.assertIsInstance(result, VisionResult)
        self.assertEqual(result.frame_id, 7)
        self.assertEqual(result.num_objects, 5)
        self.assertTrue(result.has_target)
        self.assertEqual(result.active_target.pickup_order, 1)
        self.assertEqual((result.frame_width, result.frame_height), (FRAME_WIDTH, FRAME_HEIGHT))
        self.assertTrue(result.camera_ok)

    def test_optional_outputs_are_off_by_default(self):
        pipeline = make_pipeline()
        result = pipeline.process(frame())
        self.assertIsNone(result.mask, "mask harus tidak dibuat bila want_mask=False")
        self.assertIsNone(result.debug_frame, "HUD harus tidak dibuat bila draw_hud=False")
        self.assertEqual(result.distances, {})
        self.assertIsNone(result.active_distance)
        self.assertIsNone(pipeline.to_field(result))
        self.assertIsNone(pipeline.mask_view(result))

    def test_hud_and_mask_when_requested(self):
        pipeline = make_pipeline(draw_hud=True, want_mask=True)
        result = pipeline.process(frame())
        self.assertEqual(result.mask.shape, (FRAME_HEIGHT, FRAME_WIDTH))
        self.assertEqual(result.debug_frame.shape, (FRAME_HEIGHT, FRAME_WIDTH, 3))
        self.assertEqual(pipeline.mask_view(result).shape, (FRAME_HEIGHT, FRAME_WIDTH, 3))

    def test_fps_is_measured_after_second_frame(self):
        pipeline = make_pipeline()
        pipeline.process(frame())
        first = pipeline.fps
        time.sleep(0.02)
        pipeline.process(frame())
        self.assertGreater(pipeline.fps, 0.0)
        self.assertLess(pipeline.fps, 60.0, "FPS tidak masuk akal: periksa jendela pengukuran")
        self.assertGreaterEqual(first, 0.0)

    def test_distances_and_field_projection_when_configured(self):
        pipeline = make_pipeline(
            estimator=DistanceEstimator(DistanceCalibration()),
            field_geometry=FieldGeometry(
                image_points=np.asarray(ROI, dtype=np.float32),
                field_width_m=1.0,
                field_length_m=1.0,
            ),
            mount=CameraMount(),
            want_mask=True,
        )
        result = pipeline.process(frame())
        self.assertEqual(set(result.distances), {o.obj_id for o in result.objects})
        self.assertIsNotNone(result.active_distance)
        point = pipeline.to_field(result)
        self.assertIsNotNone(point)
        self.assertIn("base_x_m", point)
        self.assertEqual(point["obj_id"], result.active_target.obj_id)

    def test_empty_detections_do_not_produce_target(self):
        blank = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 0, dtype=np.uint8)
        pipeline = make_pipeline(require_yellow_field=False)
        result = pipeline.process(blank)
        self.assertEqual(result.num_objects, 0)
        self.assertFalse(result.has_target)
        self.assertIsNone(result.active_distance)


class TestStepWithCamera(unittest.TestCase):
    def test_step_returns_result_from_simulation(self):
        camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=True)
        pipeline = make_pipeline(camera=camera)
        try:
            deadline = time.time() + 2.0
            result = None
            while result is None and time.time() < deadline:
                result = pipeline.step()
                if result is None:
                    time.sleep(0.02)
            self.assertIsNotNone(result, "step() tidak pernah mengembalikan hasil")
            self.assertTrue(result.camera_ok)
            self.assertGreater(result.frame_id, 0)
            self.assertGreaterEqual(pipeline.frames_processed, 1)
        finally:
            pipeline.close()
        self.assertIsNone(pipeline.camera)
        self.assertEqual(camera.reconnect_count, 0)

    def test_step_without_camera_raises(self):
        pipeline = make_pipeline()
        with self.assertRaises(RuntimeError):
            pipeline.step()

    def test_process_works_after_close(self):
        camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=True)
        pipeline = make_pipeline(camera=camera)
        pipeline.close()
        result = pipeline.process(frame())
        self.assertEqual(result.num_objects, 5)


if __name__ == "__main__":
    unittest.main()
