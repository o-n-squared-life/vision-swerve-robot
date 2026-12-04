"""Uji kamera: bentuk frame simulasi, read_latest, kesehatan, dan pemulihan koneksi."""

import sys
import time
import unittest
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vision_swerve.camera import ThreadedCameraStream  # noqa: E402
from vision_swerve.constants import FRAME_HEIGHT, FRAME_WIDTH  # noqa: E402


def wait_for_frame(camera: ThreadedCameraStream, timeout: float = 2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        ok, frame, frame_id = camera.read_latest()
        if ok:
            return frame, frame_id
        time.sleep(0.02)
    return None, 0


class TestCameraInitialization(unittest.TestCase):
    def test_simulation_frame_shape_and_dtype(self):
        camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=True)
        try:
            frame, frame_id = wait_for_frame(camera)
            self.assertIsNotNone(frame, "tidak ada frame simulasi dalam 2 detik")
            self.assertEqual(frame.shape, (FRAME_HEIGHT, FRAME_WIDTH, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(frame_id, 0)
        finally:
            camera.release()

    def test_read_latest_swap_rb_changes_channel_order(self):
        camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=True)
        try:
            wait_for_frame(camera)
            _, bgr, _ = camera.read_latest(swap_rb=False)
            _, rgb, _ = camera.read_latest(swap_rb=True)
            self.assertTrue(np.array_equal(bgr[:, :, ::-1], rgb))
        finally:
            camera.release()

    def test_frame_id_increases(self):
        camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=True)
        try:
            _, first_id = wait_for_frame(camera)
            time.sleep(0.2)
            _, second_id = wait_for_frame(camera)
            self.assertGreater(second_id, first_id)
        finally:
            camera.release()

    def test_health_flags_without_any_frame(self):
        camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=True)
        try:
            camera._last_frame_time = 0.0
            self.assertEqual(camera.frame_age_s, 0.0)
            self.assertFalse(camera.is_healthy)
        finally:
            camera.release()

    def test_health_true_after_frames(self):
        camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=True)
        try:
            wait_for_frame(camera)
            self.assertTrue(camera.is_healthy)
            self.assertLess(camera.frame_age_s, 1.0)
        finally:
            camera.release()


class TestCameraRecovery(unittest.TestCase):
    """Gangguan aliran frame (kabel lepas) harus memicu buka-ulang perangkat."""

    def test_reconnect_after_repeated_failures(self):
        camera = ThreadedCameraStream(
            FRAME_WIDTH,
            FRAME_HEIGHT,
            camera_index=-1,
            use_simulation=False,
            reconnect_after_s=0.05,
        )
        try:
            # Jangan sentuh perangkat keras nyata pada uji ini: lewati inisialisasi.
            camera._init_hardware = lambda: None
            camera.use_simulation = False
            state = {"failures": 0, "until": time.time() + 0.4}

            def flaky_grab():
                if time.time() < state["until"]:
                    state["failures"] += 1
                    return False, np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                return True, camera._generate_simulation_frame()

            camera._grab_raw_frame = flaky_grab

            deadline = time.time() + 5.0
            while time.time() < deadline and camera.reconnect_count == 0:
                time.sleep(0.05)

            self.assertGreaterEqual(camera.reconnect_count, 1, "kamera tidak pernah dibuka ulang")
            self.assertGreater(state["failures"], 0)

            frame, _ = wait_for_frame(camera, timeout=2.0)
            self.assertIsNotNone(frame, "aliran frame tidak pulih setelah buka-ulang")
            self.assertTrue(camera.is_healthy)
        finally:
            camera.release()

    def test_release_is_idempotent(self):
        camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=True)
        wait_for_frame(camera)
        camera.release()
        camera.release()
        ok, frame, _ = camera.read_latest()
        self.assertIn(ok, (True, False))
        self.assertEqual(frame.shape, (FRAME_HEIGHT, FRAME_WIDTH, 3))


if __name__ == "__main__":
    unittest.main()
