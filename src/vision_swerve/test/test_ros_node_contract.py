"""Uji kontrak modul ROS 2 tanpa memasang ROS 2.

ROS 2 tidak terpasang di lingkungan pengembangan ini, sehingga modul ``rclpy`` dan
paket pesan diganti dengan tiruan minimal **hanya untuk impor**. Yang diuji di sini:

* modul ``ros_node`` dapat diimpor (tidak ada nama/import yang salah);
* helper murni ``_valid_roi`` (validasi ROI kalibrasi);
* helper ``_build_hypothesis`` mengikuti tata letak vision_msgs yang terpasang;
* ``VisionNode`` dan ``main`` tersedia sebagai titik masuk.

Yang **tidak** diuji di sini (butuh ROS 2 sungguhan): pembuatan publisher, isi pesan,
QoS, timer, dan shutdown. Status: belum diuji.
"""

import sys
import types
import unittest
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _message(name: str):
    return type(name, (), {"__init__": lambda self: None})


def _install_stubs() -> None:
    if "rclpy" in sys.modules:
        return

    class _Node:
        def __init__(self, *args, **kwargs):
            pass

    class _Executor:
        def __init__(self, *args, **kwargs):
            pass

        def add_node(self, node):
            pass

        def spin(self):
            pass

        def shutdown(self):
            pass

    _module("rclpy", init=lambda **kw: None, ok=lambda: True, shutdown=lambda: None, spin=lambda *a: None)
    _module("rclpy.node", Node=_Node)
    _module("rclpy.executors", MultiThreadedExecutor=_Executor)
    _module(
        "rclpy.qos",
        QoSProfile=type("QoSProfile", (), {"__init__": lambda self, **kw: None}),
        ReliabilityPolicy=type("ReliabilityPolicy", (), {"RELIABLE": 1, "BEST_EFFORT": 2}),
        HistoryPolicy=type("HistoryPolicy", (), {"KEEP_LAST": 1, "KEEP_ALL": 2}),
        DurabilityPolicy=type("DurabilityPolicy", (), {"VOLATILE": 1, "TRANSIENT_LOCAL": 2}),
        qos_profile_sensor_data=object(),
    )

    geometry = _module(
        "geometry_msgs",
        msg=_module(
            "geometry_msgs.msg",
            Point=_message("Point"),
            PointStamped=_message("PointStamped"),
            Pose=_message("Pose"),
            PoseStamped=_message("PoseStamped"),
            Quaternion=_message("Quaternion"),
        ),
    )
    sensor = _module(
        "sensor_msgs",
        msg=_module("sensor_msgs.msg", CameraInfo=_message("CameraInfo"), Image=_message("Image")),
    )
    std = _module(
        "std_msgs", msg=_module("std_msgs.msg", Float32=_message("Float32"), String=_message("String"))
    )

    hypothesis = type("ObjectHypothesis", (), {"__init__": lambda self, **kw: self.__dict__.update(kw)})
    hypothesis_with_pose = type(
        "ObjectHypothesisWithPose",
        (),
        {
            "__init__": lambda self: None,
            "get_fields_and_field_types": classmethod(
                lambda cls: {"hypothesis": "vision_msgs/ObjectHypothesis", "pose": "geometry_msgs/PoseWithCovariance"}
            ),
        },
    )
    vision = _module(
        "vision_msgs",
        msg=_module(
            "vision_msgs.msg",
            Detection2D=_message("Detection2D"),
            Detection2DArray=_message("Detection2DArray"),
            ObjectHypothesis=hypothesis,
            ObjectHypothesisWithPose=hypothesis_with_pose,
        ),
    )
    # Modul induk harus terdaftar agar ``from x.msg import y`` berhasil.
    for parent, child in ((geometry, "msg"), (sensor, "msg"), (std, "msg"), (vision, "msg")):
        setattr(parent, child, sys.modules[f"{parent.__name__}.{child}"])


_install_stubs()

import vision_swerve.ros_node as ros_node  # noqa: E402


class TestRosNodeModuleContract(unittest.TestCase):
    def test_entry_points_exist(self):
        self.assertTrue(callable(ros_node.main))
        self.assertTrue(isinstance(ros_node.VisionNode, type))
        self.assertTrue(ros_node.VISION_MSGS_AVAILABLE)
        self.assertTrue(ros_node._NESTED_HYPOTHESIS)

    def test_valid_roi_accepts_four_distinct_points(self):
        roi = ros_node._valid_roi([100.0, 300.0, 170.0, 250.0, 470.0, 250.0, 540.0, 300.0])
        self.assertIsInstance(roi, np.ndarray)
        self.assertEqual(roi.shape, (4, 2))

    def test_valid_roi_rejects_unusable_input(self):
        self.assertIsNone(ros_node._valid_roi([0.0] * 8), "8 angka nol bukan ROI yang sah")
        self.assertIsNone(ros_node._valid_roi([1.0, 2.0, 3.0, 4.0]))
        self.assertIsNone(ros_node._valid_roi([1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        self.assertIsNone(ros_node._valid_roi(None))
        self.assertIsNone(ros_node._valid_roi(["a", "b", "c", "d", "e", "f", "g", "h"]))

    def test_build_hypothesis_uses_nested_layout(self):
        hypothesis = ros_node._build_hypothesis("BIRU", 0.75)
        self.assertEqual(hypothesis.hypothesis.class_id, "BIRU")
        self.assertAlmostEqual(hypothesis.hypothesis.score, 0.75)


if __name__ == "__main__":
    unittest.main()
