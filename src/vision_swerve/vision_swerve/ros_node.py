"""Node ROS 2: menjalankan :class:`~vision_swerve.pipeline.VisionPipeline` dan mempublikasikan hasilnya.

Node ini murni subsistem persepsi. Node **tidak** menerbitkan perintah aktuator, tidak
menghitung kinematika roda, dan tidak menyentuh firmware motor.

Topik keluaran (semua nama dapat diubah lewat parameter):

======================================  =======================================  =============================================
Topik                                   Tipe                                     Syarat publikasi
======================================  =======================================  =============================================
``camera/image_raw``                    ``sensor_msgs/msg/Image``                ``publish_image=true``
``camera/camera_info``                  ``sensor_msgs/msg/CameraInfo``           hanya bila ``fx > 0`` dan ``fy > 0``
``vision/detections``                   ``vision_msgs/msg/Detection2DArray``     ``vision_msgs`` tersedia
``vision/target_point``                 ``geometry_msgs/msg/PointStamped``       hanya bila homografi dikonfigurasi
``vision/target_pose``                  ``geometry_msgs/msg/PoseStamped``        hanya bila homografi ada **dan** ``publish_target_pose=true``
``vision/target_distance``              ``std_msgs/msg/Float32``                 hanya bila ``enable_distance=true``
``vision/status``                       ``std_msgs/msg/String``                  selalu (JSON, 1 baris)
======================================  =======================================  =============================================

Hal yang **tidak** dipublikasikan ketika tidak dapat dihitung - tidak ada koordinat atau
jarak yang dikarang:

* ``vision/target_point`` dan ``vision/target_pose`` tidak muncul sampai
  ``enable_field_projection=true`` dan ``roi_points``/``field_width_m``/``field_length_m``
  diisi dari kalibrasi lantai (lihat ``docs/CALIBRATION.md``).
* ``vision/target_distance`` tidak muncul sampai ``enable_distance=true`` dan
  ``focal_length_px`` dikalibrasi untuk rig ini.
* Orientasi (yaw) objek tidak diukur oleh homografi; ``vision/target_pose`` hanya
  diterbitkan bila ``publish_target_pose=true`` dan orientasinya dilaporkan sebagai
  identitas dengan peringatan di ``vision/status``.

Kerangka acuan: ``camera_frame_id`` (bawaan ``camera``) untuk citra dan deteksi citra,
``field_frame_id`` (bawaan ``vision_field``) untuk titik lantai, ``robot_frame_id``
(bawaan ``base_link``) untuk titik yang sudah dipindah ke kerangka robot (REP-103).
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List, Optional

import numpy as np

import rclpy
from geometry_msgs.msg import Point, PointStamped, Pose, PoseStamped, Quaternion
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32, String

from .camera import ThreadedCameraStream
from .config import YellowFieldConfigManager
from .constants import CAMERA_RECONNECT_AFTER_S, FRAME_HEIGHT, FRAME_WIDTH
from .distance import DistanceCalibration, DistanceEstimator
from .pipeline import VisionPipeline, VisionResult
from .transform import CameraMount, FieldGeometry, FIELD_FRAME_ID

try:  # pragma: no cover - bergantung pada distribusi ROS 2 yang dipasang
    from vision_msgs.msg import Detection2D, Detection2DArray

    try:
        from vision_msgs.msg import ObjectHypothesis, ObjectHypothesisWithPose

        _NESTED_HYPOTHESIS = "hypothesis" in ObjectHypothesisWithPose.get_fields_and_field_types()
    except ImportError:  # vision_msgs <= 4.0.x: id/score langsung di ObjectHypothesisWithPose
        from vision_msgs.msg import ObjectHypothesisWithPose

        ObjectHypothesis = None  # type: ignore[assignment]
        _NESTED_HYPOTHESIS = False

    VISION_MSGS_AVAILABLE = True
except ImportError:  # pragma: no cover
    Detection2D = Detection2DArray = ObjectHypothesisWithPose = None  # type: ignore[assignment]
    ObjectHypothesis = None  # type: ignore[assignment]
    _NESTED_HYPOTHESIS = False
    VISION_MSGS_AVAILABLE = False


def _build_hypothesis(class_id: str, score: float):
    """Bangun ``ObjectHypothesisWithPose`` untuk tata letak vision_msgs yang terpasang.

    vision_msgs >= 4.1 menaruh ``ObjectHypothesis`` di dalam ``hypothesis``; versi
    sebelumnya menaruh ``id``/``score`` langsung pada pesan. Perbedaan ini dideteksi
    sekali saat impor (``_NESTED_HYPOTHESIS``), bukan dengan percobaan-exception.
    """
    hyp = ObjectHypothesisWithPose()
    if _NESTED_HYPOTHESIS:
        assert ObjectHypothesis is not None
        hyp.hypothesis = ObjectHypothesis(class_id=class_id, score=float(score))
    else:  # pragma: no cover - hanya pada vision_msgs lama
        hyp.id = class_id
        hyp.score = float(score)
    return hyp


class VisionNode(Node):
    """Node persepsi tunggal untuk robot swerve."""

    def __init__(self) -> None:
        super().__init__("vision_swerve_node")

        # ---- sumber gambar -------------------------------------------------
        self.declare_parameter("config_path", "")
        self.declare_parameter("camera_index", 0)
        self.declare_parameter("frame_width", FRAME_WIDTH)
        self.declare_parameter("frame_height", FRAME_HEIGHT)
        self.declare_parameter("use_simulation", False)
        self.declare_parameter("reconnect_after_s", CAMERA_RECONNECT_AFTER_S)

        # ---- deteksi -------------------------------------------------------
        self.declare_parameter("camera_mode", "noir")
        self.declare_parameter("swap_rb", False)
        self.declare_parameter("use_temporal_stabilizer", True)
        self.declare_parameter("require_yellow_field", True)

        # ---- jarak (opsional, harus dikalibrasi) --------------------------
        self.declare_parameter("enable_distance", False)
        self.declare_parameter("focal_length_px", 0.0)
        self.declare_parameter("dist_scale_pct", 100.0)
        self.declare_parameter("front_edge_offset_cm", 0.0)
        self.declare_parameter("krai_mode_idx", 0)
        self.declare_parameter("big_box_cm", 35.0)
        self.declare_parameter("small_box_cm", 20.0)

        # ---- proyeksi lantai (opsional, harus dikalibrasi) ---------------
        self.declare_parameter("enable_field_projection", False)
        self.declare_parameter("field_width_m", 0.0)
        self.declare_parameter("field_length_m", 0.0)
        # ROI 4 titik (8 angka) hasil kalibrasi lantai. Tidak ada nilai bawaan yang sah di
        # v53: ROI 4-titik hanya ada di v11 (kini di legacy/). Bawaan nol = proyeksi mati
        # sampai diisi, sehingga tidak ada koordinat meter yang dikarang.
        self.declare_parameter("roi_points", [0.0] * 8)

        # ---- ekstrinsik kamera terhadap base_link -------------------------
        self.declare_parameter("mount_x_m", 0.0)
        self.declare_parameter("mount_y_m", 0.0)
        self.declare_parameter("mount_yaw_rad", 0.0)

        # ---- laju publikasi ----------------------------------------------
        self.declare_parameter("process_rate_hz", 0.0)
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("image_rate_hz", 10.0)
        self.declare_parameter("status_rate_hz", 1.0)

        # ---- nama topik ---------------------------------------------------
        self.declare_parameter("image_topic", "camera/image_raw")
        self.declare_parameter("camera_info_topic", "camera/camera_info")
        self.declare_parameter("detections_topic", "vision/detections")
        self.declare_parameter("target_point_topic", "vision/target_point")
        self.declare_parameter("target_pose_topic", "vision/target_pose")
        self.declare_parameter("target_distance_topic", "vision/target_distance")
        self.declare_parameter("status_topic", "vision/status")

        # ---- kerangka acuan ----------------------------------------------
        self.declare_parameter("camera_frame_id", "camera")
        self.declare_parameter("field_frame_id", FIELD_FRAME_ID)
        self.declare_parameter("robot_frame_id", "base_link")

        # ---- sakelar publikasi -------------------------------------------
        self.declare_parameter("publish_image", True)
        self.declare_parameter("publish_target_pose", False)

        # ---- CameraInfo (hanya bila diisi) --------------------------------
        self.declare_parameter("fx", 0.0)
        self.declare_parameter("fy", 0.0)
        self.declare_parameter("cx", 0.0)
        self.declare_parameter("cy", 0.0)
        self.declare_parameter("distortion_model", "plumb_bob")
        self.declare_parameter("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0])

        p = self.get_parameter
        self.camera_frame_id: str = p("camera_frame_id").value
        self.field_frame_id: str = p("field_frame_id").value
        self.robot_frame_id: str = p("robot_frame_id").value
        self.publish_image: bool = bool(p("publish_image").value)
        self.publish_target_pose: bool = bool(p("publish_target_pose").value)
        self.publish_period: float = self._period(p("publish_rate_hz").value)
        self.image_period: float = self._period(p("image_rate_hz").value)
        self.status_period: float = self._period(p("status_rate_hz").value)
        self.requested_process_period: float = self._period(p("process_rate_hz").value, allow_zero=True)

        self._last_publish_t: float = 0.0
        self._last_image_t: float = 0.0
        self._last_status_t: float = 0.0
        self._status_extra: Dict[str, object] = {}

        self.pipeline = self._make_pipeline()
        self._setup_publishers()

        period = self.requested_process_period or (1.0 / 60.0)
        self.timer = self.create_timer(period, self._on_timer)
        self.get_logger().info(
            f"vision_swerve_node siap: kamera={'simulasi' if self.pipeline.camera.use_simulation else p('camera_index').value}, "
            f"mode={p('camera_mode').value}, deteksi->{p('detections_topic').value}, "
            f"proyeksi_lantai={'aktif' if self.pipeline.projector is not None else 'nonaktif'}, "
            f"jarak={'aktif' if self.pipeline.estimator is not None else 'nonaktif'}"
        )
        if not VISION_MSGS_AVAILABLE:
            self.get_logger().warn("vision_msgs tidak terpasang: topik detections dinonaktifkan.")
        if self.publish_target_pose:
            self.get_logger().warn(
                "publish_target_pose=true: orientasi objek TIDAK diukur (yaw tidak diestimasi), "
                "PoseStamped diterbitkan dengan orientasi identitas."
            )

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _period(rate_hz: float, allow_zero: bool = False) -> float:
        rate = float(rate_hz)
        if rate <= 0.0:
            return 0.0 if allow_zero else 0.0
        return 1.0 / rate

    def _make_pipeline(self) -> VisionPipeline:
        p = self.get_parameter
        config_path = str(p("config_path").value or "")
        cfg = YellowFieldConfigManager(config_path) if config_path else None

        use_sim = bool(p("use_simulation").value)
        camera = ThreadedCameraStream(
            int(p("frame_width").value),
            int(p("frame_height").value),
            int(p("camera_index").value),
            use_simulation=use_sim,
            reconnect_after_s=float(p("reconnect_after_s").value),
        )

        estimator: Optional[DistanceEstimator] = None
        if bool(p("enable_distance").value):
            focal = float(p("focal_length_px").value)
            if focal <= 0.0:
                self.get_logger().error(
                    "enable_distance=true tetapi focal_length_px<=0: estimasi jarak dilewati "
                    "(kalibrasi dulu, lihat docs/CALIBRATION.md)."
                )
            else:
                estimator = DistanceEstimator(
                    DistanceCalibration(
                        focal_length_px=focal,
                        dist_scale_pct=float(p("dist_scale_pct").value),
                        front_edge_offset_cm=float(p("front_edge_offset_cm").value),
                        krai_mode_idx=int(p("krai_mode_idx").value),
                        field_width_m=float(p("field_width_m").value),
                        field_length_m=float(p("field_length_m").value),
                        roi_points=tuple(float(v) for v in p("roi_points").value),
                        big_box_cm=float(p("big_box_cm").value),
                        small_box_cm=float(p("small_box_cm").value),
                    )
                )

        geometry: Optional[FieldGeometry] = None
        mount: Optional[CameraMount] = None
        if bool(p("enable_field_projection").value):
            width_m = float(p("field_width_m").value)
            length_m = float(p("field_length_m").value)
            if width_m <= 0.0 or length_m <= 0.0:
                self.get_logger().error(
                    "enable_field_projection=true tetapi field_width_m/field_length_m <= 0: "
                    "proyeksi lantai dilewati (tidak ada koordinat meter yang dikarang)."
                )
            else:
                roi = _valid_roi(p("roi_points").value)
                if roi is None:
                    self.get_logger().error(
                        "enable_field_projection=true tetapi roi_points tidak valid: butuh 8 angka "
                        "(4 titik x,y berbeda) hasil kalibrasi lantai. Proyeksi lantai dimatikan; "
                        "lihat docs/CALIBRATION.md."
                    )
                else:
                    geometry = FieldGeometry(image_points=roi, field_width_m=width_m, field_length_m=length_m)
                    mount = CameraMount(
                        mount_x_m=float(p("mount_x_m").value),
                        mount_y_m=float(p("mount_y_m").value),
                        mount_yaw_rad=float(p("mount_yaw_rad").value),
                    )

        return VisionPipeline(
            cfg=cfg,
            camera=camera,
            config_path=config_path or "config_lapangan_noir.json",
            camera_mode=str(p("camera_mode").value),
            use_temporal_stabilizer=bool(p("use_temporal_stabilizer").value),
            require_yellow_field=bool(p("require_yellow_field").value),
            estimator=estimator,
            field_geometry=geometry,
            mount=mount,
        )

    def _setup_publishers(self) -> None:
        p = self.get_parameter
        det_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        status_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pub_status = self.create_publisher(String, p("status_topic").value, status_qos)
        self.pub_image = (
            self.create_publisher(Image, p("image_topic").value, qos_profile_sensor_data)
            if self.publish_image
            else None
        )
        self.pub_camera_info = (
            self.create_publisher(CameraInfo, p("camera_info_topic").value, qos_profile_sensor_data)
            if float(p("fx").value) > 0.0 and float(p("fy").value) > 0.0
            else None
        )
        self.pub_detections = (
            self.create_publisher(Detection2DArray, p("detections_topic").value, det_qos)
            if VISION_MSGS_AVAILABLE
            else None
        )
        self.pub_target_point = self.create_publisher(
            PointStamped, p("target_point_topic").value, det_qos
        )
        self.pub_target_pose = (
            self.create_publisher(PoseStamped, p("target_pose_topic").value, det_qos)
            if self.publish_target_pose
            else None
        )
        self.pub_target_distance = (
            self.create_publisher(Float32, p("target_distance_topic").value, det_qos)
            if self.pipeline.estimator is not None
            else None
        )

    # ------------------------------------------------------------------ loop
    def _on_timer(self) -> None:
        try:
            result = self.pipeline.step()
        except Exception as exc:  # kamera hilang, config rusak, bug deteksi
            self._status_extra = {"state": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
            self.get_logger().error(f"pemrosesan gagal: {type(exc).__name__}: {exc}")
            self._publish_status(None, force=True)
            return

        now = time.time()
        if result is None:
            self._status_extra = {"state": "NO_FRAME"}
            self._publish_status(None)
            return

        if not self.pipeline.camera.is_healthy:
            self._status_extra = {"state": "CAMERA_STALE"}

        if now - self._last_publish_t >= self.publish_period:
            self._publish_detections(result)
            self._publish_target(result)
            self._last_publish_t = now

        if self.pub_image is not None and now - self._last_image_t >= self.image_period:
            ok, frame, _ = self.pipeline.camera.read_latest(swap_rb=bool(self.get_parameter("swap_rb").value))
            if ok:
                self._publish_image(frame)
                self._publish_camera_info(frame)
                self._last_image_t = now

        self._publish_status(result)

    # ------------------------------------------------------------ publikasi
    def _stamp(self):
        return self.get_clock().now().to_msg()

    def _publish_image(self, frame_bgr: np.ndarray) -> None:
        height, width = frame_bgr.shape[:2]
        msg = Image()
        msg.header.stamp = self._stamp()
        msg.header.frame_id = self.camera_frame_id
        msg.height = int(height)
        msg.width = int(width)
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = int(width) * 3
        msg.data = np.ascontiguousarray(frame_bgr).tobytes()
        self.pub_image.publish(msg)

    def _publish_camera_info(self, frame_bgr: np.ndarray) -> None:
        if self.pub_camera_info is None:
            return
        p = self.get_parameter
        height, width = frame_bgr.shape[:2]
        fx, fy = float(p("fx").value), float(p("fy").value)
        cx = float(p("cx").value) or width * 0.5
        cy = float(p("cy").value) or height * 0.5
        msg = CameraInfo()
        msg.header.stamp = self._stamp()
        msg.header.frame_id = self.camera_frame_id
        msg.width = int(width)
        msg.height = int(height)
        msg.distortion_model = str(p("distortion_model").value)
        msg.d = [float(v) for v in p("dist_coeffs").value]
        msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.pub_camera_info.publish(msg)

    def _publish_detections(self, result: VisionResult) -> None:
        if self.pub_detections is None:
            return
        msg = Detection2DArray()
        msg.header.stamp = self._stamp()
        msg.header.frame_id = self.camera_frame_id
        detections: List[object] = []
        for obj in result.objects:
            det = Detection2D()
            det.header = msg.header
            det.id = str(obj.obj_id)
            x, y, w, h = obj.bbox
            det.bbox.center.x = float(obj.center_px[0])
            det.bbox.center.y = float(obj.center_px[1])
            if hasattr(det.bbox.center, "theta"):
                det.bbox.center.theta = 0.0
            det.bbox.size.x = float(w)
            det.bbox.size.y = float(h)
            det.results = [
                _build_hypothesis(obj.color_name, float(obj.confidence_pct) / 100.0)
            ]
            detections.append(det)
        msg.detections = detections
        self.pub_detections.publish(msg)

    def _publish_target(self, result: VisionResult) -> None:
        target = result.active_target
        if target is None:
            return

        if self.pub_target_distance is not None:
            dist = result.active_distance
            if dist is not None:
                msg = Float32()
                msg.data = float(dist.front_m)
                self.pub_target_distance.publish(msg)

        point = self.pipeline.to_field(result)
        if point is None:
            return

        if "base_x_m" in point:
            frame_id = self.robot_frame_id
            px_m, py_m = float(point["base_x_m"]), float(point["base_y_m"])
        else:
            frame_id = self.field_frame_id
            px_m, py_m = float(point["field_x_m"]), float(point["field_y_m"])

        stamped = PointStamped()
        stamped.header.stamp = self._stamp()
        stamped.header.frame_id = frame_id
        stamped.point = Point(x=px_m, y=py_m, z=0.0)
        self.pub_target_point.publish(stamped)

        if self.pub_target_pose is not None:
            pose = PoseStamped()
            pose.header = stamped.header
            pose.pose = Pose(
                position=Point(x=px_m, y=py_m, z=0.0),
                orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
            )
            self.pub_target_pose.publish(pose)

    def _publish_status(self, result: Optional[VisionResult], force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_status_t < self.status_period:
            return
        self._last_status_t = now
        camera = self.pipeline.camera
        payload: Dict[str, object] = {
            "state": self._status_extra.get("state", "OK"),
            "mode": "simulation" if camera.use_simulation else "camera",
            "camera_healthy": bool(camera.is_healthy),
            "camera_frame_age_s": round(camera.frame_age_s, 3),
            "camera_failures": int(camera.fail_count),
            "camera_reconnects": int(camera.reconnect_count),
            "process_rate_hz_requested": float(self.requested_process_period and 1.0 / self.requested_process_period),
            "detections_published": VISION_MSGS_AVAILABLE,
            "target_pose_published": self.publish_target_pose,
            "orientation_estimated": False,
        }
        if "error" in self._status_extra:
            payload["error"] = self._status_extra["error"]
        if result is not None:
            payload.update(
                {
                    "frame_id": int(result.frame_id),
                    "fps": round(result.fps, 2),
                    "frames_processed": int(self.pipeline.frames_processed),
                    "objects": int(result.num_objects),
                    "yellow_pct": round(float(result.stats.kuning_frame_pct), 2),
                    "target_id": int(result.active_target.obj_id) if result.has_target else None,
                    "target_track_id": int(result.active_target.track_id) if result.has_target else None,
                    "target_color": result.active_target.color_name if result.has_target else None,
                }
            )
            dist = result.active_distance
            if dist is not None:
                payload["target_distance_m"] = round(float(dist.front_m), 3)
            point = self.pipeline.to_field(result)
            if point is not None:
                payload["target_frame"] = self.robot_frame_id if "base_x_m" in point else self.field_frame_id
        msg = String()
        msg.data = json.dumps(payload, separators=(",", ":"))
        self.pub_status.publish(msg)

    # ---------------------------------------------------------------- shutdown
    def shutdown(self) -> None:
        """Hentikan timer, kamera, dan publikasikan status terakhir."""
        try:
            self._status_extra = {"state": "SHUTDOWN"}
            self._publish_status(None, force=True)
        except Exception:
            pass
        try:
            self.timer.cancel()
        except Exception:
            pass
        self.pipeline.close()
        self.get_logger().info("vision_swerve_node dimatikan.")


def _valid_roi(flat) -> Optional[np.ndarray]:
    """Validasi parameter ``roi_points``: 8 angka = 4 titik x,y yang berbeda.

    Mengembalikan ``None`` (bukan melempar) bila tidak valid, agar node tetap hidup
    dengan proyeksi lantai mati alih-alih gagal saat start.
    """
    try:
        values = [float(v) for v in flat]
    except (TypeError, ValueError):
        return None
    if len(values) != 8:
        return None
    roi = np.asarray(values, dtype=np.float64).reshape(4, 2)
    if np.unique(roi, axis=0).shape[0] != 4:
        return None
    return roi


def main(args=None) -> None:
    """Titik masuk ``ros2 run vision_swerve vision_node``."""
    rclpy.init(args=args)
    node: Optional[VisionNode] = None
    executor: Optional[MultiThreadedExecutor] = None
    try:
        node = VisionNode()
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.shutdown()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
