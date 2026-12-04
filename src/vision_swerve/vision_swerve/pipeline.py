"""Pipa pemrosesan visi: satu frame BGR masuk, satu :class:`VisionResult` keluar.

Satu-satunya tempat kode deteksi dipanggil. Dipakai oleh dua driver:

* mode **standalone** (``standalone.py``) - tampilkan jendela + HUD;
* mode **ROS 2** (``ros_node.py``) - publikasikan ke topik.

Modul ini **tidak** mengimpor ``rclpy`` atau ``cv2`` secara langsung, sehingga dapat
diuji dan dijalankan tanpa ROS 2 terpasang (kamera + OpenCV tetap diperlukan untuk
membaca frame). Tipe pesan ROS dibuat di ``ros_node.py``, bukan di sini.

Urutan pemrosesan (sesuai v53, tidak diubah):

    frame BGR -> segmentasi lapangan + deteksi objek -> penstabil/identitas antar-frame
              -> estimasi jarak (opsional) -> HUD + mask (opsional) -> VisionResult

``assign_pickup_priority_order`` dan penstabilan sudah dipanggil di dalam
``detect_objects_on_yellow_field``; modul ini tidak mengulanginya.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .camera import ThreadedCameraStream
from .config import YellowFieldConfigManager
from .constants import CONFIG_FILENAME, FRAME_HEIGHT, FRAME_WIDTH
from .detection import detect_objects_on_yellow_field
from .distance import DistanceEstimator, DistanceResult
from .models import DetectedObject, DetectionStats
from .priority import get_active_priority_target
from .transform import CameraMount, FieldGeometry, GroundPlaneProjector
from .visualization import build_pengaturan_lapangan_mask_view, draw_main_camera_hud

#: Bobot EMA untuk angka FPS yang ditampilkan (sama dengan v53).
FPS_EMA_ALPHA = 0.1


@dataclass
class VisionResult:
    """Hasil pemrosesan satu frame. Tidak ada nilai yang dikarang di sini.

    Atribut ``mask`` dan ``debug_frame`` bersifat opsional karena keduanya hanya
    diperlukan untuk tampilan/HUD; pada mode ROS keduanya tidak dibuat kecuali
    diminta agar tidak menyalin memori yang tidak terpakai.
    """

    frame_id: int
    timestamp: float
    objects: List[DetectedObject]
    stats: DetectionStats
    active_target: Optional[DetectedObject]
    fps: float
    camera_ok: bool
    frame_width: int = FRAME_WIDTH
    frame_height: int = FRAME_HEIGHT
    mask: Optional[np.ndarray] = None
    debug_frame: Optional[np.ndarray] = None
    distances: Dict[int, DistanceResult] = field(default_factory=dict)

    @property
    def has_target(self) -> bool:
        """True bila ada objek prioritas yang layak diambil."""
        return self.active_target is not None

    @property
    def num_objects(self) -> int:
        return len(self.objects)

    @property
    def active_distance(self) -> Optional[DistanceResult]:
        """Hasil estimasi jarak untuk objek prioritas, bila estimasi diaktifkan."""
        if self.active_target is None:
            return None
        return self.distances.get(self.active_target.obj_id)


class VisionPipeline:
    """Algoritma visi sebagai pustaka, tanpa I/O tampilan.

    ``process(frame)`` tidak menyentuh kamera maupun jendela sehingga dapat dipanggil
    dari test, dari callback langganan gambar, atau dari loop ROS.

    Argumen
    -------
    cfg:
        Manajer konfigurasi HSV/lapangan. Bila ``None``, dimuat dari ``config_path``.
    camera:
        Sumber frame untuk :meth:`step`. Boleh ``None`` bila pemanggil hanya memakai
        :meth:`process`.
    estimator:
        ``DistanceEstimator`` opsional; bila ``None``, tidak ada jarak yang dihitung
        (dan tidak ada kolom jarak yang dikarang).
    field_geometry / mount:
        Diperlukan untuk memetakan piksel ke meter. Bila ``field_geometry`` ``None``,
        :meth:`to_field` mengembalikan ``None`` - jarak dunia tidak boleh dikarang.
    """

    def __init__(
        self,
        cfg: Optional[YellowFieldConfigManager] = None,
        camera: Optional[ThreadedCameraStream] = None,
        *,
        config_path: str = CONFIG_FILENAME,
        camera_mode: str = "noir",
        use_temporal_stabilizer: bool = True,
        require_yellow_field: bool = True,
        estimator: Optional[DistanceEstimator] = None,
        field_geometry: Optional[FieldGeometry] = None,
        mount: Optional[CameraMount] = None,
        draw_hud: bool = False,
        clean_top_left_overlay: bool = False,
        want_mask: bool = False,
    ):
        self.cfg = cfg if cfg is not None else YellowFieldConfigManager(config_path)
        self.camera = camera
        self.camera_mode = camera_mode
        self.use_temporal_stabilizer = use_temporal_stabilizer
        self.require_yellow_field = require_yellow_field
        self.estimator = estimator
        self.mount = mount

        self.draw_hud = draw_hud
        self.clean_top_left_overlay = clean_top_left_overlay
        self.want_mask = want_mask

        self.projector: Optional[GroundPlaneProjector] = None
        if field_geometry is not None:
            self.projector = GroundPlaneProjector(field_geometry, FRAME_WIDTH, FRAME_HEIGHT)

        self.fps: float = 0.0
        self.frames_processed: int = 0
        self._last_process_t: Optional[float] = None

    # ---------------------------------------------------------------- pemrosesan
    def process(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: int = 0,
        timestamp: Optional[float] = None,
        camera_ok: bool = True,
    ) -> VisionResult:
        """Jalankan seluruh algoritma pada satu frame dan kembalikan hasilnya."""
        t_start = time.perf_counter()
        ts = time.time() if timestamp is None else float(timestamp)

        objects, mask_full, stats = detect_objects_on_yellow_field(
            frame_bgr,
            self.cfg,
            use_temporal_stabilizer=self.use_temporal_stabilizer,
            camera_mode=self.camera_mode,
            require_yellow_field=self.require_yellow_field,
        )
        active_target = get_active_priority_target(objects)

        distances: Dict[int, DistanceResult] = {}
        if self.estimator is not None:
            for obj in objects:
                x, y, w, h = obj.bbox
                distances[obj.obj_id] = self.estimator.estimate(
                    int(w),
                    int(h),
                    int(obj.center_px[0]),
                    int(obj.ground_px[1]),
                    obj.color_name,
                    obj.rot_box_pts,
                )

        if self.draw_hud:
            debug_frame = draw_main_camera_hud(
                frame_bgr,
                objects,
                stats,
                self.fps,
                self.clean_top_left_overlay,
                self.draw_hud,
            )
        else:
            debug_frame = None

        self._update_fps(t_start)
        height, width = frame_bgr.shape[:2]
        return VisionResult(
            frame_id=int(frame_id),
            timestamp=ts,
            objects=objects,
            stats=stats,
            active_target=active_target,
            fps=self.fps,
            camera_ok=bool(camera_ok),
            frame_width=int(width),
            frame_height=int(height),
            mask=mask_full if self.want_mask else None,
            debug_frame=debug_frame,
            distances=distances,
        )

    def step(self) -> Optional[VisionResult]:
        """Ambil frame terbaru dari kamera dan proses.

        Mengembalikan ``None`` bila belum ada frame yang tersedia (kamera mati, belum
        siap, atau kabel lepas). Pemanggil tidak boleh menganggap ``None`` sebagai
        frame kosong: tidak ada yang diproses, sehingga tidak ada hasil yang dikarang.
        """
        if self.camera is None:
            raise RuntimeError(
                "VisionPipeline.step() butuh camera=...; gunakan process(frame) bila "
                "frame berasal dari sumber lain (misalnya langganan topik ROS)."
            )
        ok, frame, frame_id = self.camera.read_latest(swap_rb=bool(self.cfg.swap_rb))
        if not ok:
            return None
        return self.process(frame, frame_id=frame_id, camera_ok=True)

    # ------------------------------------------------------------- koordinat
    def to_field(self, result: VisionResult) -> Optional[Dict[str, object]]:
        """Petakan objek prioritas ke titik lantai dan ``base_link`` (meter).

        Titik yang dipakai adalah ``ground_px`` (kaki objek di lantai), bukan titik
        tengah bounding box: homografi hanya berlaku pada bidang lantai.

        Mengembalikan ``None`` bila homografi belum dikonfigurasi - tidak ada
        koordinat dunia yang dikarang.
        """
        if self.projector is None or result.active_target is None:
            return None
        obj = result.active_target
        px, py = float(obj.ground_px[0]), float(obj.ground_px[1])
        if not self.projector.is_inside_frame(px, py):
            return None
        field_x, field_y = self.projector.pixel_to_field(px, py)
        out: Dict[str, object] = {
            "field_x_m": float(field_x),
            "field_y_m": float(field_y),
            "obj_id": obj.obj_id,
            "track_id": obj.track_id,
        }
        if self.mount is not None:
            base_x, base_y = self.mount.field_to_base_link(float(field_x), float(field_y))
            out["base_x_m"] = float(base_x)
            out["base_y_m"] = float(base_y)
        return out

    def mask_view(self, result: VisionResult) -> Optional[np.ndarray]:
        """Tampilan mask lapangan untuk debug (hanya bila ``want_mask`` aktif)."""
        if result.mask is None:
            return None
        return build_pengaturan_lapangan_mask_view(result.mask)

    # ------------------------------------------------------------------ utilitas
    def reset_tracking(self) -> None:
        """Kosongkan riwayat penstabil sehingga ``track_id`` dimulai ulang dari 1."""
        from .tracking import _GLOBAL_STACK_STABILIZER

        _GLOBAL_STACK_STABILIZER.reset()
        if self.estimator is not None:
            self.estimator.reset()

    def close(self) -> None:
        """Lepaskan kamera (aman dipanggil lebih dari sekali)."""
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def _update_fps(self, t_start: float) -> None:
        """EMA laju pemrosesan frame (interval antar-panggilan ``process``, bukan FPS kamera)."""
        self.frames_processed += 1
        if self._last_process_t is not None:
            dt = t_start - self._last_process_t
            if dt > 1e-6:
                inst = 1.0 / dt
                self.fps = inst if self.fps <= 0.0 else (1.0 - FPS_EMA_ALPHA) * self.fps + FPS_EMA_ALPHA * inst
        self._last_process_t = t_start
