"""Buat ulang berkas acuan (golden) di ``test/data/`` dari implementasi v53 lama.

Skrip ini adalah asal-usul ``test/data/sim_frame_*.png`` dan ``test/data/golden_detections.json``.
Dijalankan dari akar repo, memakai modul v53 lama (sekarang di
``legacy/field_selection/selection_object_field27.py``, implementasi acuan sebelum
refactor) sebagai pembanding:

    .venv/bin/python src/vision_swerve/test/tools/make_golden.py

Segmen citra simulasi dihasilkan oleh ``ThreadedCameraStream._generate_simulation_frame``
versi lama (fungsi murni dari ``sim_step``), lalu disimpan sebagai PNG agar uji tidak
bergantung pada urutan frame maupun pada thread kamera.

Berkas acuan dapat diganti lewat lingkungan, mis.
``GOLDEN_REFERENCE=legacy/older_pipeline/detection_space.py``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PKG_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_REFERENCE = "legacy/field_selection/selection_object_field27.py"
REFERENCE = ROOT / os.environ.get("GOLDEN_REFERENCE", DEFAULT_REFERENCE)
CONFIG_PATH = PKG_ROOT / "vision_swerve" / "config_lapangan_noir.json"
FRAME_WH = (640, 480)
NUM_FRAMES = 3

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


def load_reference():
    spec = importlib.util.spec_from_file_location("legacy_v53_reference", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["legacy_v53_reference"] = module
    spec.loader.exec_module(module)
    return module


def normalise(value):
    """Ubah tuple/np scalar menjadi JSON yang dapat dibandingkan langsung."""
    if isinstance(value, (tuple, list)):
        return [normalise(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 6)
    if isinstance(value, float):
        return round(value, 6)
    return value


def object_dict(obj) -> dict:
    out = {}
    for name in FIELDS:
        value = getattr(obj, name, None)
        if value is None:
            continue
        out[name] = normalise(value)
    return out


def make_frames(module) -> list:
    dummy = types.SimpleNamespace(height=FRAME_WH[1], width=FRAME_WH[0], sim_step=0)
    frames = []
    for index in range(NUM_FRAMES):
        frame = module.ThreadedCameraStream._generate_simulation_frame(dummy)
        path = DATA_DIR / f"sim_frame_{index:02d}.png"
        cv2.imwrite(str(path), frame)
        frames.append(frame)
    return frames


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    module = load_reference()
    frames = make_frames(module)

    cfg = module.YellowFieldConfigManager(str(CONFIG_PATH))
    module._GLOBAL_STACK_STABILIZER.reset()

    payload = {"reference": REFERENCE.name, "frames": []}
    for index, frame in enumerate(frames):
        # Dibaca ulang dari PNG supaya acuan identik dengan yang dibaca uji.
        png = cv2.imread(str(DATA_DIR / f"sim_frame_{index:02d}.png"))
        objects_off, _, stats_off = module.detect_objects_on_yellow_field(
            png, cfg, use_temporal_stabilizer=False
        )
        objects_on, _, stats_on = module.detect_objects_on_yellow_field(
            png, cfg, use_temporal_stabilizer=True
        )
        payload["frames"].append(
            {
                "image": f"sim_frame_{index:02d}.png",
                "stabilizer_off": {
                    "objects": [object_dict(o) for o in objects_off],
                    "stats": {k: normalise(v) for k, v in vars(stats_off).items()},
                },
                "stabilizer_on": {
                    "objects": [object_dict(o) for o in objects_on],
                    "stats": {k: normalise(v) for k, v in vars(stats_on).items()},
                },
            }
        )

    out = DATA_DIR / "golden_detections.json"
    out.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    print(f"tulis {out} ({out.stat().st_size} byte) dari {REFERENCE}")


if __name__ == "__main__":
    if not REFERENCE.exists() and "GOLDEN_REFERENCE" not in os.environ:
        print(f"modul acuan v53 tidak ditemukan di {REFERENCE}; set GOLDEN_REFERENCE=<path>", file=sys.stderr)
        raise SystemExit(2)
    main()
