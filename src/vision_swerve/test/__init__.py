"""Uji otomatis paket ``vision_swerve``.

Memakai ``unittest`` dari pustaka standar: tidak ada dependensi uji tambahan
(tanpa pytest). Jalankan dari akar repo::

    .venv/bin/python -m unittest discover -s src/vision_swerve/test -t src/vision_swerve -v

Berkas acuan ada di ``test/data/``: ``sim_frame_*.png`` (citra simulasi v53) dan
``golden_detections.json`` (hasil v53 lama pada citra tersebut). Berkas itu dihasilkan
ulang oleh ``test/tools/make_golden.py`` dari modul acuan v53.
"""

import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

DATA_DIR = Path(__file__).resolve().parent / "data"
