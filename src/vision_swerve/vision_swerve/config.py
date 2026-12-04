"""``YellowFieldConfigManager``: pemuatan/penyimpanan parameter HSV, poligon lapangan, dan swap R/B."""

from __future__ import annotations

from typing import Dict
import json
import numpy as np
import os
from .constants import CONFIG_FILENAME, CONFIG_VERSION, DEFAULT_FIELD_PARAMS, DEFAULT_FIELD_POLYGON_POINTS


class YellowFieldConfigManager:
    """
    Pengelola Parameter HSV Lapangan, Kotak Biru, dan Kotak Merah.
    Menyimpan dan memuat pengaturan secara otomatis dari `config_lapangan_noir.json`.
    """

    def __init__(self, config_path: str = CONFIG_FILENAME):
        self.config_path = config_path
        self.params: Dict[str, int] = dict(DEFAULT_FIELD_PARAMS)
        self.field_polygon: np.ndarray = np.array(DEFAULT_FIELD_POLYGON_POINTS, dtype=np.int32)
        self.swap_rb: bool = False
        self.load_config()

    def save_config(self) -> None:
        data = {
            "version": CONFIG_VERSION,
            "swap_rb": self.swap_rb,
            "params": self.params,
            "field_polygon": self.field_polygon.tolist(),
        }
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except OSError as e:
            print(f"[PERINGATAN] Gagal menyimpan konfigurasi: {e}")

    def load_config(self) -> None:
        if not os.path.exists(self.config_path):
            self.save_config()
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("version") != CONFIG_VERSION:
                print(
                    "[INFO] Memperbarui konfigurasi ke versi v53 "
                    "(Konsistensi Tumpukan Sewarna/Beda Warna + Prioritas Urutan Ambil)..."
                )
                self.save_config()
                return
            self.swap_rb = bool(data.get("swap_rb", self.swap_rb))
            saved_p = data.get("params", {})
            if isinstance(saved_p, dict):
                for k in self.params:
                    if k in saved_p:
                        self.params[k] = int(saved_p[k])
            self.params["kuning_h"] = int(np.clip(self.params["kuning_h"], 10, 55))
            self.params["kuning_lebar"] = int(np.clip(self.params["kuning_lebar"], 8, 28))
            self.params["kuning_s_min"] = int(np.clip(self.params["kuning_s_min"], 15, 160))
            self.params["kuning_v_min"] = int(np.clip(self.params["kuning_v_min"], 40, 180))
            self.params["lap_min_pct"] = int(np.clip(self.params["lap_min_pct"], 5, 75))
            self.params["pita_lantai_pct"] = int(np.clip(self.params["pita_lantai_pct"], 15, 65))
            self.params["biru_h"] = int(np.clip(self.params["biru_h"], 90, 128))
            self.params["biru_lebar"] = int(np.clip(self.params["biru_lebar"], 12, 35))
            self.params["biru_s_min"] = int(np.clip(self.params["biru_s_min"], 25, 165))
            self.params["merah_h"] = int(np.clip(self.params["merah_h"], 115, 179))
            self.params["merah_lebar"] = int(np.clip(self.params["merah_lebar"], 15, 40))
            self.params["merah_s_min"] = int(np.clip(self.params["merah_s_min"], 25, 160))
            saved_poly = data.get("field_polygon")
            if isinstance(saved_poly, list) and len(saved_poly) >= 4:
                self.field_polygon = np.array(saved_poly, dtype=np.int32)
            print(f"[INFO] Konfigurasi Lapangan & HSV NoIR V2 (v45) dimuat dari {self.config_path}")
        except (OSError, json.JSONDecodeError) as e:
            print(f"[PERINGATAN] Konfigurasi rusak ({e}), kembali ke default v31.")
            self.save_config()

    def reset_default(self) -> None:
        self.params = dict(DEFAULT_FIELD_PARAMS)
        self.field_polygon = np.array(DEFAULT_FIELD_POLYGON_POINTS, dtype=np.int32)
        self.swap_rb = False
        self.save_config()
        print("[RESET] Seluruh parameter HSV & Lapangan dikembalikan ke Default v53.")

