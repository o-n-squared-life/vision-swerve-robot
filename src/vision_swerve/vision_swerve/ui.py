"""``DualWindowUIController``: dua jendela OpenCV beserta trackbar kalibrasi."""

from __future__ import annotations

from typing import List
import cv2
import numpy as np
from .config import YellowFieldConfigManager


class DualWindowUIController:
    """
    Pengelola 2 Jendela OpenCV Sesuai Video Referensi:
    1. "Pengaturan lapangan": Jendela Masking Hitam-Putih + 6 Trackbar Kuning/Lapangan.
    2. "Deteksi Merah/Biru + LAPANGAN": Jendela Kamera Utama + 6 Trackbar Biru & Merah.
    """

    MASK_WINDOW = "Pengaturan lapangan"
    MAIN_WINDOW = "Deteksi Merah/Biru + LAPANGAN"

    def __init__(self, cfg: YellowFieldConfigManager, headless: bool = False):
        self.cfg = cfg
        self.headless = headless
        self.calibrating_field: bool = False
        self.calib_points: List[List[int]] = []
        if not self.headless:
            self._init_windows()

    def _noop(self, _val: int) -> None:
        pass

    def _init_windows(self) -> None:
        p = self.cfg.params
        cv2.namedWindow(self.MASK_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.MASK_WINDOW, 520, 620)

        cv2.createTrackbar("Kuning H", self.MASK_WINDOW, p["kuning_h"], 179, self._noop)
        cv2.createTrackbar("Kuning lebar", self.MASK_WINDOW, p["kuning_lebar"], 40, self._noop)
        cv2.createTrackbar("Kuning S min", self.MASK_WINDOW, p["kuning_s_min"], 255, self._noop)
        cv2.createTrackbar("Kuning V min", self.MASK_WINDOW, p["kuning_v_min"], 255, self._noop)
        cv2.createTrackbar("lap min %", self.MASK_WINDOW, p["lap_min_pct"], 100, self._noop)
        cv2.createTrackbar("pita lantai %", self.MASK_WINDOW, p["pita_lantai_pct"], 100, self._noop)

        cv2.namedWindow(self.MAIN_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.MAIN_WINDOW, 680, 680)

        cv2.createTrackbar("Biru H", self.MAIN_WINDOW, p["biru_h"], 179, self._noop)
        cv2.createTrackbar("Biru lebar", self.MAIN_WINDOW, p["biru_lebar"], 40, self._noop)
        cv2.createTrackbar("Biru S min", self.MAIN_WINDOW, p["biru_s_min"], 255, self._noop)
        cv2.createTrackbar("Merah H", self.MAIN_WINDOW, p["merah_h"], 179, self._noop)
        cv2.createTrackbar("Merah lebar", self.MAIN_WINDOW, p["merah_lebar"], 40, self._noop)
        cv2.createTrackbar("Merah S min", self.MAIN_WINDOW, p["merah_s_min"], 255, self._noop)
        cv2.setMouseCallback(self.MAIN_WINDOW, self._on_mouse_click)

    def start_field_calibration(self) -> None:
        self.calibrating_field = True
        self.calib_points = []
        print("[KALIBRASI LAPANGAN] Klik 4 sudut lapangan kuning (Kiri-Atas -> Kanan-Atas -> Kanan-Bawah -> Kiri-Bawah)!")

    def _on_mouse_click(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if not self.calibrating_field or event != cv2.EVENT_LBUTTONDOWN:
            return
        self.calib_points.append([int(x), int(y)])
        print(f"  -> Titik sudut ke-{len(self.calib_points)}/4: ({x}, {y})")
        if len(self.calib_points) >= 4:
            self.cfg.field_polygon = np.array(self.calib_points[:4], dtype=np.int32)
            self.cfg.save_config()
            self.calibrating_field = False
            self.calib_points = []
            print("[KALIBRASI LAPANGAN] SELESAI! Batas lapangan kuning baru telah disimpan otomatis.")

    def sync_from_trackbars(self) -> None:
        if self.headless:
            return
        p = self.cfg.params
        changed = False
        mapping = [
            (self.MASK_WINDOW, "Kuning H", "kuning_h", 0, 179),
            (self.MASK_WINDOW, "Kuning lebar", "kuning_lebar", 2, 40),
            (self.MASK_WINDOW, "Kuning S min", "kuning_s_min", 5, 255),
            (self.MASK_WINDOW, "Kuning V min", "kuning_v_min", 20, 255),
            (self.MASK_WINDOW, "lap min %", "lap_min_pct", 5, 75),
            (self.MASK_WINDOW, "pita lantai %", "pita_lantai_pct", 10, 100),
            (self.MAIN_WINDOW, "Biru H", "biru_h", 0, 179),
            (self.MAIN_WINDOW, "Biru lebar", "biru_lebar", 2, 40),
            (self.MAIN_WINDOW, "Biru S min", "biru_s_min", 10, 255),
            (self.MAIN_WINDOW, "Merah H", "merah_h", 0, 179),
            (self.MAIN_WINDOW, "Merah lebar", "merah_lebar", 2, 40),
            (self.MAIN_WINDOW, "Merah S min", "merah_s_min", 10, 255),
        ]
        try:
            for win, tb_name, key, lo, hi in mapping:
                val = int(np.clip(cv2.getTrackbarPos(tb_name, win), lo, hi))
                if p[key] != val:
                    p[key] = val
                    changed = True
            if changed:
                self.cfg.save_config()
        except cv2.error:
            pass

    def sync_to_trackbars(self) -> None:
        if self.headless:
            return
        p = self.cfg.params
        try:
            cv2.setTrackbarPos("Kuning H", self.MASK_WINDOW, p["kuning_h"])
            cv2.setTrackbarPos("Kuning lebar", self.MASK_WINDOW, p["kuning_lebar"])
            cv2.setTrackbarPos("Kuning S min", self.MASK_WINDOW, p["kuning_s_min"])
            cv2.setTrackbarPos("Kuning V min", self.MASK_WINDOW, p["kuning_v_min"])
            cv2.setTrackbarPos("lap min %", self.MASK_WINDOW, p["lap_min_pct"])
            cv2.setTrackbarPos("pita lantai %", self.MASK_WINDOW, p["pita_lantai_pct"])

            cv2.setTrackbarPos("Biru H", self.MAIN_WINDOW, p["biru_h"])
            cv2.setTrackbarPos("Biru lebar", self.MAIN_WINDOW, p["biru_lebar"])
            cv2.setTrackbarPos("Biru S min", self.MAIN_WINDOW, p["biru_s_min"])
            cv2.setTrackbarPos("Merah H", self.MAIN_WINDOW, p["merah_h"])
            cv2.setTrackbarPos("Merah lebar", self.MAIN_WINDOW, p["merah_lebar"])
            cv2.setTrackbarPos("Merah S min", self.MAIN_WINDOW, p["merah_s_min"])
        except cv2.error:
            pass

