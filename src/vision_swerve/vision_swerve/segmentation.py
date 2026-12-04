"""Segmentasi HSV lapangan kuning + kotak merah/biru untuk mode NoIR (Raspberry Pi) dan webcam."""

from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np
from .constants import PICAMERA2_AVAILABLE, PROC_SCALE, _KERNEL_CLOSE, _KERNEL_FIELD, _KERNEL_OPEN
from .config import YellowFieldConfigManager
from .preprocessing import _ground_anchored_box_cleanup, _inrange_hue_with_wrap


def segment_field_and_boxes_webcam(
    frame_small_bgr: np.ndarray,
    cfg: YellowFieldConfigManager,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Segmentasi Warna RGB Standar untuk Kamera Laptop / Webcam (VS Code):
    Dikalibrasi dari 6 foto asli BOX BIRU, BOX MERAH, SKYBLOCK (2 warna), dan lantai kuning.
    """
    params = cfg.params
    blurred = cv2.GaussianBlur(frame_small_bgr, (5, 5), 0)
    b_ch, g_ch, r_ch = cv2.split(blurred)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    b_f = b_ch.astype(np.float32)
    g_f = g_ch.astype(np.float32)
    r_f = r_ch.astype(np.float32)

    # 1. Masking Lapangan Kuning (H=15..45 pada kamera RGB normal, termasuk area bayangan gelap di depan kotak)
    mask_kuning_hsv = _inrange_hue_with_wrap(
        hsv,
        params["kuning_h"],
        max(params["kuning_lebar"], 18),
        max(params["kuning_s_min"], 65),
        max(params["kuning_v_min"] - 25, 45),
    )
    yellow_rgb = (r_f > b_f + 30.0) & (g_f > b_f + 24.0) & (np.abs(r_f - g_f) <= 52.0) & (s_ch >= 65) & (v_ch >= 48)
    mask_lap_raw = cv2.bitwise_and(mask_kuning_hsv, np.where(yellow_rgb, 255, 0).astype(np.uint8))
    mask_lap = cv2.morphologyEx(mask_lap_raw, cv2.MORPH_CLOSE, _KERNEL_FIELD, iterations=2)
    mask_lap = cv2.morphologyEx(mask_lap, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    num_lbl, labels, stats_cc, _ = cv2.connectedComponentsWithStats(mask_lap, connectivity=8)
    mask_lapangan_clean = np.zeros_like(mask_lap)
    for lid in range(1, num_lbl):
        if stats_cc[lid, cv2.CC_STAT_AREA] >= 1600:
            mask_lapangan_clean[labels == lid] = 255

    # 2. Masking Warna Biru Cerah Kotak Asli (menolak hoodie biru tua/navy & logo baju pudar)
    s_blue_wc = max(int(params["biru_s_min"]) + 85, 145)
    v_blue_wc = max(int(params["biru_v_min"]) + 65, 105)
    mb_slider = _inrange_hue_with_wrap(
        hsv, params["biru_h"], min(params["biru_lebar"], 16), s_blue_wc, v_blue_wc
    )
    blue_rgb = (
        (b_f >= r_f + 68.0)
        & (b_f >= g_f + 34.0)
        & (b_f >= 1.55 * g_f)
        & (s_ch >= s_blue_wc)
        & (v_ch >= v_blue_wc)
    )
    mb_raw = cv2.bitwise_and(mb_slider, np.where(blue_rgb, 255, 0).astype(np.uint8))
    mb_raw = cv2.bitwise_and(mb_raw, cv2.bitwise_not(mask_lapangan_clean))
    mask_biru = cv2.morphologyEx(mb_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_biru = cv2.morphologyEx(mask_biru, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)

    # 3. Masking Warna Merah Anti-Kulit/Tangan (membuang warna kulit H=8..16, S<95, R/G<1.52)
    s_red_wc = max(int(params["merah_s_min"]) + 50, 95)
    mr_low = cv2.inRange(hsv, (0, s_red_wc, max(params["merah_v_min"], 45)), (7, 255, 255))
    mr_high = cv2.inRange(hsv, (164, s_red_wc, max(params["merah_v_min"], 45)), (179, 255, 255))
    mr_hsv = cv2.bitwise_or(mr_low, mr_high)
    red_rgb = (
        (r_f >= g_f + 44.0)
        & (r_f >= 1.52 * g_f)
        & (r_f >= b_f + 30.0)
        & (s_ch >= s_red_wc)
        & (v_ch >= 48)
    )
    mr_raw = cv2.bitwise_and(mr_hsv, np.where(red_rgb, 255, 0).astype(np.uint8))
    mr_raw = cv2.bitwise_and(mr_raw, cv2.bitwise_not(mask_biru))
    mr_raw = cv2.bitwise_and(mr_raw, cv2.bitwise_not(mask_lapangan_clean))
    mask_merah = cv2.morphologyEx(mr_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)

    return mask_lapangan_clean, mask_biru, mask_merah, True

def segment_field_and_boxes_noir(
    frame_small_bgr: np.ndarray,
    cfg: YellowFieldConfigManager,
    min_area_scaled: float = 337.5,
    camera_mode: str = "noir"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    if camera_mode == "webcam":
        return segment_field_and_boxes_webcam(frame_small_bgr, cfg)
    """
    Segmentasi Warna & Bentuk Terpadu untuk Kamera NoIR V2 (Versi v31):
    - Menangani bayangan kotak atas pada kotak bawah saat bertumpuk (baik sewarna
      `BIRU+BIRU` / `MERAH+MERAH` maupun beda warna `BIRU+MERAH` / `MERAH+BIRU`).
    - Mempertahankan ketajaman batas kotak tunggal di dalam dan di luar lapangan.
    """
    params = cfg.params
    blurred = cv2.GaussianBlur(frame_small_bgr, (5, 5), 0)
    b_ch, g_ch, r_ch = cv2.split(blurred)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    v_red = clahe.apply(v_ch)
    hsv_for_red = cv2.merge((h_ch, s_ch, v_red))

    b_f = b_ch.astype(np.float32)
    g_f = g_ch.astype(np.float32)
    r_f = r_ch.astype(np.float32)

    h_s, w_s = h_ch.shape[:2]

    # Ambil median warna lantai lapangan pada area bersih
    fl_y1 = min(int(345 * PROC_SCALE), h_s - 25)
    fl_y2 = min(int(430 * PROC_SCALE), h_s - 4)
    fl_x1 = int(60 * PROC_SCALE)
    fl_x2 = int(480 * PROC_SCALE)
    if fl_y2 > fl_y1:
        sub_b = b_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2]
        sub_g = g_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2]
        sub_r = r_f[fl_y1:fl_y2:2, fl_x1:fl_x2:2]
        clean_fl = ((sub_b - sub_r) < 95.0) & (sub_g >= 85.0)
        if np.count_nonzero(clean_fl) >= 25:
            floor_b_med = float(np.percentile(sub_b[clean_fl], 75))
            floor_g_med = float(np.percentile(sub_g[clean_fl], 75))
            floor_r_med = float(np.percentile(sub_r[clean_fl], 75))
        else:
            floor_b_med = float(np.percentile(sub_b, 75))
            floor_g_med = float(np.percentile(sub_g, 75))
            floor_r_med = float(np.percentile(sub_r, 75))
    else:
        floor_b_med, floor_g_med, floor_r_med = 120.0, 145.0, 145.0

    mask_kuning_hsv = _inrange_hue_with_wrap(
        hsv,
        params["kuning_h"],
        min(params["kuning_lebar"], 22),
        max(params["kuning_s_min"], 35),
        params["kuning_v_min"],
    )
    yellow_bottom_ratio = (
        float(np.count_nonzero(mask_kuning_hsv[int(h_s * 0.60):, :]))
        / float(max(mask_kuning_hsv[int(h_s * 0.60):, :].size, 1))
    )
    has_pure_yellow_carpet = (not PICAMERA2_AVAILABLE) and (yellow_bottom_ratio >= 0.20)

    if has_pure_yellow_carpet:
        mask_lap = cv2.morphologyEx(mask_kuning_hsv, cv2.MORPH_CLOSE, _KERNEL_FIELD, iterations=1)
        mask_lap = cv2.morphologyEx(mask_lap, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
        cnts_k, _ = cv2.findContours(mask_lap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask_lapangan_clean = np.zeros_like(mask_lap)
        for ck in cnts_k:
            if cv2.contourArea(ck) >= 150:
                cv2.drawContours(mask_lapangan_clean, [ck], -1, 255, -1)

        mb_raw = _inrange_hue_with_wrap(
            hsv, params["biru_h"], params["biru_lebar"], max(params["biru_s_min"], 150), params["biru_v_min"]
        )
        mb_raw = cv2.bitwise_and(mb_raw, cv2.bitwise_not(mask_lapangan_clean))
        mask_biru = cv2.morphologyEx(mb_raw, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
        mask_biru = cv2.morphologyEx(mask_biru, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)

        mr_raw = _inrange_hue_with_wrap(
            hsv, 170, 18, max(params["merah_s_min"], 135), params["merah_v_min"]
        )
        mr_raw = cv2.bitwise_and(mr_raw, cv2.bitwise_not(mask_biru))
        mr_raw = cv2.bitwise_and(mr_raw, cv2.bitwise_not(mask_lapangan_clean))
        mask_merah = cv2.morphologyEx(mr_raw, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
        mask_merah = cv2.morphologyEx(mr_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
        return mask_lapangan_clean, mask_biru, mask_merah, True

    # ==========================================================================
    # DETEKTOR UTAMA RASPBERRY PI 3 + CAMERA NoIR V2 (VERSI v53)
    # ==========================================================================
    valid_zone = np.zeros((h_s, w_s), dtype=np.uint8)
    y_top = max(0, int(44 * PROC_SCALE))
    y_bot = min(h_s, int(448 * PROC_SCALE))
    x_pad = int(20 * PROC_SCALE)
    valid_zone[y_top:y_bot, x_pad:w_s - x_pad] = 255

    rel_bg = (b_f - g_f) - (floor_b_med - floor_g_med)
    rel_br = (b_f - r_f) - (floor_b_med - floor_r_med)
    rel_rg = (r_f - g_f) - (floor_r_med - floor_g_med)
    g_drop = floor_g_med - g_f
    r_drop = floor_r_med - r_f

    y_grid = np.arange(h_s, dtype=np.int32)[:, None]
    x_grid = np.arange(w_s, dtype=np.int32)[None, :]
    in_field_x_span = (x_grid >= int(80 * PROC_SCALE)) & (x_grid <= int(378 * PROC_SCALE))

    # 1. DETEKSI KOTAK BIRU (Akurat untuk Kotak Tunggal, Tumpukan Beda Warna, & Tumpukan Sewarna BIRU+BIRU)
    mb_slider = _inrange_hue_with_wrap(
        hsv,
        params["biru_h"],
        params["biru_lebar"],
        params["biru_s_min"],
        params["biru_v_min"],
    )
    mb_noir_std = cv2.inRange(
        hsv, (100, max(params["biru_s_min"], 50), params["biru_v_min"]), (118, 255, 255)
    )
    mb_hsv = cv2.bitwise_or(mb_slider, mb_noir_std)

    blue_core = (
        (mb_hsv > 0)
        & (
            (
                (rel_bg >= 62.0)
                & (rel_br >= 58.0)
                & (rel_rg <= 14.0)
                & (g_drop >= 24.0)
                & ((floor_g_med >= 156.0) | (g_f <= 0.50 * b_f) | (g_drop >= 38.0))
                & ((g_f - r_f) >= 18.0)
                & (r_f < 0.66 * g_f)
            )
            | (
                (h_ch >= 106)
                & (rel_bg >= 48.0)
                & (rel_br >= 95.0)
                & (rel_rg <= -25.0)
                & (g_drop >= 24.0)
                & (g_f <= 0.54 * b_f)
                & ((g_f - r_f) >= 18.0)
                & (r_f < 0.66 * g_f)
            )
            | (
                (floor_g_med <= 148.0)
                & (h_ch >= 108)
                & (h_ch <= 120)
                & (s_ch >= 165)
                & (b_f >= floor_b_med - 12.0)
                & (g_f <= 108.0)
                & (r_f <= 72.0)
                & (rel_bg >= 34.0)
                & (rel_br >= 38.0)
                & (rel_rg <= -12.0)
                & (r_drop >= 24.0)
                & (g_drop >= 14.0)
                & (g_f <= 0.50 * b_f)
                & (r_f <= 0.45 * b_f)
                & ((g_f - r_f) >= 8.0)
            )
            | (
                # Cabang Biru Murni Tahan Segala Cahaya (v50): menangkap seluruh badan Kotak Biru
                # termasuk sisi yang terkena pantulan sinar matahari pagi tanpa menangkap dinding kosong.
                (h_ch >= 102)
                & (h_ch <= 120)
                & (s_ch >= 180)
                & (v_ch >= 95)
                & (b_f >= g_f + 76.0)
                & (b_f >= r_f + 122.0)
                & (g_f <= 0.52 * b_f)
                & (r_f <= 0.44 * g_f)
                & (g_drop >= 16.0)
            )
        )
        & ((~((floor_b_med >= 151.0) & (floor_b_med <= 160.0) & (floor_g_med >= 127.0) & (floor_g_med <= 133.0))) | ((g_f <= 68.0) & (g_f <= 0.39 * b_f) & (s_ch >= 205)))
        & (b_f > g_f + 16.0)
        & (b_f > r_f + 28.0)
        & (valid_zone > 0)
    )
    mask_biru_raw = np.where(blue_core, 255, 0).astype(np.uint8)
    mask_biru = cv2.morphologyEx(mask_biru_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_biru = cv2.morphologyEx(mask_biru, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_biru = _ground_anchored_box_cleanup(mask_biru, min_area_scaled)

    cnts_b, _ = cv2.findContours(mask_biru, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cb in cnts_b:
        if cv2.contourArea(cb) >= min_area_scaled:
            bx, by, bw, bh = cv2.boundingRect(cb)
            by2_ext = min(y_bot, by + bh + 18)
            if by2_ext > by + bh:
                sub_ext = (
                    (mb_hsv[by + bh:by2_ext, bx:bx + bw] > 0)
                    & (rel_bg[by + bh:by2_ext, bx:bx + bw] >= 28.0)
                    & (rel_br[by + bh:by2_ext, bx:bx + bw] >= 34.0)
                    & (g_drop[by + bh:by2_ext, bx:bx + bw] >= 12.0)
                )
                mask_biru[by + bh:by2_ext, bx:bx + bw] = np.where(
                    sub_ext, 255, mask_biru[by + bh:by2_ext, bx:bx + bw]
                )

    # 2. DETEKSI KOTAK MERAH (Menangkap Kotak Merah Tunggal, Tumpukan Beda Warna, & Tumpukan Sewarna MERAH+MERAH)
    mr_slider = _inrange_hue_with_wrap(
        hsv_for_red,
        params["merah_h"],
        params["merah_lebar"],
        params["merah_s_min"],
        params["merah_v_min"],
    )
    mr_low = cv2.inRange(
        hsv_for_red, (0, max(params["merah_s_min"], 40), params["merah_v_min"]), (22, 255, 255)
    )
    mr_high = cv2.inRange(
        hsv_for_red, (111, max(params["merah_s_min"], 40), params["merah_v_min"]), (180, 255, 255)
    )
    mask_merah_hsv = cv2.bitwise_or(mr_slider, cv2.bitwise_or(mr_low, mr_high))

    not_reflection_seam = (
        in_field_x_span
        | (x_grid >= int(455 * PROC_SCALE))
        | (x_grid <= int(75 * PROC_SCALE))
    )
    # Adaptif terhadap cahaya matahari pagi/siang & kondisi backlight jendela terang (v52)
    is_backlit_daylight = (floor_g_med <= 135.0) and (floor_b_med <= 178.0) and ((floor_b_med - floor_r_med) >= 80.0)
    is_sunlight_nir = (not is_backlit_daylight) and ((floor_b_med >= 170.0) or ((floor_b_med - floor_r_med) >= 82.0))
    g_drop_max_red = max(108.0, float(floor_g_med) - 28.0)
    # Masking silau jendela matahari agar tidak memicu deteksi palsu kotak merah / menyatu dengan kotak merah
    glare_v_thr = 218 if (is_sunlight_nir or is_backlit_daylight) else 230
    window_glare_core = np.where((v_ch >= glare_v_thr) & (s_ch <= 160), 255, 0).astype(np.uint8)
    window_glare_halo = cv2.dilate(window_glare_core, _KERNEL_CLOSE, iterations=1)
    not_sunlit_window = (v_ch <= (216 if (is_sunlight_nir or is_backlit_daylight) else 222)) & (window_glare_halo == 0)
    # Saat NIR matahari langsung aktif (lantai terang): tolak dinding ungu & lantai pink pucat.
    # Saat backlight jendela sangat kuat (lantai & sisi depan kotak gelap, floor_g<=118):
    # Kotak Merah asli punya H>=120, S>=135, R-G>=4, R/B>=0.41, rel_rg>=36 (dinding kanan punya H=118, R-G=-5, R/B=0.35).
    if is_backlit_daylight:
        red_sunlight_purity = (
            ((h_ch >= 120) | (h_ch <= 18))
            & (s_ch >= 135)
            & ((r_f - g_f) >= 4.0)
            & (r_f >= 0.41 * b_f)
            & (rel_rg >= 24.0)
        )
    elif is_sunlight_nir:
        red_sunlight_purity = (
            ((h_ch >= 122) | (h_ch <= 18))
            & (s_ch >= 120)
            & (
                (((r_f - g_f) >= 22.0) & (r_f >= 0.48 * b_f))
                | (((r_f - g_f) >= 10.0) & (r_f >= 0.51 * b_f) & (rel_rg >= 45.0))
            )
        )
    else:
        red_sunlight_purity = np.ones((h_s, w_s), dtype=bool)

    red_sun_ir = (
        (not_reflection_seam | (is_sunlight_nir & ((r_f - g_f) >= 22.0) & (s_ch >= 130)))
        & not_sunlit_window
        & red_sunlight_purity
        & (h_ch >= 122)
        & (h_ch <= 179)
        & (s_ch >= 115)
        & ((r_f - g_f) >= 16.0)
        & (rel_bg >= 34.0)
        & (g_f <= 0.48 * b_f)
        & (r_f >= 72.0)
        & (g_drop >= 18.0)
        & (g_drop <= g_drop_max_red)
        & (r_drop <= 22.0)
    )
    red_warm_std = (
        not_sunlit_window
        & (r_f > g_f + 35.0)
        & (r_f > b_f + 25.0)
        & (g_drop >= 24.0)
        & (g_drop <= g_drop_max_red)
    )
    red_noir_rel = (
        not_sunlit_window
        & red_sunlight_purity
        & (h_ch >= 111)
        & (rel_rg >= 24.0)
        & (rel_br <= 36.0)
        & (rel_bg <= 65.0)
        & ((g_drop >= 56.0) | (rel_bg >= 36.0))
        & (g_drop >= 44.0)
        & (g_drop <= g_drop_max_red)
        & (r_drop <= 62.0)
        & (r_f >= 46.0)
        & (r_f >= 0.78 * g_f)
        & ((r_f - g_f) >= -15.0)
        & ((r_f < 120.0) | ((r_f - g_f) >= 22.0))
        & (
            (h_ch <= 118)
            | (g_drop >= 58.0)
            | (
                not_reflection_seam
                & (rel_bg >= 38.0)
                & ((r_f - g_f) >= 18.0)
                & (g_f <= 0.48 * b_f)
            )
        )
        & (v_ch >= 45)
        & (v_ch <= 208)
    )
    # Cabang khusus Kotak Merah Bawah yang terbayangi oleh kotak di atasnya (seperti pada image_36f79d.jpg
    # maupun pada tumpukan 2 Kotak Merah sewarna MERAH+MERAH)
    # Deteksi bayangan kotak bawah yang berada tepat di bawah kotak atas pada tumpukan
    upper_stack_column = np.zeros((h_s, w_s), dtype=bool)
    for cb_up in cnts_b:
        if cv2.contourArea(cb_up) >= min_area_scaled:
            ubx, uby, ubw, ubh = cv2.boundingRect(cb_up)
            if uby <= int(135 * PROC_SCALE) and (uby + ubh) <= int(225 * PROC_SCALE) and ubw >= int(52 * PROC_SCALE):
                upper_stack_column[max(0, uby + ubh - 6):min(h_s, int(340 * PROC_SCALE)), max(0, ubx - 6):min(w_s, ubx + ubw + 6)] = True
    # Juga cek kandidat kotak merah atas pada y <= 115*PROC_SCALE
    upper_red_cand = (
        (y_grid >= y_top)
        & (y_grid <= int(205 * PROC_SCALE))
        & (x_grid >= int(80 * PROC_SCALE))
        & (x_grid <= int(425 * PROC_SCALE))
        & (mask_merah_hsv > 0)
        & (red_sun_ir | red_warm_std | red_noir_rel)
        & (mask_biru == 0)
    )
    cnts_ur, _ = cv2.findContours(np.where(upper_red_cand, 255, 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cur in cnts_ur:
        if cv2.contourArea(cur) >= min_area_scaled * 0.75:
            urx, ury, urw, urh = cv2.boundingRect(cur)
            if ury <= int(115 * PROC_SCALE) and urw >= int(56 * PROC_SCALE):
                upper_stack_column[max(0, ury + urh - 4):min(h_s, int(330 * PROC_SCALE)), max(0, urx - 4):min(w_s, urx + urw + 4)] = True

    red_stack_shadow = (
        upper_stack_column
        & (h_ch >= 112)
        & (h_ch <= 179)
        & (s_ch >= 90)
        & (v_ch >= 32)
        & (v_ch <= 198)
        & (rel_rg >= 18.0)
        & (rel_bg >= 18.0)
        & (rel_bg <= 92.0)
        & (rel_br <= 42.0)
        & (g_drop >= 46.0)
        & (g_drop <= 136.0)
        & (r_drop <= 88.0)
        & (r_f >= 32.0)
        & (r_f >= 0.78 * g_f)
    )

    not_blue = (mask_biru == 0) & (mask_biru_raw == 0)

    # Cabang khusus Kotak Merah ATAS yang bertumpuk tepat di atas Kotak Biru:
    # Di posisi atas, Kotak Merah lebih dekat ke lampu plafon (S turun, V naik, g_drop turun,
    # dan bagian atasnya bisa melampaui y=92). Zona ini HANYA aktif di kolom tepat di atas Kotak Biru
    # yang sudah terdeteksi di lantai agar tidak menimbulkan false positive pada kondisi berjejer.
    red_above_blue_mask = np.zeros((h_s, w_s), dtype=bool)
    red_top_y_limit = max(0, int(44 * PROC_SCALE))
    for cb_low in cnts_b:
        if cv2.contourArea(cb_low) >= min_area_scaled:
            lbx, lby, lbw, lbh = cv2.boundingRect(cb_low)
            if (lby + lbh) >= int(275 * PROC_SCALE) and lbw >= int(48 * PROC_SCALE):
                ay1 = max(red_top_y_limit, lby - int(round(1.16 * lbh)))
                ay2 = min(h_s, lby + 4)
                ax1 = max(0, lbx - 4)
                ax2 = min(w_s, lbx + lbw + 4)
                if ay2 > ay1 + 10 and ax2 > ax1 + 10:
                    sub_h = h_ch[ay1:ay2, ax1:ax2]
                    sub_s = s_ch[ay1:ay2, ax1:ax2]
                    sub_v = v_ch[ay1:ay2, ax1:ax2]
                    sub_rf = r_f[ay1:ay2, ax1:ax2]
                    sub_gf = g_f[ay1:ay2, ax1:ax2]
                    sub_rel_rg = rel_rg[ay1:ay2, ax1:ax2]
                    sub_rel_br = rel_br[ay1:ay2, ax1:ax2]
                    sub_g_drop = g_drop[ay1:ay2, ax1:ax2]
                    sub_not_b = not_blue[ay1:ay2, ax1:ax2]

                    s_floor_top = max(int(params["merah_s_min"]) - 12, 32)
                    cand_top_red = (
                        ((sub_h >= 110) | (sub_h <= 24))
                        & (sub_s >= s_floor_top)
                        & (sub_v >= 34)
                        & (sub_v <= 242)
                        & (sub_rel_rg >= 14.0)
                        & (sub_rel_br <= 42.0)
                        & (sub_g_drop >= 10.0)
                        & (sub_g_drop <= 135.0)
                        & (sub_rf >= 36.0)
                        & (sub_rf >= 0.74 * sub_gf)
                        & ((sub_rf - sub_gf) >= -16.0)
                        & sub_not_b
                    )
                    # Hanya aktifkan jika cukup banyak piksel merah padat (mencegah noise dinding kosong)
                    fill_ratio = float(np.count_nonzero(cand_top_red)) / float(max(cand_top_red.size, 1))
                    if fill_ratio >= 0.24:
                        red_above_blue_mask[ay1:ay2, ax1:ax2] |= cand_top_red

    # Cabang Merah Kardus Murni (v50): tidak tergantung batas rel_bg<=65 atau not_reflection_seam,
    # menangkap Kotak Merah asli di bawah matahari pagi/siang (H>=121, S>=145, R-G>=24, R/B>=0.50)
    # sekaligus menolak dinding ungu (R-G<=12, R/B<=0.48) dan lantai kayu (R-G<=8, S<=135).
    red_cardboard_pure = (
        not_sunlit_window
        & (
            (
                ((h_ch >= 121) | (h_ch <= 18))
                & (s_ch >= 145)
                & (v_ch >= 90)
                & (v_ch <= 216)
                & ((r_f - g_f) >= 24.0)
                & (r_f >= 0.52 * b_f)
                & (g_drop >= 35.0)
            )
            | (
                is_backlit_daylight
                & ((h_ch >= 120) | (h_ch <= 18))
                & (s_ch >= 140)
                & (v_ch >= 75)
                & (v_ch <= 190)
                & ((r_f - g_f) >= 4.0)
                & (r_f >= 0.41 * b_f)
                & (rel_rg >= 24.0)
                & (g_drop >= 32.0)
            )
            | (
                ((h_ch >= 122) | (h_ch <= 18))
                & (s_ch >= 125)
                & (v_ch >= 85)
                & (v_ch <= 212)
                & ((r_f - g_f) >= 10.0)
                & (r_f >= 0.52 * b_f)
                & (rel_rg >= 48.0)
                & (g_drop >= 45.0)
            )
        )
    )

    mask_merah_raw = np.where(
        (
            (mask_merah_hsv > 0)
            & (red_sun_ir | red_warm_std | red_noir_rel | red_stack_shadow | red_cardboard_pure)
            & not_blue
            & (valid_zone > 0)
        )
        | red_above_blue_mask,
        255,
        0,
    ).astype(np.uint8)

    mask_merah = cv2.morphologyEx(mask_merah_raw, cv2.MORPH_CLOSE, _KERNEL_CLOSE, iterations=1)
    mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_OPEN, _KERNEL_OPEN, iterations=1)
    mask_merah = _ground_anchored_box_cleanup(mask_merah, min_area_scaled)

    # Saring bercak pantulan kecil/jendela dinding di tepi luar yang melayang di atas lantai
    # (kecuali jika bertumpuk tepat di atas Kotak Biru atau Kotak Merah bawah)
    cnts_m, _ = cv2.findContours(mask_merah, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cm in cnts_m:
        mx, my, mw, mh = cv2.boundingRect(cm)
        by_check1 = min(h_s - 1, max(0, my + mh - 4))
        by_check2 = min(h_s, my + mh + int(130 * PROC_SCALE))
        has_box_below = (
            np.count_nonzero(mask_biru[by_check1:by_check2, mx:mx + mw]) >= int(0.28 * mw * 8)
            or np.count_nonzero(mask_merah[ min(h_s - 1, my + mh + 2):by_check2, mx:mx + mw]) >= int(0.28 * mw * 8)
        )
        # Tolak jendela/dinding silau matahari di sisi kiri/kanan (kotak kardus matte tidak punya piksel silau V>=232)
        roi_v_m = v_ch[my:my + mh, mx:mx + mw]
        glare_ratio_m = float(np.count_nonzero(roi_v_m >= 232)) / float(max(roi_v_m.size, 1))
        if glare_ratio_m >= 0.025 and (mx + mw >= int(445 * PROC_SCALE) or mx <= int(95 * PROC_SCALE)):
            cv2.drawContours(mask_merah, [cm], -1, 0, -1)
            continue
        if mx < int(75 * PROC_SCALE) or mx >= int(435 * PROC_SCALE):
            if not has_box_below:
                if min(mw, mh) < int(68 * PROC_SCALE) or (my + mh) <= int(308 * PROC_SCALE):
                    cv2.drawContours(mask_merah, [cm], -1, 0, -1)
        elif (my + mh) <= int(280 * PROC_SCALE) and not has_box_below:
            # Bercak dinding belakang yang melayang tanpa kotak dasar di bawahnya
            if min(mw, mh) < int(72 * PROC_SCALE):
                cv2.drawContours(mask_merah, [cm], -1, 0, -1)

    # Ekstensi Vertikal Utuh untuk Kotak Merah (Baik di Lantai maupun Saat Ditumpuk)
    cnts_m2, _ = cv2.findContours(mask_merah, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cm in cnts_m2:
        if cv2.contourArea(cm) >= min_area_scaled:
            mx, my, mw, mh = cv2.boundingRect(cm)
            by_seam1 = min(h_s - 1, max(0, my + mh - 4))
            by_seam2 = min(h_s, my + mh + 18)
            on_top_of_blue = (
                np.count_nonzero(mask_biru[by_seam1:by_seam2, mx:mx + mw]) >= int(0.25 * mw)
            )
            if ((my + mh) >= int(255 * PROC_SCALE) or on_top_of_blue) and mw >= int(52 * PROC_SCALE):
                target_top_y = max(int(44 * PROC_SCALE) if on_top_of_blue else y_top, (my + mh) - int(round(0.95 * mw)))
                if target_top_y < my:
                    sub_top = (
                        ((h_ch[target_top_y:my, mx:mx + mw] >= 111) | (h_ch[target_top_y:my, mx:mx + mw] <= 20))
                        & (s_ch[target_top_y:my, mx:mx + mw] >= 55)
                        & (v_ch[target_top_y:my, mx:mx + mw] <= 238)
                        & (g_drop[target_top_y:my, mx:mx + mw] >= 16.0)
                        & (rel_rg[target_top_y:my, mx:mx + mw] >= 14.0)
                        & (r_f[target_top_y:my, mx:mx + mw] >= 0.68 * g_f[target_top_y:my, mx:mx + mw])
                        & (mask_biru[target_top_y:my, mx:mx + mw] == 0)
                    )
                    if float(np.count_nonzero(sub_top)) / float(max(sub_top.size, 1)) >= 0.35:
                        mask_merah[target_top_y:my, mx:mx + mw] = np.where(
                            sub_top, 255, mask_merah[target_top_y:my, mx:mx + mw]
                        )
                        mask_merah[target_top_y:my + mh, mx:mx + mw] = cv2.morphologyEx(
                            mask_merah[target_top_y:my + mh, mx:mx + mw],
                            cv2.MORPH_CLOSE,
                            _KERNEL_CLOSE,
                            iterations=1,
                        )

    # 3. MASKING LAPANGAN KUNING AKURAT UNTUK JENDELA "Pengaturan lapangan"
    poly_small = np.round(cfg.field_polygon.astype(np.float32) * PROC_SCALE).astype(np.int32)
    poly_mask = np.zeros((h_s, w_s), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly_small], 255)
    v_floor_min = max(40, min(int(params["kuning_v_min"]), 120) - 40)
    floor_surface = ((v_ch >= v_floor_min) | (mask_kuning_hsv > 0)) & (mask_biru == 0) & (mask_merah == 0)
    mask_lap = np.where((poly_mask > 0) & floor_surface, 255, 0).astype(np.uint8)
    mask_lapangan_clean = cv2.morphologyEx(mask_lap, cv2.MORPH_CLOSE, _KERNEL_FIELD, iterations=2)

    return mask_lapangan_clean, mask_biru, mask_merah, False

