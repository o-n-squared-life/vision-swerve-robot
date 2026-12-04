"""Detektor utama ``detect_objects_on_yellow_field`` beserta evaluasi bentuk dan kandidat skyblock."""

from __future__ import annotations

from typing import List
from typing import Optional
from typing import Tuple
import cv2
import math
import numpy as np
from .constants import BASE_MIN_CONTOUR_AREA, MIN_RECTANGULARITY, MIN_SOLIDITY, MIN_SQUARE_ASPECT, PROC_SCALE
from .models import DetectedObject, DetectionStats
from .config import YellowFieldConfigManager
from .tracking import _GLOBAL_STACK_STABILIZER
from .segmentation import segment_field_and_boxes_noir
from .geometry import _resolve_stacked_targets_yellow_field, apply_size_criteria_for_skyblock, compute_yellow_floor_contact_pct
from .priority import assign_pickup_priority_order


def evaluate_square_shape(
    cnt: np.ndarray,
    min_area: float,
    strict_rigid_box: bool = False
) -> Tuple[bool, float, Optional[np.ndarray], Optional[np.ndarray]]:
    area = cv2.contourArea(cnt)
    if area < min_area:
        return False, 0.0, None, None

    hull = cv2.convexHull(cnt)
    hull_area = max(cv2.contourArea(hull), 1.0)
    solidity = area / hull_area
    min_sol = 0.85 if strict_rigid_box else MIN_SOLIDITY
    if solidity < min_sol:
        return False, 0.0, None, None

    rot_rect = cv2.minAreaRect(hull)
    (_, _), (rot_w, rot_h), _ = rot_rect
    if rot_w < 6 or rot_h < 6:
        return False, 0.0, None, None

    rot_aspect = min(rot_w, rot_h) / max(rot_w, rot_h)
    rot_area = max(float(rot_w * rot_h), 1.0)
    rectangularity = min(hull_area / rot_area, 1.0)

    min_rect = 0.76 if strict_rigid_box else MIN_RECTANGULARITY
    min_asp = 0.46 if strict_rigid_box else MIN_SQUARE_ASPECT
    direct_fill = area / rot_area
    if rot_aspect < min_asp or rectangularity < min_rect or (strict_rigid_box and direct_fill < 0.75):
        return False, 0.0, None, None

    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.04 * peri, True)
    if not (4 <= len(approx) <= 8):
        return False, 0.0, None, None

    rot_box_pts = cv2.boxPoints(rot_rect)
    rect_score = np.clip((rectangularity - 0.48) / 0.42, 0.0, 1.0)
    aspect_score = np.clip((rot_aspect - 0.26) / 0.58, 0.0, 1.0)
    solidity_score = np.clip((solidity - 0.50) / 0.40, 0.0, 1.0)

    shape_score = 0.45 * rect_score + 0.30 * aspect_score + 0.25 * solidity_score
    return True, float(np.clip(shape_score, 0.0, 1.0)), approx, rot_box_pts

def _separate_narrow_top_crown(mask_color: np.ndarray) -> np.ndarray:
    """
    Memisahkan bagian atas sempit (misalnya separuh warna SKYBLOCK 20x20 cm yang
    menyentuh kotak besar 35x35 cm berwarna sama di bawahnya pada TOWER 3 tingkat)
    dengan memotong tepat pada garis bahu tempat lebar baris menyempit <= 74%.
    """
    out = mask_color.copy()
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 30 or h < 36:
            continue
        roi = out[y:y + h, x:x + w]
        row_w = np.count_nonzero(roi, axis=1)
        bot_med = float(np.median(row_w[int(h * 0.45):int(h * 0.92)]))
        if bot_med < 28.0:
            continue
        # Cari baris transisi dari puncak sempit (<= 0.76 * bot_med) ke badan kotak besar (>= 0.86 * bot_med)
        narrow_rows = np.where((row_w > 0) & (row_w <= 0.76 * bot_med))[0]
        wide_rows = np.where(row_w >= 0.86 * bot_med)[0]
        if len(narrow_rows) >= 5 and len(wide_rows) >= 12:
            first_wide = int(wide_rows[0])
            narrow_above = narrow_rows[narrow_rows < first_wide]
            if len(narrow_above) >= 5 and first_wide >= 6:
                # Potong tipis 3px tepat di garis bahu agar mahkota SKYBLOCK terpisah bersih dari kotak besar di bawahnya
                y_cut = y + first_wide
                out[max(0, y_cut - 2):min(out.shape[0], y_cut + 1), x:x + w] = 0
    return out

def _extract_skyblock_candidates(
    mask_biru_small: np.ndarray,
    mask_merah_small: np.ndarray,
    min_area_scaled: float,
    inv_scale: float,
) -> Tuple[List[Tuple[float, np.ndarray, np.ndarray, float, Tuple[int, int, int, int]]], np.ndarray, np.ndarray]:
    """
    Mendeteksi objek ke-3: SKYBLOCK (1 kotak tunggal berukuran lebih kecil dengan
    2 warna berbeda — Merah & Biru tersusun atas-bawah membentuk 1 kubus utuh).
    Membedakan SKYBLOCK dari:
    - Tumpukan 2 kotak besar (union h/w >= 1.50 karena tiap kotak berbentuk kubus),
    - 2 kotak besar berjejer samping (selisih cx besar, selisih cy kecil).
    Piksel SKYBLOCK yang tervalidasi dihapus dari mask_biru_small & mask_merah_small
    agar SKYBLOCK terbaca sebagai 1 objek tunggal (tidak ganda).
    """
    mb_out = mask_biru_small.copy()
    mr_out = mask_merah_small.copy()
    combined_rb = cv2.bitwise_or(mb_out, mr_out)
    # Jembatan vertikal tipis untuk menyatukan garis lipatan karton antara sisi biru & merah pada Skyblock
    k_both = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    combined_closed = cv2.morphologyEx(combined_rb, cv2.MORPH_CLOSE, k_both, iterations=1)

    cnts_comb, _ = cv2.findContours(combined_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    skyblocks: List[Tuple[float, np.ndarray, np.ndarray, float, Tuple[int, int, int, int]]] = []
    min_sky_area_s = max(180.0, min_area_scaled * 0.55)

    for cnt in cnts_comb:
        area_s = cv2.contourArea(cnt)
        if area_s < min_sky_area_s:
            continue

        x_s, y_s, w_s, h_s = cv2.boundingRect(cnt)
        if w_s < 16 or h_s < 16:
            continue

        # Jika kontur gabungan adalah menara tinggi (hw_ratio > 1.36), cek apakah puncaknya adalah SKYBLOCK sempit
        hw_ratio = float(h_s) / float(max(w_s, 1))
        if hw_ratio > 1.36 and h_s >= 70:
            roi_c = combined_rb[y_s:y_s + h_s, x_s:x_s + w_s]
            rw_c = np.count_nonzero(roi_c, axis=1)
            bot_w_c = float(np.median(rw_c[int(h_s * 0.45):int(h_s * 0.90)]))
            wide_c = np.where(rw_c >= 0.84 * bot_w_c)[0]
            if len(wide_c) >= 12 and int(wide_c[0]) >= 18:
                crown_h = int(wide_c[0])
                crown_roi = combined_closed[y_s:y_s + crown_h, x_s:x_s + w_s]
                c_cnts, _ = cv2.findContours(crown_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if c_cnts:
                    c_best = max(c_cnts, key=cv2.contourArea)
                    cx_c, cy_c, cw_c, ch_c = cv2.boundingRect(c_best)
                    if cw_c >= 16 and ch_c >= 16 and (0.60 <= float(ch_c) / float(max(cw_c, 1)) <= 1.38):
                        cnt = c_best + np.array([[[x_s, y_s]]], dtype=np.int32)
                        x_s, y_s, w_s, h_s = x_s + cx_c, y_s + cy_c, cw_c, ch_c
                        hw_ratio = float(h_s) / float(max(w_s, 1))
        if not (0.60 <= hw_ratio <= 1.36):
            continue
        # Jika kontur menyentuh tepi bawah layar dan tingginya > 1.12*lebar, itu adalah tumpukan 2 kotak besar
        # yang baru masuk setengah dari bawah (bukan SKYBLOCK!)
        if (y_s + h_s) >= (mb_out.shape[0] - 4) and hw_ratio > 1.12:
            continue

        sub_b = mb_out[y_s:y_s + h_s, x_s:x_s + w_s]
        sub_r = mr_out[y_s:y_s + h_s, x_s:x_s + w_s]
        b_px = int(cv2.countNonZero(sub_b))
        r_px = int(cv2.countNonZero(sub_r))
        tot_px = b_px + r_px
        if b_px < 65 or r_px < 65 or tot_px < int(min_sky_area_s * 0.70):
            continue

        # Kedua warna harus hadir seimbang (masing-masing >= 18% dari total piksel warna kotak)
        b_ratio = float(b_px) / float(tot_px)
        r_ratio = float(r_px) / float(tot_px)
        if b_ratio < 0.14 or r_ratio < 0.14:
            continue

        # Verifikasi 2 warna berdampingan membentuk 1 kubus SKYBLOCK (mendukung tegak, miring, DAN tidur 90 derajat kiri-kanan!)
        by_pts, bx_pts = np.nonzero(sub_b)
        ry_pts, rx_pts = np.nonzero(sub_r)
        b_cx, b_cy = float(np.mean(bx_pts)), float(np.mean(by_pts))
        r_cx, r_cy = float(np.mean(rx_pts)), float(np.mean(ry_pts))
        dx_br = abs(b_cx - r_cx)
        dy_br = abs(b_cy - r_cy)
        dist_br = math.hypot(dx_br, dy_br)
        if dist_br < 0.20 * float(min(w_s, h_s)):
            continue

        b_h_span = float(np.percentile(by_pts, 95) - np.percentile(by_pts, 5))
        r_h_span = float(np.percentile(ry_pts, 95) - np.percentile(ry_pts, 5))
        b_w_span = float(np.percentile(bx_pts, 95) - np.percentile(bx_pts, 5))
        r_w_span = float(np.percentile(rx_pts, 95) - np.percentile(rx_pts, 5))

        # Orientasi A: Tegak / Miring (warna tersusun atas-bawah atau diagonal)
        is_vert_diag_sky = (
            min(b_w_span, r_w_span) >= 0.44 * float(w_s)
            and not (b_h_span > 0.68 * float(w_s) and r_h_span > 0.68 * float(w_s)) and not (h_s > 72 and hw_ratio > 1.24)
            and not (dx_br > 0.42 * float(w_s) and dy_br < 0.16 * float(h_s))
        )
        # Orientasi B: Tidur 90 derajat kiri-kanan (tetap 1 kubus utuh 0.74 <= h/w <= 1.32,
        # berbeda dari 2 kotak besar berjejer kiri-kanan yang h/w ~ 0.45..0.58)
        is_horiz_sky = (
            (0.74 <= hw_ratio <= 1.32)
            and min(b_h_span, r_h_span) >= 0.56 * float(h_s)
            and b_w_span <= 0.74 * float(h_s)
            and r_w_span <= 0.74 * float(h_s)
        )
        if not (is_vert_diag_sky or is_horiz_sky):
            continue

        is_sq, shape_score, approx_small, rot_box_small = evaluate_square_shape(cnt, min_sky_area_s)
        if not is_sq or approx_small is None or rot_box_small is None:
            continue

        hull_s = cv2.convexHull(cnt)
        sub_cnt_mask = np.zeros((h_s, w_s), dtype=np.uint8)
        cv2.drawContours(sub_cnt_mask, [hull_s - [x_s, y_s]], -1, 255, -1)
        cnt_px = max(cv2.countNonZero(sub_cnt_mask), 1)
        sub_comb = combined_rb[y_s:y_s + h_s, x_s:x_s + w_s]
        match_px = cv2.countNonZero(cv2.bitwise_and(sub_comb, sub_cnt_mask))
        color_purity = min(float(match_px) / float(cnt_px), 1.0)

        approx_full = np.round(approx_small * inv_scale).astype(np.int32)
        rot_box_full = np.round(rot_box_small * inv_scale).astype(np.int32)
        x, y, w, h = cv2.boundingRect(approx_full)
        if min(w, h) < 34:
            continue

        skyblocks.append((shape_score, approx_full, rot_box_full, color_purity, (x, y, w, h)))
        # Hapus piksel Skyblock dari mask Biru & Merah agar tidak terbaca ganda
        cv2.rectangle(mb_out, (max(0, x_s - 6), max(0, y_s - 6)), (min(mb_out.shape[1] - 1, x_s + w_s + 6), min(mb_out.shape[0] - 1, y_s + h_s + 6)), 0, -1)
        cv2.rectangle(mr_out, (max(0, x_s - 6), max(0, y_s - 6)), (min(mr_out.shape[1] - 1, x_s + w_s + 6), min(mr_out.shape[0] - 1, y_s + h_s + 6)), 0, -1)

    return skyblocks, mb_out, mr_out

def detect_objects_on_yellow_field(
    frame_bgr: np.ndarray,
    cfg: YellowFieldConfigManager,
    use_temporal_stabilizer: bool = False,
    camera_mode: str = "noir",
    require_yellow_field: bool = True
) -> Tuple[List[DetectedObject], np.ndarray, DetectionStats]:
    h_full, w_full = frame_bgr.shape[:2]
    if PROC_SCALE != 1.0:
        small_w = int(w_full * PROC_SCALE)
        small_h = int(h_full * PROC_SCALE)
        frame_small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    else:
        frame_small = frame_bgr

    inv_scale = 1.0 / PROC_SCALE
    min_area_scaled = float(BASE_MIN_CONTOUR_AREA * (PROC_SCALE ** 2))
    params = cfg.params

    mask_kuning_small, mask_biru_small, mask_merah_small, has_pure_yellow_carpet = (
        segment_field_and_boxes_noir(frame_small, cfg, min_area_scaled=min_area_scaled, camera_mode=camera_mode)
    )
    skyblock_candidates, mask_biru_small, mask_merah_small = _extract_skyblock_candidates(
        mask_biru_small, mask_merah_small, min_area_scaled=min_area_scaled, inv_scale=inv_scale
    )
    mask_kuning_full = cv2.resize(
        mask_kuning_small, (w_full, h_full), interpolation=cv2.INTER_NEAREST
    )

    stats = DetectionStats()
    stats.kuning_frame_pct = round(
        float(np.count_nonzero(mask_kuning_small)) / float(mask_kuning_small.size) * 100.0, 1
    )

    detected_list: List[DetectedObject] = []
    obj_counter = 1
    lap_min_pct = min(float(params["lap_min_pct"]), 75.0)
    pita_lantai_pct = int(params["pita_lantai_pct"])

    # Pra-pemindaian semua kontur valid (SKYBLOCK, BIRU, MERAH) untuk mengetahui kotak dasar di bawah tumpukan
    raw_candidates: List[Tuple[str, np.ndarray, float, np.ndarray, np.ndarray, float, Tuple[int, int, int, int]]] = []
    combined_rb_ref = cv2.bitwise_or(mask_biru_small, mask_merah_small)
    for sb_shape, sb_approx, sb_rot, sb_purity, sb_bbox in skyblock_candidates:
        raw_candidates.append(("SKYBLOCK", combined_rb_ref, sb_shape, sb_approx, sb_rot, sb_purity, sb_bbox))
    for color_name, color_mask in [("BIRU", mask_biru_small), ("MERAH", mask_merah_small)]:
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area_s = cv2.contourArea(cnt)
            if area_s < min_area_scaled:
                continue
            is_sq, shape_score, approx_small, rot_box_small = evaluate_square_shape(cnt, min_area_scaled, strict_rigid_box=(camera_mode == 'webcam'))
            if not is_sq or approx_small is None or rot_box_small is None:
                continue

            hull_s = cv2.convexHull(cnt)
            x_s, y_s, w_s, h_s = cv2.boundingRect(hull_s)
            sub_color = color_mask[y_s:y_s + h_s, x_s:x_s + w_s]
            sub_cnt_mask = np.zeros((h_s, w_s), dtype=np.uint8)
            cv2.drawContours(sub_cnt_mask, [hull_s - [x_s, y_s]], -1, 255, -1)
            cnt_px = max(cv2.countNonZero(sub_cnt_mask), 1)
            match_px = cv2.countNonZero(cv2.bitwise_and(sub_color, sub_cnt_mask))
            color_purity = min(float(match_px) / float(cnt_px), 1.0)

            approx_full = np.round(approx_small * inv_scale).astype(np.int32)
            rot_box_full = np.round(rot_box_small * inv_scale).astype(np.int32)
            x, y, w, h = cv2.boundingRect(approx_full)

            if (y + h) < 110 or min(w, h) < 36 or (w > int(2.15 * h)):
                continue
            # Di mode kamera laptop (webcam), saring logo/badge baju (<82px / berlubang / berteks) & kain hoodie berlipat
            if camera_mode == "webcam":
                if min(w, h) < 82 or color_purity < 0.84:
                    continue
                # Cek kepolosan permukaan interior (kotak kardus rata punya tepi internal rendah; logo berteks/hoodie berlipat tinggi)
                pad_x = max(4, int(w * 0.16))
                pad_y = max(4, int(h * 0.16))
                ix1, iy1 = max(0, x + pad_x), max(0, y + pad_y)
                ix2, iy2 = min(w_full, x + w - pad_x), min(h_full, y + h - pad_y)
                if ix2 > ix1 + 12 and iy2 > iy1 + 12:
                    roi_gray = cv2.cvtColor(frame_bgr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2GRAY)
                    edges_in = cv2.Canny(roi_gray, 55, 130)
                    edge_density = float(np.count_nonzero(edges_in)) / float(max(edges_in.size, 1))
                    if edge_density > 0.065:
                        continue
            raw_candidates.append((color_name, color_mask, shape_score, approx_full, rot_box_full, color_purity, (x, y, w, h)))

    for idx_cand, (color_name, color_mask, shape_score, approx_full, rot_box_full, color_purity, (x, y, w, h)) in enumerate(raw_candidates):
        # Cek apakah kontur ini memiliki kotak lain tepat di bawahnya (untuk mengizinkan kotak atas tumpukan)
        has_supporting_box_below = False
        for idx_other, (_, _, _, _, _, _, (ox, oy, ow, oh)) in enumerate(raw_candidates):
            if idx_other == idx_cand:
                continue
            inter_x = max(0, min(x + w, ox + ow) - max(x, ox))
            if inter_x >= 0.50 * min(w, ow) and -28 <= (oy - (y + h)) <= max(44, int(0.46 * oh)):
                has_supporting_box_below = True
                break

        # Tolak ghost object datar di lantai kayu bagian bawah layar (kotak berdiri asli tidak pernah punya sisi atas y >= 325)
        if not has_pure_yellow_carpet and y >= 325:
            continue
        if color_name != 'SKYBLOCK' and not has_pure_yellow_carpet and (y + h) <= 290 and min(w, h) < 64 and not has_supporting_box_below:
            continue

        # Deteksi apakah kontur merupakan 2 kotak sewarna yang bertumpuk vertikal (`BIRU+BIRU` atau `MERAH+MERAH`)
        is_valid_same_color_stack = False
        if color_name != 'SKYBLOCK' and h >= int(1.52 * w) and w >= 54 and h >= 116:
            ys1 = max(0, int(y * PROC_SCALE))
            ys_mid = int((y + h // 2) * PROC_SCALE)
            ys2 = min(color_mask.shape[0], int((y + h) * PROC_SCALE))
            xs1 = max(0, int(x * PROC_SCALE))
            xs2 = min(color_mask.shape[1], int((x + w) * PROC_SCALE))
            if ys_mid > ys1 + 4 and ys2 > ys_mid + 4 and xs2 > xs1 + 6:
                top_half_w = float(np.median(np.count_nonzero(color_mask[ys1:ys_mid, xs1:xs2], axis=1)))
                bot_half_w = float(np.median(np.count_nonzero(color_mask[ys_mid:ys2, xs1:xs2], axis=1)))
                if bot_half_w > 0 and (0.68 <= (top_half_w / bot_half_w) <= 1.32):
                    is_valid_same_color_stack = True

        # Gunakan kotak bagian bawah (yang menapak lantai) untuk menguji kontak lapangan kuning
        mid_y = y + h // 2
        base_eval_bbox = (x, mid_y, w, y + h - mid_y) if is_valid_same_color_stack else (x, y, w, h)
        if require_yellow_field:
            base_contact_pct = compute_yellow_floor_contact_pct(
                mask_kuning_full, base_eval_bbox, pita_lantai_pct, has_pure_yellow_carpet, field_polygon=cfg.field_polygon
            )
            base_is_inside = base_contact_pct >= lap_min_pct
        else:
            base_contact_pct = 100.0
            base_is_inside = True
        base_bot_y = y + h

        if is_valid_same_color_stack:
            boxes_to_add = [
                # (bx, by, bw, bh, is_split_upper, is_inside, contact_pct, stack_role)
                (x, mid_y, w, y + h - mid_y, False, base_is_inside, base_contact_pct, "BAWAH TUMPUKAN"),
                (x, y, w, mid_y - y, True, base_is_inside, base_contact_pct if base_is_inside else 0.0, "ATAS TUMPUKAN"),
            ]
            num_color_boxes = 2
        elif h > int(1.65 * w):
            continue
        else:
            boxes_to_add = [(x, y, w, h, False, base_is_inside, base_contact_pct, "BARIS TUNGGAL")]
            num_color_boxes = 1

        if color_name == "MERAH":
            stats.merah_warna += num_color_boxes
        elif color_name == "SKYBLOCK":
            stats.skyblock_warna += num_color_boxes
        else:
            stats.biru_warna += num_color_boxes

        for bx, by, bw, bh, is_split_upper, is_inside, contact_pct, s_role in boxes_to_add:
            if color_name == "MERAH":
                stats.merah_bentuk += 1
            elif color_name == "SKYBLOCK":
                stats.skyblock_bentuk += 1
            else:
                stats.biru_bentuk += 1

            cx = bx + bw // 2
            cy = by + bh // 2
            ground_y = int(by + bh - 2)

            if is_inside:
                label_status = "TARGET"
                if color_name == "MERAH":
                    stats.merah_target += 1
                elif color_name == "SKYBLOCK":
                    stats.skyblock_target += 1
                else:
                    stats.biru_target += 1
            else:
                label_status = "NON TARGET"
                if color_name == "MERAH":
                    stats.merah_luar += 1
                elif color_name == "SKYBLOCK":
                    stats.skyblock_luar += 1
                else:
                    stats.biru_luar += 1

            shape_pct = round(float(np.clip(shape_score * 100.0, 72.0, 100.0)), 1)
            color_pct = round(float(np.clip(color_purity * 100.0, 75.0, 100.0)), 1)
            if is_inside:
                field_factor = min(100.0, max(78.0, contact_pct))
                conf_val = 0.40 * shape_pct + 0.35 * color_pct + 0.25 * field_factor
                conf_pct = round(float(np.clip(conf_val, 80.0, 99.6)), 1)
                conf_desc = f"Yakin Target: {conf_pct:.1f}%{' (Tumpuk)' if is_split_upper else ''}"
            else:
                outside_certainty = max(75.0, 100.0 - contact_pct)
                conf_val = 0.40 * shape_pct + 0.35 * color_pct + 0.25 * outside_certainty
                conf_pct = round(float(np.clip(conf_val, 78.0, 99.5)), 1)
                conf_desc = f"Yakin Non Target: {conf_pct:.1f}%{' (Tumpuk)' if is_split_upper else ''}"

            sub_poly = np.array([
                [bx, by],
                [bx + bw, by],
                [bx + bw, by + bh],
                [bx, by + bh],
            ], dtype=np.int32)

            detected_list.append(
                DetectedObject(
                    obj_id=obj_counter,
                    color_name=color_name,
                    is_inside_field=is_inside,
                    is_stacked=is_split_upper,
                    label_status=label_status,
                    field_contact_pct=round(contact_pct, 1),
                    confidence_pct=conf_pct,
                    confidence_desc=conf_desc,
                    shape_score_pct=shape_pct,
                    color_score_pct=color_pct,
                    bbox=(bx, by, bw, bh),
                    rot_box_pts=sub_poly if is_valid_same_color_stack else rot_box_full,
                    center_px=(cx, cy),
                    ground_px=(cx, ground_y),
                    approx_pts=sub_poly if is_valid_same_color_stack else approx_full,
                    stack_role=s_role,
                    base_ground_y=base_bot_y,
                )
            )
            obj_counter += 1

    # Evaluasi pasangan tumpukan 2 kotak (baik beda warna maupun sewarna yang terpisah konturnya)
    detected_list = _resolve_stacked_targets_yellow_field(detected_list, stats)

    # Terapkan kriteria ukuran fisik (BOX 35x35 cm vs SKYBLOCK 20x20 cm) di dalam lapangan kuning
    apply_size_criteria_for_skyblock(
        detected_list, stats, require_yellow_field=require_yellow_field, camera_mode=camera_mode
    )

    # Stabilisasi antar-frame & pemberian Tracking ID persisten (TRK-01, TRK-02, ...)
    if use_temporal_stabilizer:
        detected_list = _GLOBAL_STACK_STABILIZER.stabilize(detected_list)
        stats.merah_target = sum(1 for o in detected_list if o.color_name == "MERAH" and o.is_inside_field)
        stats.merah_luar = sum(1 for o in detected_list if o.color_name == "MERAH" and not o.is_inside_field)
        stats.biru_target = sum(1 for o in detected_list if o.color_name == "BIRU" and o.is_inside_field)
        stats.biru_luar = sum(1 for o in detected_list if o.color_name == "BIRU" and not o.is_inside_field)
        stats.skyblock_target = sum(1 for o in detected_list if o.color_name == "SKYBLOCK" and o.is_inside_field)
        stats.skyblock_luar = sum(1 for o in detected_list if o.color_name == "SKYBLOCK" and not o.is_inside_field)
    else:
        for o in detected_list:
            if o.track_id <= 0:
                o.track_id = o.obj_id

    # Hapus duplikat kotak BIRU/MERAH yang tumpang-tindih di tepi SKYBLOCK
    sky_boxes = [o for o in detected_list if o.color_name == "SKYBLOCK"]
    if sky_boxes:
        cleaned_list: List[DetectedObject] = []
        for o in detected_list:
            if o.color_name != "SKYBLOCK":
                ox, oy, ow, oh = o.bbox
                o_area = max(ow * oh, 1)
                dup_of_sky = False
                for sb in sky_boxes:
                    sx, sy, sw, sh = sb.bbox
                    ix1, iy1 = max(ox, sx - 6), max(oy, sy - 6)
                    ix2, iy2 = min(ox + ow, sx + sw + 6), min(oy + oh, sy + sh + 6)
                    if ix2 > ix1 and iy2 > iy1:
                        inter_a = (ix2 - ix1) * (iy2 - iy1)
                        if float(inter_a) / float(min(o_area, max(sw * sh, 1))) >= 0.22:
                            dup_of_sky = True
                            break
                if dup_of_sky:
                    continue
            cleaned_list.append(o)
        detected_list = cleaned_list
        stats.merah_target = sum(1 for o in detected_list if o.color_name == "MERAH" and o.is_inside_field)
        stats.merah_luar = sum(1 for o in detected_list if o.color_name == "MERAH" and not o.is_inside_field)
        stats.biru_target = sum(1 for o in detected_list if o.color_name == "BIRU" and o.is_inside_field)
        stats.biru_luar = sum(1 for o in detected_list if o.color_name == "BIRU" and not o.is_inside_field)
        stats.skyblock_target = sum(1 for o in detected_list if o.color_name == "SKYBLOCK" and o.is_inside_field)
        stats.skyblock_luar = sum(1 for o in detected_list if o.color_name == "SKYBLOCK" and not o.is_inside_field)

    # Hitung urutan prioritas pengambilan objek TARGET (Atas tumpukan diambil dulu; Baris terdekat diambil dulu)
    assign_pickup_priority_order(detected_list)

    # Masking putih = lantai lapangan kuning + kotak TARGET (termasuk tumpukan di dalam lapangan);
    # kotak NON TARGET (termasuk tumpukan di luar lapangan) = hitam (0)
    combined_mask_full = mask_kuning_full.copy() if require_yellow_field else np.zeros_like(mask_kuning_full)
    for o in detected_list:
        if not o.is_inside_field:
            ox, oy, ow, oh = o.bbox
            cv2.rectangle(
                combined_mask_full,
                (max(0, ox - 2), max(0, oy - 2)),
                (min(w_full - 1, ox + ow + 2), min(h_full - 1, oy + oh + 2)),
                0,
                -1,
            )
    for o in detected_list:
        if o.is_inside_field:
            ox, oy, ow, oh = o.bbox
            cv2.rectangle(
                combined_mask_full,
                (max(0, ox), max(0, oy)),
                (min(w_full - 1, ox + ow), min(h_full - 1, oy + oh)),
                255,
                -1,
            )
            cv2.drawContours(combined_mask_full, [o.approx_pts], -1, 255, -1)

    # Urutkan daftar hasil deteksi: TARGET berdasarkan urutan ambil (#1, #2, #3...), lalu NON TARGET
    detected_list.sort(
        key=lambda o: (
            not o.is_inside_field,
            o.pickup_order if o.is_inside_field else 999,
            -o.confidence_pct,
        )
    )
    return detected_list, combined_mask_full, stats

