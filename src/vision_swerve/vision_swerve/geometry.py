"""Geometri bidang lantai: kontak lapangan, kurva ukuran tampak, dan resolusi tumpukan."""

from __future__ import annotations

from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
import cv2
import numpy as np
from .constants import DEFAULT_FIELD_POLYGON_POINTS, SKYBLOCK_SIZE_RATIO_THRESH
from .models import DetectedObject, DetectionStats


def compute_yellow_floor_contact_pct(
    mask_kuning_full: np.ndarray,
    bbox: Tuple[int, int, int, int],
    pita_lantai_pct: int,
    has_pure_yellow_carpet: bool = False,
    field_polygon: Optional[np.ndarray] = None
) -> float:
    """
    Menghitung persentase kontak objek dengan area masking lapangan kuning
    secara dinamis mengikuti `field_polygon` aktif (termasuk hasil kalibrasi [k]):
    - Kotak yang menapak di dalam poligon lapangan -> TARGET (>= lap_min_pct).
    - Kotak yang dimajukan ke luar batas depan lapangan (dekat kamera), atau di
      luar batas samping/belakang poligon -> NON TARGET (0%).
    """
    h_img, w_img = mask_kuning_full.shape[:2]
    x, y, w, h = bbox
    cx = x + w // 2
    y_bot = y + h

    foot_poly_pct = 0.0
    if not has_pure_yellow_carpet:
        poly = field_polygon if field_polygon is not None else np.array(DEFAULT_FIELD_POLYGON_POINTS, dtype=np.int32)
        poly_y_min = int(np.min(poly[:, 1]))
        poly_y_max = int(np.max(poly[:, 1]))
        poly_x_min = int(np.min(poly[:, 0]))
        poly_x_max = int(np.max(poly[:, 0]))

        # 1. Kotak dimajukan ke luar batas depan lapangan kuning (di depan kamera -> NON TARGET)
        if y_bot > poly_y_max + 12:
            return 0.0
        if y_bot >= poly_y_max - 8 and (w >= 195 or h >= 185):
            return 0.0
        # 2. Kotak berada jauh di belakang batas belakang lapangan kuning (-> NON TARGET)
        if y_bot < poly_y_min - 8:
            return 0.0
        # 3. Kotak berada di luar batas samping kiri atau kanan poligon lapangan (-> NON TARGET)
        #    Izinkan kotak yang menapak tepat di tepi kanan/kiri dalam lapangan selama pusatnya (cx) masih di dalam poligon.
        if (cx >= poly_x_max + 4) or (cx <= poly_x_min - 4) or (x + w >= poly_x_max + 48) or (x <= poly_x_min - 48):
            return 0.0
        # 4. Uji titik tumpu dasar kotak (cx, y_bot) langsung terhadap poligon lapangan kuning
        dist_poly = cv2.pointPolygonTest(poly.astype(np.float32), (float(cx), float(min(y_bot, poly_y_max))), True)
        if dist_poly < -10.0:
            return 0.0
        # 5. Hitung porsi alas kotak yang menapak pada poligon lapangan (agar kotak yang berdiri tepat
        #    di garis tepi depan/kanan dalam lapangan tetap terbaca TARGET, bukan turun ke 0%)
        poly_mask_eval = np.zeros((h_img, w_img), dtype=np.uint8)
        cv2.fillPoly(poly_mask_eval, [poly], 255)
        foot_y1 = max(0, min(y_bot - 14, poly_y_max - 8))
        foot_y2 = min(h_img, max(foot_y1 + 6, min(y_bot + 2, poly_y_max + 2)))
        foot_x1 = max(0, x + int(0.10 * w))
        foot_x2 = min(w_img, x + w - int(0.10 * w))
        if foot_y2 > foot_y1 and foot_x2 > foot_x1:
            foot_patch = poly_mask_eval[foot_y1:foot_y2, foot_x1:foot_x2]
            foot_poly_pct = float(np.count_nonzero(foot_patch)) / float(max(foot_patch.size, 1)) * 100.0

    ratio = max(0.10, float(pita_lantai_pct) / 100.0)
    band_h = max(18, int(round(h * ratio)))

    by1 = min(h_img - 4, max(0, y_bot - 4))
    by2 = min(h_img, y_bot + band_h)
    bx1 = max(0, x)
    bx2 = min(w_img, x + w)

    bottom_strip = mask_kuning_full[by1:by2, bx1:bx2]
    bottom_pct = (
        float(np.count_nonzero(bottom_strip)) / float(max(bottom_strip.size, 1)) * 100.0
        if bottom_strip.size > 0 else 0.0
    )

    pad_x = max(14, int(round(w * 0.22)))
    sy1 = max(0, y + int(h * 0.55))
    sy2 = min(h_img, y_bot + band_h // 2)

    lx1 = max(0, x - pad_x)
    lx2 = max(0, x)
    rx1 = min(w_img, x + w)
    rx2 = min(w_img, x + w + pad_x)

    side_pixels = 0
    side_total = 0
    if lx2 > lx1 and sy2 > sy1:
        l_patch = mask_kuning_full[sy1:sy2, lx1:lx2]
        side_pixels += int(np.count_nonzero(l_patch))
        side_total += int(l_patch.size)
    if rx2 > rx1 and sy2 > sy1:
        r_patch = mask_kuning_full[sy1:sy2, rx1:rx2]
        side_pixels += int(np.count_nonzero(r_patch))
        side_total += int(r_patch.size)

    side_pct = (float(side_pixels) / float(side_total) * 100.0) if side_total > 0 else 0.0

    if not has_pure_yellow_carpet:
        return float(np.clip(max(bottom_pct, side_pct, foot_poly_pct), 0.0, 100.0))
    if y_bot >= (h_img - 12):
        return float(np.clip(max(bottom_pct, side_pct), 0.0, 100.0))
    return float(np.clip(bottom_pct, 0.0, 100.0))

def _is_vertically_stacked_on(upper: DetectedObject, lower: DetectedObject) -> bool:
    """Memeriksa apakah `upper` bertumpuk secara vertikal tepat di atas `lower`."""
    lx, ly, lw, lh = lower.bbox
    lcx, lcy = lower.center_px
    l_bot = ly + lh

    ux, uy, uw, uh = upper.bbox
    ucx, ucy = upper.center_px
    u_bot = uy + uh

    if ucy >= lcy - int(0.32 * lh) or u_bot >= l_bot - int(0.28 * lh):
        return False

    inter_x1 = max(ux, lx)
    inter_x2 = min(ux + uw, lx + lw)
    horiz_overlap = max(0, inter_x2 - inter_x1)
    overlap_ratio = float(horiz_overlap) / float(max(min(uw, lw), 1))
    center_offset = abs(ucx - lcx)

    if overlap_ratio < 0.48 or center_offset > 0.46 * float(max(uw, lw)):
        return False

    vert_gap = float(ly - u_bot)
    max_contact_gap = max(46.0, 0.50 * float(lh))
    if not (-32.0 <= vert_gap <= max_contact_gap):
        return False

    width_ratio = float(uw) / float(max(lw, 1))
    height_ratio = float(uh) / float(max(lh, 1))
    upper_aspect = float(uh) / float(max(uw, 1))
    if upper_aspect < 0.45:
        return False

    same_size_stack = (0.48 <= width_ratio <= 1.40) and (0.45 <= height_ratio <= 1.48)
    skyblock_on_large = (
        (0.28 <= width_ratio <= 0.85)
        and (0.30 <= height_ratio <= 1.05)
        and (-22.0 <= vert_gap <= 42.0)
        and (overlap_ratio >= 0.60)
    )
    return same_size_stack or skyblock_on_large

def _resolve_stacked_targets_yellow_field(
    objects: List[DetectedObject],
    stats: DetectionStats
) -> List[DetectedObject]:
    """
    Evaluasi Rantai Tumpukan Multi-Tingkat (2 Tingkat maupun 3 Tingkat TOWER):
    - Merambat secara berantai dari kotak dasar paling bawah ke tingkat di atasnya:
      * Jika 2 tingkat: tetap menjadi 2 objek (`ATAS TUMPUKAN` & `BAWAH TUMPUKAN`)
        yang mewarisi status `TARGET` / `NON TARGET` dari kotak bawah.
      * Jika 3 tingkat bertumpuk vertikal (misal: `BOX BIRU` paling bawah +
        `BOX MERAH` tengah + `SKYBLOCK` paling atas, atau sebaliknya):
        ketiganya otomatis digabung menjadi **1 objek tunggal `TOWER`** (tanpa
        Priority ID pengambilan per kotak) yang mewarisi status `TARGET` /
        `NON TARGET` dari kotak paling bawah.
    """
    if len(objects) < 2:
        return objects

    # Bangun rantai tumpukan dari bawah ke atas
    ordered = sorted(objects, key=lambda o: o.bbox[1] + o.bbox[3], reverse=True)
    parent_of: Dict[int, DetectedObject] = {}
    child_of: Dict[int, DetectedObject] = {}

    for lower in ordered:
        if id(lower) in child_of:
            continue
        best_upper: Optional[DetectedObject] = None
        best_gap = 1e9
        for upper in ordered:
            if upper is lower or id(upper) in parent_of:
                continue
            if _is_vertically_stacked_on(upper, lower):
                gap = abs(float(lower.bbox[1] - (upper.bbox[1] + upper.bbox[3])))
                if gap < best_gap:
                    best_gap = gap
                    best_upper = upper
        if best_upper is not None:
            parent_of[id(best_upper)] = lower
            child_of[id(lower)] = best_upper

    # Telusuri setiap rantai dari akar (kotak paling bawah yang tidak punya parent)
    consumed_ids = set()
    tower_objects: List[DetectedObject] = []

    for root in ordered:
        if id(root) in parent_of:
            continue
        chain: List[DetectedObject] = [root]
        curr = root
        while id(curr) in child_of:
            nxt = child_of[id(curr)]
            if nxt in chain:
                break
            chain.append(nxt)
            curr = nxt

        if len(chain) == 2:
            lower, upper = chain[0], chain[1]
            l_bot = lower.bbox[1] + lower.bbox[3]
            lower.base_ground_y = l_bot
            upper.base_ground_y = l_bot
            lower.stack_role = "BAWAH TUMPUKAN"
            upper.stack_role = "ATAS TUMPUKAN"
            upper.is_stacked = True
            if lower.is_inside_field:
                upper.is_inside_field = True
                upper.label_status = "TARGET"
                upper.field_contact_pct = lower.field_contact_pct
                upper.confidence_desc = f"Yakin Target: {upper.confidence_pct:.1f}% (Tumpuk)"
            else:
                upper.is_inside_field = False
                upper.label_status = "NON TARGET"
                upper.field_contact_pct = 0.0
                upper.confidence_desc = f"Yakin Non Target: {upper.confidence_pct:.1f}% (Tumpuk)"

        elif len(chain) >= 3:
            # Mode standar tanpa TOWER: semua tingkat di atas kotak dasar mewarisi status kotak dasar
            base_obj = chain[0]
            l_bot = base_obj.bbox[1] + base_obj.bbox[3]
            base_obj.base_ground_y = l_bot
            base_obj.stack_role = "BAWAH TUMPUKAN"
            for upper in chain[1:]:
                upper.base_ground_y = l_bot
                upper.stack_role = "ATAS TUMPUKAN"
                upper.is_stacked = True
                if base_obj.is_inside_field:
                    upper.is_inside_field = True
                    upper.label_status = "TARGET"
                    upper.field_contact_pct = base_obj.field_contact_pct
                    upper.confidence_desc = f"Yakin Target: {upper.confidence_pct:.1f}% (Tumpuk)"
                else:
                    upper.is_inside_field = False
                    upper.label_status = "NON TARGET"
                    upper.field_contact_pct = 0.0
                    upper.confidence_desc = f"Yakin Non Target: {upper.confidence_pct:.1f}% (Tumpuk)"

    result = [o for o in objects if id(o) not in consumed_ids] + tower_objects

    # Sinkronkan ulang statistik setelah evaluasi tumpukan & TOWER
    stats.merah_target = sum(1 for o in result if o.color_name == "MERAH" and o.is_inside_field)
    stats.merah_luar = sum(1 for o in result if o.color_name == "MERAH" and not o.is_inside_field)
    stats.biru_target = sum(1 for o in result if o.color_name == "BIRU" and o.is_inside_field)
    stats.biru_luar = sum(1 for o in result if o.color_name == "BIRU" and not o.is_inside_field)
    stats.skyblock_target = sum(1 for o in result if o.color_name == "SKYBLOCK" and o.is_inside_field)
    stats.skyblock_luar = sum(1 for o in result if o.color_name == "SKYBLOCK" and not o.is_inside_field)
    stats.tower_target = sum(1 for o in result if o.is_tower and o.is_inside_field)
    stats.tower_luar = sum(1 for o in result if o.is_tower and not o.is_inside_field)
    return result

def expected_std_box_px_at_y(base_ground_y: int) -> float:
    """
    Kurva patokan ukuran tampak (piksel) untuk BOX BIRU / BOX MERAH standar (35x35 cm)
    berdasarkan posisi titik tumpu lantai (`base_ground_y = y + h`) di dalam lapangan kuning.
    - Di baris belakang lapangan (y_bot=290): BOX 35x35 tampak ~105 px (SKYBLOCK 20x20 ~60 px)
    - Di baris depan lapangan (y_bot=355): BOX 35x35 tampak ~142 px (SKYBLOCK 20x20 ~81 px)
    """
    slope = (142.0 - 105.0) / (355.0 - 290.0)
    est = 105.0 + (float(base_ground_y) - 290.0) * slope
    return float(np.clip(est, 72.0, 220.0))

def apply_size_criteria_for_skyblock(
    objects: List[DetectedObject],
    stats: DetectionStats,
    require_yellow_field: bool = True,
    camera_mode: str = "noir"
) -> None:
    """
    Kriteria Ukuran Fisik (BOX BIRU/MERAH 35x35 cm vs SKYBLOCK 20x20 cm) di Dalam Lapangan Kuning:
    - Jika sebuah objek berada DI DALAM lapangan kuning (`is_inside_field == True`) dan hanya
      memperlihatkan 1 sisi warna (BIRU saja atau MERAH saja), sistem membandingkan ukurannya
      terhadap ukuran patokan kotak standar 35x35 cm pada posisi lantai (`base_ground_y`) yang sama.
    - Jika rasio ukurannya < `SKYBLOCK_SIZE_RATIO_THRESH` (0.72, sesuai rasio fisik 20/35 = 0.57),
      objek tetap diklasifikasikan sebagai `SKYBLOCK` meskipun hanya 1 warna yang terlihat!
    """
    if not require_yellow_field or not objects:
        return

    # Kumpulkan patokan ukuran dari kotak standar (35x35) yang terlihat pada frame ini (khususnya berguna di webcam)
    inside_objs = [o for o in objects if o.is_inside_field]
    if not inside_objs:
        return

    for o in objects:
        _, _, w, h = o.bbox
        size_px = 0.5 * float(w + h)
        base_y = o.base_ground_y if o.base_ground_y > 0 else (o.bbox[1] + o.bbox[3])
        exp_std_px = expected_std_box_px_at_y(base_y)
        o.size_ratio_to_std = round(size_px / max(exp_std_px, 1.0), 2)

        if not o.is_inside_field or o.color_name == "SKYBLOCK" or o.is_tower or o.is_stacked or o.stack_role != "BARIS TUNGGAL":
            continue

        is_small_skyblock_by_size = False
        if camera_mode == "noir":
            # Pada kamera robot terpasang tetap (NoIR V2): gunakan kurva perspektif lantai y_bot
            if o.size_ratio_to_std < SKYBLOCK_SIZE_RATIO_THRESH and min(w, h) >= 34:
                is_small_skyblock_by_size = True
        else:
            # Pada kamera laptop (webcam): bandingkan relatif dengan kotak 35x35 lain pada baris lantai berdekatan,
            # atau jika ukuran piksel jauh di bawah patokan kurva lantai (< 0.66)
            peer_stds = [
                0.5 * float(p.bbox[2] + p.bbox[3])
                for p in inside_objs
                if p is not o
                and p.color_name in ("BIRU", "MERAH")
                and abs((p.base_ground_y or (p.bbox[1] + p.bbox[3])) - base_y) <= 65
            ]
            if peer_stds:
                ref_std = max(peer_stds)
                rel_ratio = size_px / max(ref_std, 1.0)
                o.size_ratio_to_std = round(rel_ratio, 2)
                if rel_ratio < 0.72 and min(w, h) >= 34:
                    is_small_skyblock_by_size = True
            elif o.size_ratio_to_std < 0.66 and min(w, h) >= 34:
                is_small_skyblock_by_size = True

        if is_small_skyblock_by_size:
            old_col = o.color_name
            o.color_name = "SKYBLOCK"
            if old_col == "MERAH":
                stats.merah_target = max(0, stats.merah_target - 1)
            elif old_col == "BIRU":
                stats.biru_target = max(0, stats.biru_target - 1)
            stats.skyblock_target += 1

