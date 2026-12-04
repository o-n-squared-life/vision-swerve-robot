"""Penggambaran HUD, tampilan masker kalibrasi, dan laporan konsol."""

from __future__ import annotations

from typing import List
import cv2
import numpy as np
from .models import DetectedObject, DetectionStats


def build_pengaturan_lapangan_mask_view(combined_mask: np.ndarray) -> np.ndarray:
    mask_bgr = cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(mask_bgr, (0, 0), (mask_bgr.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(
        mask_bgr,
        "putih = lantai lapangan + kotak yang ada di dalamnya",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    return mask_bgr

def draw_main_camera_hud(
    frame_bgr: np.ndarray,
    objects: List[DetectedObject],
    stats: DetectionStats,
    fps: float,
    clean_top_left_overlay: bool = False,
    show_hud: bool = False
) -> np.ndarray:
    canvas = frame_bgr.copy()
    h_img, w_img = canvas.shape[:2]

    hud_top_floor = 138 if show_hud else 34
    if clean_top_left_overlay:
        if show_hud:
            canvas[0:138, 0:472] = (20, 20, 20)
        else:
            canvas[0:30, 0:w_img] = (20, 20, 20)

    targets: List[DetectedObject] = []
    non_targets: List[DetectedObject] = []

    for obj in objects:
        x, y, w, h = obj.bbox
        cx, cy = obj.center_px
        stack_tag = " [TUMPUK]" if obj.is_stacked else ""

        if obj.is_inside_field:
            targets.append(obj)
            if obj.is_tower:
                box_color = (0, 255, 255)
                border_col = (0, 255, 255)
                thickness = 3
                cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, thickness)
                badge_txt = f"TOWER | ID:{obj.track_id:02d}"
                cv2.rectangle(canvas, (x, max(0, y - 20)), (min(w_img - 1, x + 148), y), (0, 230, 255), -1)
                cv2.putText(
                    canvas,
                    badge_txt,
                    (x + 4, max(14, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (10, 10, 10),
                    2,
                    cv2.LINE_AA,
                )
                line1 = f"TARGET [ID:{obj.track_id:02d}]: TOWER ({obj.tower_desc})"
            else:
                box_color = (255, 0, 255) if obj.color_name == "SKYBLOCK" else ((255, 140, 0) if obj.color_name == "BIRU" else (0, 0, 255))
                border_col = (0, 255, 255) if obj.pickup_order == 1 else (0, 255, 0)
                thickness = 3 if obj.pickup_order == 1 else 2
                cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, thickness)

                badge_bg = (0, 215, 255) if obj.pickup_order == 1 else (0, 200, 0)
                badge_fg = (10, 10, 10)
                cv2.rectangle(canvas, (x, max(0, y - 20)), (min(w_img - 1, x + 150), y), badge_bg, -1)
                cv2.putText(
                    canvas,
                    f"PRIO #{obj.priority_id} | ID:{obj.track_id:02d}",
                    (x + 4, max(14, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    badge_fg,
                    2,
                    cv2.LINE_AA,
                )

                if obj.priority_id == 1:
                    cv2.circle(canvas, (cx, cy), 6, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(canvas, (cx - 12, cy), (cx + 12, cy), (0, 255, 255), 1, cv2.LINE_AA)
                    cv2.line(canvas, (cx, cy - 12), (cx, cy + 12), (0, 255, 255), 1, cv2.LINE_AA)

                obj_disp = "SKYBLOCK" if obj.color_name == "SKYBLOCK" else f"BOX {obj.color_name}"
                line1 = f"PRIO #{obj.priority_id} [ID:{obj.track_id:02d}]: {obj_disp}{stack_tag} | {obj.pickup_priority_label}"
            line2 = f"Keyakinan: {obj.confidence_pct:.1f}% ({obj.confidence_desc})"
            line3 = (
                f"Di Dalam Lapangan ({obj.field_contact_pct:.0f}%) | "
                f"Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"
            )
        else:
            non_targets.append(obj)
            cname_low = obj.color_name.lower()
            box_color = (0, 165, 255)
            border_col = (0, 165, 255)
            line1 = f"NON TARGET [ID:{obj.track_id:02d}] - {cname_low}{stack_tag}: luar lapangan ({obj.field_contact_pct:.0f}%)"
            line2 = (
                f"Keyakinan: {obj.confidence_pct:.1f}% ({obj.confidence_desc}) | "
                f"Bentuk:{obj.shape_score_pct:.0f}% Warna:{obj.color_score_pct:.0f}%"
            )
            line3 = ""
            cv2.rectangle(canvas, (x, y), (x + w, y + h), box_color, 2)

        box_h = 46 if line3 else 34
        box_w = min(w_img - 12, max(325, int(len(line1) * 6.4) + 12))
        lx = int(np.clip(x, 6, max(6, w_img - box_w - 6)))

        # Atur posisi label agar tidak menutupi bar shortcut atas maupun kotak bawah
        if obj.is_stacked:
            if y - box_h - 24 >= hud_top_floor:
                ly = y - box_h - 24
            else:
                ly = max(hud_top_floor, (y + h) - box_h - 2)
        elif obj.is_inside_field and (y + h + box_h + 6 < h_img):
            ly = y + h + 4
        elif y - box_h - 6 >= hud_top_floor:
            ly = y - box_h - 4
        else:
            ly = int(np.clip(y + h + 4, hud_top_floor, h_img - box_h - 4))

        cv2.rectangle(canvas, (lx, ly), (lx + box_w, ly + box_h), (15, 15, 15), -1)
        cv2.rectangle(canvas, (lx, ly), (lx + box_w, ly + box_h), border_col, 1)
        cv2.putText(canvas, line1, (lx + 5, ly + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, border_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (lx + 5, ly + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (240, 240, 240), 1, cv2.LINE_AA)
        if line3:
            cv2.putText(canvas, line3, (lx + 5, ly + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 230, 200), 1, cv2.LINE_AA)

    jml_target = len(targets)
    jml_luar = len(non_targets)

    found_types = []
    if any(t.color_name == "MERAH" for t in targets):
        found_types.append("BOX MERAH")
    if any(t.color_name == "BIRU" for t in targets):
        found_types.append("BOX BIRU")
    if any(t.color_name == "SKYBLOCK" for t in targets):
        found_types.append("SKYBLOCK")
    if any(t.is_tower for t in targets):
        found_types.append("TOWER")
    if found_types:
        pos_str = "POSITIF: " + " + ".join(found_types)
        pos_col = (0, 255, 120) if len(found_types) >= 2 else (0, 255, 0)
    else:
        pos_str = "NON TARGET (DI LUAR LAPANGAN)"
        pos_col = (0, 180, 255)

    # Ringkasan urutan pengambilan pada HUD kiri atas
    sorted_targets = sorted(targets, key=lambda t: t.pickup_order)
    if sorted_targets:
        seq_parts = []
        for t in sorted_targets[:4]:
            role_short = "Atas" if t.is_stacked else (
                "Bawah" if t.stack_role == "BAWAH TUMPUKAN" else f"Baris-{t.row_distance_rank}"
            )
            seq_parts.append(f"#{t.priority_id}[ID:{t.track_id:02d}] {t.color_name}({role_short})")
        urutan_str = "URUTAN AMBIL: " + " -> ".join(seq_parts)
    else:
        urutan_str = "URUTAN AMBIL: - (Tidak Ada Target Di Dalam Lapangan)"

    if not show_hud:
        # Mode layar lega (Default): ganti seluruh panel HUD kiri atas dengan 1 baris ringkas shortcut
        overlay = canvas.copy()
        cv2.rectangle(overlay, (4, 4), (w_img - 4, 28), (18, 18, 18), -1)
        alpha = 0.80 if clean_top_left_overlay else 0.62
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
        cv2.putText(
            canvas,
            "SHORTCUT: [k] Kalibrasi Lap | [s] Simpan | [r] Reset | [h] HUD | [q] Keluar",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 255, 220),
            1,
            cv2.LINE_AA,
        )
    else:
        overlay = canvas.copy()
        cv2.rectangle(overlay, (4, 4), (485, 154), (18, 18, 18), -1)
        alpha = 0.82 if clean_top_left_overlay else 0.58
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)

        cv2.putText(canvas, pos_str, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.64, pos_col, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"FPS {fps:.1f} | anti-lag on | lapangan on | TARGET:{jml_target} LUAR:{jml_luar}",
            (10, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (230, 215, 60),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"merah: warna {stats.merah_warna} | bentuk {stats.merah_bentuk} | target {stats.merah_target} | luar {stats.merah_luar}",
            (10, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (30, 40, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"biru: warna {stats.biru_warna} | bentuk {stats.biru_bentuk} | target {stats.biru_target} | luar {stats.biru_luar}",
            (10, 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 120, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"skyblock: warna {stats.skyblock_warna} | bentuk {stats.skyblock_bentuk} | target {stats.skyblock_target} | luar {stats.skyblock_luar}",
            (10, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 80, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"lapangan: kuning {stats.kuning_frame_pct:.0f}% frame  |  [h] Sembunyikan HUD",
            (10, 122),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            urutan_str,
            (10, 144),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (0, 255, 180),
            1,
            cv2.LINE_AA,
        )

    return canvas

def print_console_report(objects: List[DetectedObject], fps: float) -> None:
    targets = [
        (
            f"[ID:{o.track_id:02d}] TOWER ({o.tower_desc}) ({o.confidence_desc})"
            if o.is_tower
            else f"PRIO #{o.priority_id} [ID:{o.track_id:02d}] {o.color_name} [{o.stack_role}] ({o.confidence_desc})"
        )
        for o in objects if o.is_inside_field
    ]
    non_targets = [
        f"[ID:{o.track_id:02d}] BOX {o.color_name} Luar{' (Tumpuk)' if o.is_stacked else ''} ({o.confidence_desc})"
        for o in objects if not o.is_inside_field
    ]
    pos_txt = " + ".join([f"BOX {o.color_name}" for o in objects if o.is_inside_field]) or "TIDAK ADA TARGET"
    extra_luar = f" | NON TARGET: {', '.join(non_targets)}" if non_targets else ""
    det_conf = " -> ".join(targets) if targets else "-"
    print(f"POSITIF: {pos_txt:<22} | FPS {fps:4.1f} | URUTAN AMBIL: {det_conf}{extra_luar}")

