"""Urutan prioritas pengambilan objek dan pemilihan target aktif #1."""

from __future__ import annotations

from typing import Dict
from typing import List
from typing import Optional
from .constants import FRAME_WIDTH
from .models import DetectedObject


def assign_pickup_priority_order(objects: List[DetectedObject]) -> None:
    """
    Menentukan urutan prioritas pengambilan objek (`pickup_order = 1, 2, 3, ...`)
    khusus untuk objek `TARGET` (di dalam lapangan kuning):
    1. Jika objek dalam posisi BERTUMPUK (`ATAS TUMPUKAN` di atas `BAWAH TUMPUKAN`):
       - Objek yang berada DI ATAS diambil terlebih dahulu (`Prioritas #k: AMBIL DULU - ATAS TUMPUKAN`),
       - Kemudian objek yang berada DI BAWAHNYA (`Prioritas #(k+1): AMBIL KEDUA - BAWAH TUMPUKAN`).
    2. Jika objek BERDERET 2 ATAU 3 BARIS:
       - Objek/tumpukan yang jaraknya PALING DEKAT DENGAN KAMERA (nilai `base_ground_y = y + h`
         pada lantai paling besar / paling bawah di layar) diambil terlebih dahulu (`Baris 1 Terdekat`),
       - Disusul baris ke-2 (`Baris 2`), kemudian baris ke-3 yang paling jauh (`Baris 3 Terjauh`).
    3. Objek `NON TARGET` (di luar lapangan) diberi `pickup_order = 0` (`TIDAK DIAMBIL`).
    """
    for o in objects:
        if o.base_ground_y <= 0:
            o.base_ground_y = o.bbox[1] + o.bbox[3]
        if o.is_tower:
            o.priority_id = 0
            o.pickup_order = 0
            o.row_distance_rank = 0
            o.pickup_priority_label = f"TOWER ({o.tower_desc})"
        elif not o.is_inside_field:
            o.priority_id = 0
            o.pickup_order = 0
            o.row_distance_rank = 0
            o.pickup_priority_label = "TIDAK DIAMBIL (NON TARGET)"

    targets = [o for o in objects if o.is_inside_field and not o.is_tower]
    if not targets:
        return

    # Kelompokkan objek TARGET menjadi kolom/unit vertikal:
    # Setiap unit berisi [upper, lower] jika bertumpuk, atau [single] jika tidak bertumpuk.
    uppers = [o for o in targets if o.is_stacked]
    lowers_or_singles = [o for o in targets if not o.is_stacked]

    paired_uppers = set()
    units: List[Dict[str, object]] = []

    for base_obj in lowers_or_singles:
        bx, by, bw, bh = base_obj.bbox
        bcx = base_obj.center_px[0]
        b_bot = by + bh

        matched_upper: Optional[DetectedObject] = None
        for up_obj in uppers:
            if id(up_obj) in paired_uppers:
                continue
            ux, uy, uw, uh = up_obj.bbox
            ucx = up_obj.center_px[0]
            if abs(ucx - bcx) <= 0.48 * float(max(bw, uw)) and (uy + uh) <= b_bot - int(0.25 * bh):
                matched_upper = up_obj
                paired_uppers.add(id(up_obj))
                break

        if matched_upper is not None:
            matched_upper.stack_role = "ATAS TUMPUKAN"
            base_obj.stack_role = "BAWAH TUMPUKAN"
            matched_upper.base_ground_y = b_bot
            base_obj.base_ground_y = b_bot
            units.append({
                "is_stack_unit": True,
                "items": [matched_upper, base_obj],  # ATAS diambil lebih dulu, baru BAWAH!
                "base_ground_y": b_bot,
                "center_x": bcx,
            })
        else:
            base_obj.stack_role = "BARIS TUNGGAL"
            base_obj.base_ground_y = b_bot
            units.append({
                "is_stack_unit": False,
                "items": [base_obj],
                "base_ground_y": b_bot,
                "center_x": bcx,
            })

    # Jika ada objek upper yang belum berpasangan, masukkan sebagai unit tersendiri
    for up_obj in uppers:
        if id(up_obj) not in paired_uppers:
            up_obj.stack_role = "ATAS TUMPUKAN"
            units.append({
                "is_stack_unit": True,
                "items": [up_obj],
                "base_ground_y": up_obj.base_ground_y,
                "center_x": up_obj.center_px[0],
            })

    # Urutkan unit berdasarkan jarak ke kamera:
    # 1. `base_ground_y` terbesar = paling dekat dengan kamera (baris terdepan).
    #    Jika selisih `base_ground_y` <= 12 piksel (berada pada baris yang sama),
    #    prioritaskan yang paling dekat dengan sumbu tengah kamera `abs(center_x - 320)`.
    units.sort(
        key=lambda u: (
            -(int(u["base_ground_y"]) // 12),
            -int(u["base_ground_y"]),
            abs(int(u["center_x"]) - (FRAME_WIDTH // 2)),
        )
    )

    total_units = len(units)
    current_order = 1
    for unit_idx, unit in enumerate(units):
        row_rank = unit_idx + 1
        items: List[DetectedObject] = unit["items"]  # type: ignore[assignment]
        is_stack_unit = bool(unit["is_stack_unit"])

        if total_units >= 3:
            if row_rank == 1:
                dist_tag = "BARIS 1 (TERDEKAT KAMERA)"
            elif row_rank == total_units:
                dist_tag = f"BARIS {row_rank} (TERJAUH)"
            else:
                dist_tag = f"BARIS {row_rank} (TENGAH)"
        elif total_units == 2:
            dist_tag = "BARIS 1 (TERDEKAT KAMERA)" if row_rank == 1 else "BARIS 2 (LEBIH JAUH)"
        else:
            dist_tag = "TERDEKAT KAMERA"

        for pos_in_unit, obj in enumerate(items):
            obj.priority_id = current_order
            obj.pickup_order = current_order
            obj.row_distance_rank = row_rank
            if is_stack_unit and len(items) >= 2:
                if pos_in_unit == 0:
                    action_str = "AMBIL DULU" if current_order == 1 else f"AMBIL KE-{current_order}"
                    obj.pickup_priority_label = f"PRIORITAS #{current_order}: {action_str} [ATAS TUMPUKAN]"
                else:
                    obj.pickup_priority_label = (
                        f"PRIORITAS #{current_order}: AMBIL KE-{current_order} [BAWAH TUMPUKAN]"
                    )
            else:
                action_str = "AMBIL DULU" if current_order == 1 else f"AMBIL KE-{current_order}"
                obj.pickup_priority_label = f"PRIORITAS #{current_order}: {action_str} [{dist_tag}]"
            current_order += 1

def get_active_priority_target(objects: List[DetectedObject]) -> Optional[DetectedObject]:
    """Mengembalikan 1 objek TARGET dengan Priority ID #1 (yang harus diambil duluan oleh robot)."""
    for o in objects:
        if o.is_inside_field and o.priority_id == 1:
            return o
    return None

