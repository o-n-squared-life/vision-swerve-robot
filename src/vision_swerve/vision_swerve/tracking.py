"""Pelacakan objek: ``TemporalStackStabilizer`` (penstabil antar-frame + pemegang identitas) .

``TemporalStackStabilizer`` melakukan dua hal sekaligus, sesuai perilaku v53:

1. menstabilkan status objek antar-frame (anti-flicker TARGET/NON TARGET dan peran tumpukan);
2. mempertahankan ``track_id`` suatu objek selama objek itu masih terlihat.

Dengan ``use_temporal_stabilizer=False`` pada :func:`~vision_swerve.detection.detect_objects_on_yellow_field`,
``track_id`` hanya nomor indeks per frame (bukan identitas), seperti yang dibuktikan
``test/test_tracking.py::test_track_id_stable_with_stabilizer_only``.
"""

from __future__ import annotations

from collections import deque
from typing import Deque
from typing import Dict, List
import math
import numpy as np
from .models import DetectedObject


class TemporalStackStabilizer:
    """
    Penstabil Antar-Frame (Anti-Flicker) untuk Kamera Live Raspberry Pi:
    Menyimpan riwayat posisi, status TARGET/NON TARGET, dan status TUMPUK
    selama beberapa frame terakhir agar pembacaan objek bertumpuk tidak pernah
    berubah-ubah (flicker) akibat fluktuasi cahaya sesaat.
    """

    def __init__(self, history_len: int = 5):
        self.history_len = history_len
        self._tracks: List[Dict[str, object]] = []
        self._next_track_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def stabilize(self, objects: List[DetectedObject]) -> List[DetectedObject]:
        if not objects:
            for tr in self._tracks:
                tr["missed"] = int(tr["missed"]) + 1
            self._tracks = [tr for tr in self._tracks if int(tr["missed"]) <= 18]
            return objects

        used_tracks = set()
        for obj in objects:
            cx, cy = obj.center_px
            ox, oy, ow, oh = obj.bbox
            best_idx = -1
            best_dist = 1e9
            for idx, tr in enumerate(self._tracks):
                if idx in used_tracks:
                    continue
                # Izinkan pencocokan ke track SKYBLOCK yang terkunci (Label Lock) meskipun sesaat hanya terlihat 1 sisi warna
                is_locked_sky = bool(tr.get("locked_skyblock", False))
                same_color = (tr["color_name"] == obj.color_name)
                if not same_color:
                    if not (is_locked_sky and obj.color_name in ("BIRU", "MERAH")):
                        continue
                tcx, tcy = tr["center_px"]  # type: ignore[misc]
                dist = math.hypot(cx - tcx, cy - tcy)
                if dist <= max(78.0, 0.75 * float(max(ow, oh))) and dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx >= 0:
                used_tracks.add(best_idx)
                tr = self._tracks[best_idx]
                tr["missed"] = 0
                tr["center_px"] = (cx, cy)
                obj.track_id = int(tr["track_id"])
                cur_area = float(max(ow * oh, 1))
                if obj.color_name == "SKYBLOCK":
                    tr["sky_confirm"] = int(tr.get("sky_confirm", 0)) + 1
                    tr["single_color_frames"] = 0
                    tr["sky_area"] = cur_area
                    tr["color_name"] = "SKYBLOCK"
                    # Kunci Label Lock hanya jika 2 warna SKYBLOCK terkonfirmasi >= 3 frame berturut-turut
                    # (mencegah tumpukan 2 kotak besar yang baru masuk tepi layar terkunci salah jadi SKYBLOCK!)
                    if int(tr["sky_confirm"]) >= 3:
                        tr["locked_skyblock"] = True
                elif bool(tr.get("locked_skyblock", False)):
                    ref_area = float(tr.get("sky_area", cur_area))
                    sc_frames = int(tr.get("single_color_frames", 0)) + 1
                    tr["single_color_frames"] = sc_frames
                    # Hanya buka kunci jika terjadi lonjakan ukuran ekstrem dalam 1 frame (>2.35x)
                    # atau bertahan 1 warna sangat lama (>90 frame); bila mendekat bertahap tetap terkunci!
                    if cur_area > 2.35 * ref_area or sc_frames > 90:
                        tr["locked_skyblock"] = False
                        tr["sky_confirm"] = 0
                        tr["color_name"] = obj.color_name
                    else:
                        tr["sky_area"] = 0.85 * ref_area + 0.15 * cur_area
                        obj.color_name = "SKYBLOCK"
                else:
                    tr["sky_confirm"] = 0
                inside_hist: Deque[bool] = tr["inside_hist"]  # type: ignore[assignment]
                stack_hist: Deque[bool] = tr["stack_hist"]    # type: ignore[assignment]
                contact_hist: Deque[float] = tr["contact_hist"]  # type: ignore[assignment]
                inside_hist.append(obj.is_inside_field)
                stack_hist.append(obj.is_stacked)
                contact_hist.append(obj.field_contact_pct)

                # Mayoritas suara dari riwayat frame agar tidak berkedip
                inside_votes = sum(1 for v in inside_hist if v)
                stack_votes = sum(1 for v in stack_hist if v)
                stable_inside = inside_votes * 2 >= len(inside_hist)
                stable_stack = stack_votes * 2 >= len(stack_hist)

                obj.is_inside_field = stable_inside
                obj.is_stacked = stable_stack
                obj.label_status = "TARGET" if stable_inside else "NON TARGET"
                if stable_inside:
                    pos_contacts = [c for c in contact_hist if c > 0.0]
                    if pos_contacts:
                        obj.field_contact_pct = round(float(np.median(pos_contacts)), 1)
                else:
                    obj.field_contact_pct = 0.0
            else:
                assigned_tid = self._next_track_id
                self._next_track_id += 1
                obj.track_id = assigned_tid
                ins_dq: Deque[bool] = deque([obj.is_inside_field], maxlen=self.history_len)
                stk_dq: Deque[bool] = deque([obj.is_stacked], maxlen=self.history_len)
                cnt_dq: Deque[float] = deque([obj.field_contact_pct], maxlen=self.history_len)
                self._tracks.append({
                    "track_id": assigned_tid,
                    "color_name": obj.color_name,
                    "locked_skyblock": False,
                    "sky_confirm": 1 if obj.color_name == "SKYBLOCK" else 0,
                    "sky_area": float(max(ow * oh, 1)) if obj.color_name == "SKYBLOCK" else 0.0,
                    "single_color_frames": 0,
                    "center_px": (cx, cy),
                    "inside_hist": ins_dq,
                    "stack_hist": stk_dq,
                    "contact_hist": cnt_dq,
                    "missed": 0,
                    "last_obj": obj,
                })
                used_tracks.add(len(self._tracks) - 1)

        # Simpan salinan objek terakhir pada track untuk menahan kedipan 1-2 frame khusus kotak atas tumpukan
        for obj in objects:
            for tr in self._tracks:
                if int(tr["track_id"]) == obj.track_id:
                    tr["last_obj"] = obj
                    break

        for idx, tr in enumerate(self._tracks):
            if idx not in used_tracks:
                tr["missed"] = int(tr["missed"]) + 1
                last_obj = tr.get("last_obj")
                if (
                    int(tr["missed"]) <= 2
                    and isinstance(last_obj, DetectedObject)
                    and last_obj.is_stacked
                ):
                    # Pertahankan kotak atas tumpukan selama 1-2 frame jika kotak dasarnya masih ada di bawahnya
                    ux, uy, uw, uh = last_obj.bbox
                    ucx = last_obj.center_px[0]
                    overlaps_skyblock = any(
                        o.color_name == "SKYBLOCK"
                        and abs(o.center_px[0] - ucx) <= 0.65 * float(max(uw, o.bbox[2]))
                        and abs(o.center_px[1] - last_obj.center_px[1]) <= 0.65 * float(max(uh, o.bbox[3]))
                        for o in objects
                    )
                    has_base_still = any(
                        (not o.is_stacked)
                        and o.color_name != "SKYBLOCK"
                        and abs(o.center_px[0] - ucx) <= 0.50 * float(max(uw, o.bbox[2]))
                        and (o.bbox[1] + o.bbox[3]) > (uy + uh)
                        for o in objects
                    )
                    if has_base_still and not overlaps_skyblock:
                        objects.append(last_obj)

        self._tracks = [tr for tr in self._tracks if int(tr["missed"]) <= 18]
        return objects

_GLOBAL_STACK_STABILIZER = TemporalStackStabilizer(history_len=5)


