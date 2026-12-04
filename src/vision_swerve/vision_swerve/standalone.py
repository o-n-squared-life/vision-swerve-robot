"""Mode mandiri tanpa ROS 2: menjalankan pipeline + UI OpenCV (setara skrip v53 asli)."""

from __future__ import annotations

import argparse
from typing import List
import cv2
import numpy as np
import time
from .constants import CONFIG_FILENAME, FRAME_HEIGHT, FRAME_WIDTH
from .models import DetectedObject, DetectionStats
from .config import YellowFieldConfigManager
from .tracking import _GLOBAL_STACK_STABILIZER
from .priority import get_active_priority_target
from .detection import detect_objects_on_yellow_field
from .visualization import build_pengaturan_lapangan_mask_view, draw_main_camera_hud, print_console_report
from .ui import DualWindowUIController
from .camera import ThreadedCameraStream


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deteksi Merah/Biru NoIR V2 + Konsistensi Tumpukan & Prioritas Pengambilan (Versi v31)"
    )
    parser.add_argument("--simulasi", action="store_true", help="Jalankan mode simulasi")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI")
    parser.add_argument("--swap-rb", action="store_true", help="Balik kanal warna Merah dan Biru jika diperlukan")
    parser.add_argument("--self-test", action="store_true", help="Jalankan pengujian otomatis")
    args = parser.parse_args()

    cfg = YellowFieldConfigManager(CONFIG_FILENAME)
    if args.swap_rb:
        cfg.swap_rb = True

    camera = ThreadedCameraStream(FRAME_WIDTH, FRAME_HEIGHT, use_simulation=args.simulasi or args.self_test)
    ui = DualWindowUIController(cfg, headless=args.headless or args.self_test)

    if args.self_test:
        _GLOBAL_STACK_STABILIZER.reset()
        ok, frame1, _ = camera.read_latest(swap_rb=cfg.swap_rb)
        assert ok
        objs, mask_view_raw, st = detect_objects_on_yellow_field(frame1, cfg, use_temporal_stabilizer=True)
        print_console_report(objs, 15.8)
        targets = [o for o in objs if o.is_inside_field]
        non_targets = [o for o in objs if not o.is_inside_field]
        assert len(targets) == 3, f"Expected 3 targets inside field (2 stacked + 1 row-2), got {len(targets)}"
        assert len(non_targets) == 2, f"Expected 2 stacked non-targets outside field, got {len(non_targets)}"
        assert targets[0].priority_id == 1 and targets[0].is_stacked, "Target #1 harus kotak ATAS tumpukan!"
        assert targets[1].priority_id == 2 and targets[1].stack_role == "BAWAH TUMPUKAN", (
            "Target #2 harus kotak BAWAH tumpukan!"
        )
        assert targets[2].priority_id == 3, "Target #3 harus kotak pada baris ke-2 yang lebih jauh dari kamera!"

        # Uji konsistensi Tracking ID pada frame ke-2 (bergerak sedikit)
        tid_t1, tid_t2, tid_t3 = targets[0].track_id, targets[1].track_id, targets[2].track_id
        assert len({tid_t1, tid_t2, tid_t3}) == 3 and min(tid_t1, tid_t2, tid_t3) >= 1
        frame2 = camera._generate_simulation_frame()
        objs2, _, _ = detect_objects_on_yellow_field(frame2, cfg, use_temporal_stabilizer=True)
        t2_list = [o for o in objs2 if o.is_inside_field]
        assert (t2_list[0].track_id, t2_list[1].track_id, t2_list[2].track_id) == (tid_t1, tid_t2, tid_t3), (
            "Tracking ID berubah saat objek bergerak antar-frame!"
        )
        # Simulasikan kotak #1 (atas tumpukan) selesai diambil robot -> kotak #2 harus promosi jadi Priority #1 dengan Tracking ID tetap!
        frame3 = frame2.copy()
        ux, uy, uw, uh = t2_list[0].bbox
        frame3[max(0, uy - 4):uy + uh + 2, max(0, ux - 4):ux + uw + 4] = (95, 92, 98)
        # Jalankan 3 frame berturut-turut setelah kotak atas diambil agar grace-period anti-flicker (2 frame) selesai
        for _ in range(3):
            objs3, _, _ = detect_objects_on_yellow_field(frame3, cfg, use_temporal_stabilizer=True)
        active = get_active_priority_target(objs3)
        assert active is not None and active.track_id == tid_t2 and active.priority_id == 1, (
            f"Setelah #1 diambil, target berikutnya harus ID:{tid_t2} dengan Priority #1!"
        )
        print(
            f"[SELF-TEST v43] SUKSES: Tracking ID persisten (ID:{tid_t1:02d}, ID:{tid_t2:02d}, ID:{tid_t3:02d}) "
            f"& Priority ID (#1 -> #2 -> #3) terverifikasi! Setelah ID:{tid_t1:02d} diambil, "
            f"ID:{active.track_id:02d} otomatis naik menjadi Priority #1."
        )
        camera.release()
        return

    prev_time = time.perf_counter()
    fps_ema = 15.5
    last_log_time = 0.0
    last_processed_id = -1
    objects: List[DetectedObject] = []
    combined_mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
    stats = DetectionStats()
    show_hud = False  # Default: sembunyikan panel HUD kiri atas dan tampilkan baris shortcut

    try:
        while True:
            ret, frame, frame_id = camera.read_latest(swap_rb=cfg.swap_rb)
            if not ret:
                time.sleep(0.005)
                continue

            if frame_id != last_processed_id:
                ui.sync_from_trackbars()
                objects, combined_mask, stats = detect_objects_on_yellow_field(
                    frame, cfg, use_temporal_stabilizer=True
                )
                last_processed_id = frame_id
                now = time.perf_counter()
                fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / max(now - prev_time, 1e-6))
                prev_time = now
                if now - last_log_time >= 0.5:
                    print_console_report(objects, fps_ema)
                    last_log_time = now

            if not args.headless:
                vis_main = draw_main_camera_hud(frame, objects, stats, fps_ema, show_hud=show_hud)
                if ui.calibrating_field:
                    cv2.rectangle(vis_main, (4, 32), (FRAME_WIDTH - 4, 58), (0, 120, 255), -1)
                    cv2.putText(
                        vis_main,
                        f"KLIK 4 SUDUT LAPANGAN KUNING ({len(ui.calib_points)}/4) - KiriAtas, KananAtas, KananBawah, KiriBawah",
                        (10, 49),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    for pt in ui.calib_points:
                        cv2.circle(vis_main, (pt[0], pt[1]), 6, (0, 255, 255), -1)
                vis_mask = build_pengaturan_lapangan_mask_view(combined_mask)

                cv2.imshow(ui.MAIN_WINDOW, vis_main)
                cv2.imshow(ui.MASK_WINDOW, vis_mask)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("r"):
                    cfg.reset_default()
                    _GLOBAL_STACK_STABILIZER.reset()
                    ui.sync_to_trackbars()
                elif key == ord("b"):
                    cfg.swap_rb = not cfg.swap_rb
                    cfg.save_config()
                elif key == ord("k"):
                    ui.start_field_calibration()
                elif key == ord("h"):
                    show_hud = not show_hud
                    print(f"[HUD] Panel HUD kiri atas {'DITAMPILKAN' if show_hud else 'DISEMBUNYIKAN (Mode Baris Shortcut)'}.")
                elif key == ord("s"):
                    cfg.save_config()
                    print("[SIMPAN] Parameter HSV Lapangan, Biru, dan Merah disimpan!")
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n[INFO] Program dihentikan oleh pengguna.")
    finally:
        cfg.save_config()
        camera.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

