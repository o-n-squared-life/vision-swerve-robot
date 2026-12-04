# Arsitektur

## Lapisan dan aturan dependensi

```mermaid
flowchart TD
  subgraph masuk["Masuk / keluar"]
    cam[camera.py<br/>ThreadedCameraStream]
    ui[ui.py · visualization.py<br/>OpenCV HUD]
    ros[ros_node.py<br/>rclpy]
  end
  subgraph inti["Inti persepsi (tanpa ROS, tanpa GUI)"]
    pre[preprocessing.py]
    seg[segmentation.py]
    det[detection.py]
    trk[tracking.py]
    geo[geometry.py]
    pri[priority.py]
    dis[distance.py]
    trf[transform.py]
  end
  subgraph data["Data & konfigurasi"]
    mod[models.py]
    con[config.py · constants.py]
  end
  pipe[pipeline.py<br/>VisionPipeline]
  stand[standalone.py<br/>mode mandiri]

  cam --> pipe
  con --> pipe
  pipe --> pre --> seg --> det --> trk --> geo --> pri --> dis --> trf
  pipe --> mod
  pipe --> stand
  pipe --> ros
  stand --> ui
  ros --> ui
```

Aturan yang dijaga:

1. **Inti tidak mengimpor ROS maupun GUI.** `preprocessing`, `segmentation`, `detection`,
   `tracking`, `geometry`, `priority`, `distance`, `transform` hanya bergantung pada
   `numpy`, `cv2`, `models`, `config`, `constants`. Karena itu inti dapat diuji tanpa
   kamera dan tanpa ROS.
2. **Hanya `pipeline.py` yang menggabungkan.** Mode mandiri dan node ROS 2 memakai
   `VisionPipeline` yang sama; tidak ada logika deteksi yang disalin ke node.
3. **`ros_node.py` bersifat daun.** Tidak ada modul lain yang mengimpornya (selain
   `setup.py` untuk entry point).
4. **Persepsi tidak menggerakkan robot.** Tidak ada `cmd_vel`, tidak ada kinematika swerve,
   tidak ada driver motor di paket ini.

## Peta modul

| Modul | Tanggung jawab | Bergantung pada |
|---|---|---|
| `constants.py` | konstanta bawaan v53, ukuran frame, nama berkas config, poligon lapangan default | — |
| `config.py` | `YellowFieldConfigManager`: muat/simpan HSV, `roi_points`, `swap_rb`; menulis ulang JSON saat keluar | `constants` |
| `models.py` | `DetectedObject`, `DetectionStats` (dataclass) | numpy |
| `camera.py` | `ThreadedCameraStream`: picamera2/V4L2 di thread terpisah, mode simulasi, reconnect, `read_latest()`, `is_healthy` | cv2, constants |
| `preprocessing.py` | operasi citra murni: `_inrange_hue_with_wrap`, `_ground_anchored_box_cleanup` | cv2, numpy |
| `segmentation.py` | `segment_field_and_boxes_noir` / `_webcam`: HSV lapangan + kotak; `segment_field_and_boxes` dipilih `camera_mode` | preprocessing, config |
| `detection.py` | `detect_objects_on_yellow_field`: kandidat, evaluasi bentuk, pemisahan mahkota atas, kandidat skyblock | segmentation, models |
| `tracking.py` | `TemporalStackStabilizer`: stabilkan status tumpukan antar-frame + `track_id` | models |
| `geometry.py` | kontak pita lantai, kurva `expected_std_box_px_at_y`, penyelesaian tumpukan, kriteria ukuran skyblock | models |
| `priority.py` | `assign_pickup_priority_order`, `get_active_priority_target` (atas tumpukan → baris terdekat) | models, geometry |
| `distance.py` | `DistanceEstimator` pinhole + `DistanceCalibration` + `DistanceResult` (zona jarak, EMA) | constants |
| `transform.py` | `FieldGeometry`, `GroundPlaneProjector` (piksel→lantai), `CameraMount` (lantai→`base_link`) | numpy |
| `pipeline.py` | `VisionPipeline`: satu frame → `VisionResult`; `step()`, `process()`, `to_field()`, `mask_view()`, `reset_tracking()` | semua inti |
| `ui.py` | `DualWindowUIController`: dua jendela OpenCV + trackbar kalibrasi | config, cv2 |
| `visualization.py` | HUD kamera, tampilan masker `pengaturan_lapangan`, laporan konsol | models, cv2 |
| `standalone.py` | mode mandiri: argparse, loop, kamera+UI, tanpa ROS | pipeline, ui, visualization |
| `ros_node.py` | `VisionNode` + `main()`: parameter, QoS, publikasi, status, shutdown | rclpy, pipeline, transform |

## Alur satu frame (`VisionPipeline.step`)

1. `camera.read_latest(swap_rb)` → `(ok, frame_bgr, frame_id)`; bila belum ada frame, `step()` mengembalikan `None`.
2. `segmentation.segment_field_and_boxes*` → `(mask_lapangan, mask_kuning, kandidat_merah, kandidat_biru)`.
3. `detection.detect_objects_on_yellow_field` → daftar `DetectedObject` (`is_inside_field`, skor bentuk/warna, `bbox`, `center_px`, `ground_px`, `field_contact_pct`).
4. `tracking.TemporalStackStabilizer.stabilize` → status tumpukan stabil + `track_id` persisten.
5. `geometry.resolve_stacked_targets` → peran tumpukan (`ATAS TUMPUKAN`/`BAWAH`/`TUNGGAL`) dan `base_ground_y`.
6. `priority.assign_pickup_priority_order` → `priority_id` (`#1..#3`) dan `pickup_priority_label`;
   `get_active_priority_target` → target #1 (`VisionResult.active_target`).
7. `distance.DistanceEstimator.estimate` per objek (bila diaktifkan) → `VisionResult.distances`.
8. `transform` (bila dikonfigurasi) mengubah `ground_px` → lantai (m) → `base_link`.
9. `VisionResult` dikembalikan: `objects`, `stats`, `active_target`, `fps`, `camera_ok`, `distances`,
   `mask`/`debug_frame` (opsional — tidak dibuat di mode ROS kecuali diminta, agar tidak menyalin memori).

## Kontrak data

- `DetectedObject` (`models.py`) — identitas (`obj_id`, `track_id`), status (`is_inside_field`,
  `is_stacked`, `label_status`), kualitas (`confidence_pct`, `shape_score_pct`, `color_score_pct`,
  `field_contact_pct`), geometri (`bbox`, `center_px`, `ground_px`, `rot_box_pts`, `size_ratio_to_std`),
  urutan ambil (`priority_id`, `pickup_order`, `pickup_priority_label`), peran tumpukan
  (`stack_role`, `base_ground_y`, `is_tower`, `tower_desc`).
- `DistanceResult` — `krai_type`, `object_width_cm`, `front_cm`, `front_m`, `center_cm`, `center_3d_cm`, `angle_deg`, `zone`.
- `VisionResult` — agregat per frame (lihat alur langkah 9).
- Keluaran ROS 2 memakai pesan standar, bukan pesan kustom; pemetaan field ada di README.

## Model thread dan penanganan kesalahan

- **Satu thread kamera** (`ThreadedCameraStream._update_loop`) melakukan `read()`/capture
  yang blocking, menyimpan *frame terbaru*; `read_latest()` hanya menyalin di bawah lock.
  Node ROS 2 karena itu tidak pernah menunggu perangkat di dalam callback.
- **Satu timer** di node (`_on_timer`) memanggil `pipeline.step()`; tidak ada subscription
  dan tidak ada pekerjaan berat di callback lain → callback tidak memblokir.
- **Kamera putus**: thread mencoba ulang setiap `reconnect_after_s` dan menambah
  `reconnect_count`; `is_healthy` menjadi `False` bila usia frame melewati ambang itu.
  Node menahan publikasi citra dan menulis status `CAMERA_STALE` — bukan crash.
- **Kegagalan tak terduga** ditangkap di `_on_timer`: logger mencatat, status `ERROR`
  diterbitkan, loop tetap hidup (tidak mematikan node).
- **Shutdown bersih**: `VisionNode.shutdown()` melepas timer, `pipeline.close()` melepas
  kamera, `MultiThreadedExecutor.shutdown()`, lalu `destroy_node()`.
- **Degradasi jujur**: `vision_msgs` tidak ada → topik deteksi dilewati; `fx/fy` nol →
  `camera_info` tidak dibuat; kalibrasi lantai kosong → `target_point`/`target_pose` dilewati.

## Keputusan desain

| Keputusan | Alasan |
|---|---|
| Port verbatim dari v27/v53, bukan tulis ulang | Paritas perilaku dapat dibuktikan lewat golden-master; menulis ulang berisiko mengubah tuning lapangan yang sudah terbukti. |
| Golden-master dibekukan **sebelum** memecah kode | Satu-satunya cara membuktikan refactor tidak mengubah hasil deteksi. |
| `config_lapangan_noir.json` jadi *package data* (bukan `share/`) | `CONFIG_FILENAME` meresolusi relatif terhadap modul; satu salinan kanonik, aman dari direktori kerja mana pun. |
| `config/vision_params.yaml` dibangkitkan dari `declare_parameter` | Mustahil melenceng dari kode; YAML berisi tepat parameter yang dideklarasikan. |
| YAML ketiga jenis QoS berbeda | Citra = sensor data (BEST_EFFORT); deteksi = RELIABLE depth 10; status = TRANSIENT_LOCAL agar pembaca yang baru mulai langsung menerima status terakhir. |
| `VisionPipeline` dipakai dua mode | Menghilangkan duplikasi algoritma antara mode mandiri dan mode ROS. |
| Nama/istilah Indonesia dipertahankan | Konsisten dengan operator dan skrip asal; istilah ROS 2 tetap bahasa Inggris standar. |
| Eksperimen dipindah ke `legacy/`, bukan dihapus | Nol risiko kehilangan riwayat; akar tetap bersih. |

## Titik ekstensi

- **Menambah warna/kelas**: tambahkan rentang HSV di `config_lapangan_noir.json` dan
  cabang di `segmentation.py`/`detection.py`.
- **Menambah konsumen ROS 2**: berlangganan `vision/detections` dan `vision/target_pose`;
  tidak perlu mengubah paket ini.
- **TF dinamis**: ganti pemanggilan `CameraMount.field_to_base_link` di node dengan lookup
  TF `base_link`→`camera`, lalu pakai `GroundPlaneProjector` untuk lantai.
- **Kamera kedua**: buat instance `ThreadedCameraStream` + `VisionPipeline` sendiri (jangan
  bergantung pada `tracking._GLOBAL_STACK_STABILIZER`).

## Utang teknis yang disadari

1. `tracking._GLOBAL_STACK_STABILIZER` adalah state global warisan v53 (satu instance per proses).
2. `segmentation.py` masih memakai `~np.bool_` (peringatan di Python ≥ 3.14; hilang di 3.16).
3. Ambang geometri/prioritas warisan lapangan asal belum diparameterkan.
4. `vision_msgs` opsional menimbulkan dua jalur perilaku (dengan/tanpa topik deteksi).
