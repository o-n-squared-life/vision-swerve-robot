# Kalibrasi

Semua angka di bawah ada di `src/vision_swerve/vision_swerve/constants.py`, di berkas
`config_lapangan_noir.json` (parameter HSV + `roi_points`), atau di
`config/vision_params.yaml` (parameter node ROS 2). Nilai bawaan berasal dari model optik
skrip v53 dan belum dikalibrasi untuk rig mana pun. Jalankan prosedur ini sebelum memakai
modul jarak atau proyeksi lantai.

## 1. Apa yang perlu dikalibrasi, dan efeknya kalau salah

| Parameter | Arti | Akibat kalau salah |
|---|---|---|
| `focal_length_px` | panjang fokus dalam piksel | jarak salah secara linier (2× → semua jarak 2×) |
| `dist_scale_pct` | pengali kasar di atas focal (100 = netral) | sama, tetapi tanpa mengubah focal |
| `front_edge_offset_cm` | geser acuan ke tepi depan kotak | jarak bias tetap (offset konstan) |
| `krai_mode_idx`, `big_box_cm`, `small_box_cm` | mode ukuran kotak KRAI 35×35 / SKYBLOCK 20×20 | jarak salah besar (rasio 35/20) |
| `roi_points` (4 titik, 8 angka) | trapesium lantai pada citra | klasifikasi ukuran AUTO salah; proyeksi lantai salah |
| `field_width_m`, `field_length_m` | ukuran lantai nyata | skala proyeksi lantai salah |
| `mount_x_m/y_m/yaw_rad` | posisi & yaw kamera di `base_link` | target muncul di arah yang salah |
| `fx, fy, cx, cy, dist_coeffs` | intrinsik untuk `sensor_msgs/CameraInfo` | `camera_info` tidak valid (dipublikasikan sebagai nol) |

## 2. Kalibrasi jarak (yang paling menentukan)

Estimasi memakai model pinhole (`distance.py`):

```
eff_focal = focal_length_px * dist_scale_pct / 100
eff_face_px = max(max(w_px, min(w_px, h_px) * 0.94), 4.0)     # kompensasi muka tampak miring
raw_cm    = lebar_kotak_cm * eff_focal / eff_face_px + front_edge_offset_cm
```

Prosedur kalibrasi satu titik (setara tombol kalibrasi 1-klik v11):

1. Taruh kotak acuan (mis. 35×35 cm) di jarak yang diukur dengan meteran, mis. `200 cm`.
2. Baca `eff_face_px` dari bounding box pada citra (lebar muka dalam piksel).
3. Hitung `focal_length_px = ref_distance_cm * eff_face_px / object_width_cm`.

Contoh: `focal = 200 * 265 / 35 = 1514.3 px`.

Nilai bawaan `753.77 px` setara dengan HFOV ≈ 46° pada citra 640×480
(`(640/2) / tan(23°) ≈ 753.8`). Itu model optik v11, bukan hasil kalibrasi kamera rig.

Uji ulang di 2 sampai 3 jarak lain (mis. 100 cm dan 300 cm), lalu setel `dist_scale_pct`
atau `front_edge_offset_cm` bila masih ada sisa galat:

- galat proporsional (100 cm terbaca 90, 300 cm terbaca 270): setel `focal_length_px` atau
  `dist_scale_pct`;
- galat konstan (selalu lebih 10 cm): setel `front_edge_offset_cm`.

Verifikasi: `enable_distance: true`, jalankan mode mandiri, dan bandingkan `front_cm`
pada `vision/target_distance` (atau laporan konsol mode mandiri) dengan meteran.
Toleransi wajar ±10% di 1 sampai 3 m untuk kotak 35 cm; di luar itu parameter belum benar.

## 3. ROI lantai dan klasifikasi ukuran otomatis

`roi_points` = 4 titik `[x1,y1, x2,y2, x3,y3, x4,y4]` trapesium lantai pada citra
(urut: kiri-bawah, kanan-bawah, kanan-atas, kiri-atas). Titik ini dipakai untuk:

- membatasi area deteksi lapangan kuning;
- menghitung "ukuran acuan" `expected_std_box_px_at_y(y)` (kurva ukuran kotak vs baris citra);
- klasifikasi ukuran kotak mode AUTO (`krai_mode_idx: 0`), yang membandingkan lebar objek
  dengan lebar lapangan nyata: `est_width_cm = eff_face_px / expected_field_px * field_width_m * 100`,
  ambang 26.5 cm → 35 cm, di bawahnya 20 cm.

Karena itu mode AUTO hanya masuk akal bila `field_width_m` diisi. Untuk pengukuran, lebih
aman memaksa ukuran kotak: `krai_mode_idx: 1` (35×35) atau `2` (20×20).

Menyalin `roi_points` dari citra: jalankan mode mandiri, gunakan trackbar/klik pada jendela
kalibrasi (`DualWindowUIController`); hasil klik disimpan ke `config_lapangan_noir.json`
saat program berhenti (`save_config()`).

## 4. Proyeksi lantai dan kerangka robot

Aktifkan `enable_field_projection: true` hanya setelah `roi_points`, `field_width_m`,
`field_length_m`, dan mount kamera diisi. Yang dipakai (`transform.py`):

- `FieldGeometry` (dari `roi_points` + ukuran lapangan) memetakan titik piksel → meter
  pada bidang lantai (`vision_field`: x = sepanjang lapangan, y = melintang);
- `CameraMount(mount_x_m, mount_y_m, mount_yaw_rad)` memetakan `vision_field` → `base_link`
  (REP-103: +x depan, +y kiri, +z atas; yaw positif = kiri/berlawanan jarum jam).

Tanpa kalibrasi ini, node tidak menerbitkan `vision/target_point`/`vision/target_pose`:
topiknya tetap aktif, tetapi publisher dilewati untuk frame itu, dan tidak ada koordinat
karangan.

## 5. Kamera

- Mode `camera_mode: noir` (bawaan) memakai HSV NoIR V2 + `swap_rb` untuk kamera Pi NoIR
  (kanal R/B tertukar). Mode `camera_mode: webcam` memakai rentang HSV kamera biasa.
- `swap_rb: true` bila kotak merah terbaca biru (atau sebaliknya) pada tampilan masker.
- `frame_width`/`frame_height` harus sama dengan `roi_points`, `fx/fy/cx/cy`, dan
  `focal_length_px`: kalau resolusi diubah, ulangi kalibrasi.

## 6. Berkas konfigurasi mana yang diedit?

HSV, `roi_points`, dan `swap_rb` disimpan di
`src/vision_swerve/vision_swerve/config_lapangan_noir.json`, berkas kanonik yang dipasang
sebagai *package data* sehingga dicari relatif terhadap modul. UI mode mandiri menulis ke
berkas ini saat keluar.

Parameter node ROS 2 (topik, laju, frame, mode, kalibrasi jarak/proyeksi/mount) ada di
`src/vision_swerve/config/vision_params.yaml`; timpa dengan
`ros2 launch vision_swerve vision.launch.py params_file:=/path/params.yaml`.

Salinan di `legacy/field_selection/` dan `legacy/older_pipeline/` hanya untuk skrip arsip,
karena skrip-skrip itu mencari JSON relatif ke direktorinya sendiri.
