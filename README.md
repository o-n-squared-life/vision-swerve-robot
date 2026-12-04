# vision_swerve — subsistem persepsi visi untuk robot swerve

Paket ROS 2 (ament_python) yang mengubah citra kamera menjadi **informasi target** untuk
robot swerve: deteksi kotak **MERAH**/**BIRU** di atas lapangan **kuning**, konsistensi
tumpukan antar-frame, prioritas pengambilan, estimasi jarak, dan (opsional) proyeksi titik
ke kerangka `base_link`.

Paket ini **murni persepsi**. Tidak ada perintah aktuator, tidak ada kinematika roda,
tidak ada `cmd_vel`. Konsumen (node navigasi/pengambil keputusan) yang memutuskan gerak:

```mermaid
flowchart LR
  cam[Kamera NoIR / webcam] --> node[vision_swerve<br/>vision_node]
  node -->|vision/detections| nav[Node navigasi /<br/>pengambil keputusan]
  node -->|vision/target_point<br/>vision/target_pose| nav
  nav -->|cmd_vel| swerve[Kontroler swerve]
  swerve --> motor[Motor]
```

## Kemampuan deteksi

- Segmentasi lapangan kuning (HSV NoIR V2 atau webcam) + penyaringan bentuk kotak.
- Klasifikasi warna MERAH / BIRU (+ SKYBLOCK 20 cm), dengan skor bentuk dan skor warna.
- Pemisahan **TARGET** (di dalam lapangan) vs **NON TARGET** (di luar lapangan).
- Konsistensi antar-frame: `TemporalStackStabilizer` menstabilkan status tumpukan dan
  memberi `track_id` persisten.
- Prioritas pengambilan: objek **paling atas** pada tumpukan, lalu **baris terdekat** ke
  kamera; label seperti `ATAS TUMPUKAN` / `BARIS TUNGGAL`, `#1`, `#2`, `#3`.
- Deteksi TOWER (3 tingkat dibaca sebagai satu kesatuan tanpa nomor prioritas).
- Estimasi jarak pinhole (mode AUTO 35×20 cm, atau dipaksa 35×35 / 20×20) dengan EMA
  dan reset saat lompatan besar; laporan zona jarak.
- Proyeksi piksel → lantai (meter) → `base_link`, **hanya** bila dikonfigurasi.

## Struktur repositori

```
vision-swerve-robot/
├── src/vision_swerve/               # paket ROS 2 + mode mandiri
│   ├── package.xml  setup.py  setup.cfg  requirements.txt
│   ├── resource/vision_swerve       # penanda paket ament
│   ├── config/vision_params.yaml    # parameter node (satu sumber kebenaran)
│   ├── launch/vision.launch.py
│   ├── vision_swerve/               # 18 modul (lihat docs/ARCHITECTURE.md)
│   └── test/                        # 54 unittest + golden-master
├── docs/                            # ARCHITECTURE.md, CALIBRATION.md, AUDIT.md
├── legacy/                          # arsip eksperimen (tidak dipakai produksi)
└── LICENSE                          # Apache-2.0
```

## Kebutuhan perangkat keras

- Raspberry Pi 3 (target asal skrip, `PROC_SCALE = 0.5` → pemrosesan 320×240) atau
  komputer/laptop dengan kamera USB.
- Kamera: **Pi NoIR** (mode `noir`, kanal R/B tertukar) atau webcam biasa (mode `webcam`).
- Kalibrasi opsional: papan catur, meteran, kotak KRAI 35×35 cm / SKYBLOCK 20×20 cm.

## Dependensi

| Mode | Dependensi |
|---|---|
| Mandiri | Python ≥ 3.10, `numpy`, `opencv-python` (`requirements.txt`) |
| ROS 2 | `rclpy`, `sensor_msgs`, `geometry_msgs`, `std_msgs`, `vision_msgs`, `python3-numpy`, `python3-opencv` |
| Opsional | `picamera2` + `libcamera` (modul `picamera2` terdeteksi otomatis) |

Lingkungan pengembangan yang dipakai saat verifikasi: **Python 3.14.9, numpy 2.5.5,
OpenCV 5.1.0**; **ROS 2 tidak terpasang** di sana (lihat *Status pengujian*).

## Instalasi

```bash
# 1) Mode mandiri (tanpa ROS 2)
cd vision-swerve-robot
python3 -m venv .venv
.venv/bin/pip install -r src/vision_swerve/requirements.txt
.venv/bin/pip install -e src/vision_swerve      # memasang skrip vision_standalone

# 2) Mode ROS 2 (di mesin yang punya ROS 2; mis. Humble/Jazzy)
#    Letakkan folder src/vision_swerve di dalam workspace colcon:
mkdir -p ~/ros2_ws/src && cp -r src/vision_swerve ~/ros2_ws/src/
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y    # numpy, opencv, vision_msgs
colcon build --symlink-install --packages-select vision_swerve
source install/setup.bash
```

## Konfigurasi kamera

- `camera_mode: "noir"` (bawaan) atau `"webcam"`.
- `swap_rb: true` bila kanal merah/biru tertukar pada tampilan masker.
- `frame_width`/`frame_height` harus sinkron dengan `roi_points` dan `focal_length_px`.
- `camera_index` untuk V4L2 (`/dev/video0` → `0`); diabaikan bila picamera2 aktif.

Rincian di `src/vision_swerve/config/vision_params.yaml`.

## Kalibrasi

Parameter kalibrasi **belum diisi** (`focal_length_px: 0.0`, `roi_points` nol,
`field_width_m: 0.0`). Modul jarak dan proyeksi lantai sengaja nonaktif secara bawaan
(`enable_distance: false`, `enable_field_projection: false`) supaya node tidak pernah
menerbitkan angka karangan.

Prosedur lengkap (rumus, contoh hitung, verifikasi dengan meteran): **[`docs/CALIBRATION.md`](docs/CALIBRATION.md)**.

## Mode mandiri (tanpa ROS 2)

```bash
.venv/bin/vision_standalone                          # GUI: kamera + jendela kalibrasi
.venv/bin/vision_standalone --simulasi               # citra simulasi (tanpa kamera)
.venv/bin/vision_standalone --headless               # tanpa GUI, laporan konsol
.venv/bin/vision_standalone --self-test --simulasi   # uji cepat lalu keluar
.venv/bin/vision_standalone --swap-rb                # tukar kanal R/B
# tanpa instalasi: PYTHONPATH=src/vision_swerve .venv/bin/python -m vision_swerve.standalone
```

UI menyediakan trackbar kalibrasi (HSV, ROI, swap R/B); **saat keluar, pengaturan
disimpan ke `vision_swerve/config_lapangan_noir.json`** — berkas kanonik HSV + ROI.

## Mode ROS 2

```bash
ros2 run vision_swerve vision_node                    # langsung (parameter dari YAML)
ros2 launch vision_swerve vision.launch.py            # + parameter default
ros2 launch vision_swerve vision.launch.py use_simulation:=true       # tanpa kamera
ros2 launch vision_swerve vision.launch.py params_file:=/path/params.yaml
ros2 launch vision_swerve vision.launch.py --show-args                # daftar argumen
```

Laju proses/publikasi diatur `process_rate_hz` (0 = tanpa pembatas), `publish_rate_hz`,
`image_rate_hz`, `status_rate_hz`. Kamera terputus ditangani otomatis: percobaan sambung
ulang setiap `reconnect_after_s`, status `camera_ok: false` selama putus.

## Topik ROS 2

| Topik | Tipe | QoS | Isi |
|---|---|---|---|
| `camera/image_raw` | `sensor_msgs/msg/Image` | sensor data (BEST_EFFORT, depth 5) | citra BGR terkini; hanya bila `publish_image` |
| `camera/camera_info` | `sensor_msgs/msg/CameraInfo` | sensor data | hanya bila `fx` dan `fy` diisi |
| `vision/detections` | `vision_msgs/msg/Detection2DArray` | RELIABLE, depth 10 | semua objek + hipotesis kelas + skor |
| `vision/target_point` | `geometry_msgs/msg/PointStamped` | RELIABLE, depth 10 | titik target pada bidang lantai (`vision_field`) |
| `vision/target_pose` | `geometry_msgs/msg/PoseStamped` | RELIABLE, depth 10 | posisi target di `base_link`; hanya bila `publish_target_pose` |
| `vision/target_distance` | `std_msgs/msg/Float32` | RELIABLE, depth 10 | jarak ujung depan target (cm); hanya bila `enable_distance` |
| `vision/status` | `std_msgs/msg/String` | RELIABLE + TRANSIENT_LOCAL, depth 1 | JSON status sistem (fps, kamera, jumlah objek, target aktif) |

Semua nama topik dapat diubah lewat parameter (`image_topic`, `detections_topic`, ...).
Semua topik memakai namespace relatif; jalankan node di dalam namespace robot bila perlu
(`ros2 run vision_swerve vision_node --ros-args -r __ns:=/robot1`).

## Kontrak data

- `vision/detections`: satu `Detection2D` per objek. `id` = `track_id`, `results[0].hypothesis.class_id`
  = `MERAH`/`BIRU`/`SKYBLOCK`, `hypothesis.score` = keyakinan (0–1), `bbox.center` + `bbox.size`
  dalam piksel, dan `results[0].pose` memuat `ground_px` (titik dasar objek di lantai).
- `vision/target_point`/`target_pose`: hanya objek prioritas **#1** yang layak diambil.
- `vision/target_distance`: `Float32` cm untuk target #1.
- `vision/status`: JSON, mis.
  `{"frame": 120, "fps": 14.8, "camera_ok": true, "objects": 3, "targets": 2, "active_target_id": 7, "distances_enabled": true, "field_projection": true}`.
- Tidak ada topik yang menerbitkan pesan saat sistem tidak dapat menghitung nilainya
  (proyeksi lantai tanpa kalibrasi → publisher dilewati, bukan dikarang).

## Konvensi kerangka koordinat

| Frame | Arti |
|---|---|
| `camera` (`camera_frame_id`) | kerangka optik kamera: +x kanan citra, +y bawah citra, +z ke depan (REP-103 untuk kamera) |
| `vision_field` (`field_frame_id`) | bidang lantai hasil kalibrasi: +x sepanjang lapangan menjauh kamera, +y melintang ke kiri citra, +z atas |
| `base_link` (`robot_frame_id`) | badan robot, REP-103: +x depan, +y kiri, +z atas |

Titik pada citra juga tersedia sebagai **piksel** di `Detection2D` — jangan diperlakukan
sebagai koordinat dunia. Transformasi `vision_field` → `base_link` memakai
`CameraMount` (`mount_x_m`, `mount_y_m`, `mount_yaw_rad`). Bila robot sudah menerbitkan
TF `base_link` → `camera`, TF itulah sumber kebenaran; parameter mount hanya untuk
menjalankan sistem visi secara mandiri.

## Status pengujian

Yang **benar-benar dijalankan** (Python 3.14.9, numpy 2.5.5, OpenCV 5.1.0, ROS 2 tidak ada):

```bash
.venv/bin/python -m unittest discover -s src/vision_swerve/test -t src/vision_swerve
# → Ran 54 tests ... OK   (kamera simulasi, segmen, deteksi, golden-master v27,
#    geometri, jarak, pelacakan, transformasi, prioritas, kontrak node ROS 2)
```

Golden-master membandingkan hasil rangkaian frame simulasi dengan keluaran skrip
rujukan `legacy/field_selection/selection_object_field27.py` (dibekukan di
`test/data/golden_detections.json`), sehingga refactor terbukti tidak mengubah deteksi.
Diperiksa ulang dengan regenerasi penuh:

```bash
.venv/bin/python src/vision_swerve/test/tools/make_golden.py
# menulis ulang test/data/{sim_frame_*.png,golden_detections.json} dari skrip arsip;
# hasilnya byte-identik dengan acuan yang dibekukan (dibuktikan dengan diff -r)
```

**Belum diuji / tidak dapat diuji di lingkungan ini** (dinyatakan jujur, bukan asumsi):

- perkakasan nyata: kamera V4L2 dan picamera2 (tidak ada perangkat, modul `picamera2` tidak terpasang);
- runtime ROS 2: `colcon build`, `ros2 run/launch`, QoS, dan `vision_msgs` (ROS 2 tidak terpasang);
- jalur `CameraInfo` nyata (`fx`,`fy` belum dikalibrasi → publisher memang tidak dibuat);
- kalibrasi jarak/proyeksi lantai pada rig (parameter nol → jalur ini berstatus nonaktif);
- integrasi dengan node navigasi/kontroler swerve (di luar cakupan paket ini).

## Pemecahan masalah

| Gejala | Sebab / tindakan |
|---|---|
| Deteksi kosong, lapangan tidak terdeteksi | `require_yellow_field: true` dan lapangan tidak kuning → setel HSV lewat UI mandiri, atau `require_yellow_field: false` untuk uji cepat |
| Merah terbaca biru | `swap_rb: true` |
| Jarak melompat-lompat | wajar saat kotak keluar-masuk deteksi; pakai `enable_distance` setelah kalibrasi, cek `track_id` stabil |
| `vision/target_point` tidak muncul | `enable_field_projection: false` atau kalibrasi lantai belum lengkap |
| `vision/detections` tidak muncul | `vision_msgs` tidak terpasang (node menulis status tanpa topik deteksi) |
| Node lambat / CPU tinggi | turunkan `frame_width/height`, `process_rate_hz` (mis. 15), atau `publish_image: false` |
| `RuntimeError: Node has already been added` | node dibuat dua kali; jalankan satu proses per node |
| Peringatan `Bitwise inversion '~' on bool` | dari ekspresi penyaring lantai warisan v53 di `segmentation.py`; perilaku benar di Python < 3.16, lihat *Batasan* |

## Batasan yang diketahui

1. **Kalibrasi kosong**: jarak/proyeksi lantai nonaktif sampai diisi; lihat `docs/CALIBRATION.md`.
2. **`vision_msgs` belum tentu ada**: `vision/detections` dilewati bila modul tidak dapat diimpor
   (mode mandiri dan topik lain tetap jalan).
3. **Peringatan deprecasi Python ≥ 3.14**: `~np.bool_` di `segmentation.py` (warisan v53) akan
   hilang di Python 3.16; logika deteksi belum diubah agar paritas golden-master terjaga.
4. **State global** `tracking._GLOBAL_STACK_STABILIZER` (warisan v53): satu penstabil per proses.
   Untuk beberapa kamera dalam satu proses, buat instance `TemporalStackStabilizer` sendiri.
5. **Ambang prioritas & geometri** (`geometry.py`, `priority.py`) adalah hasil tuning lapangan
   asal; lapangan dengan ukuran/posisi kamera berbeda perlu penyesuaian `roi_points` dan
   `field_width_m`.
6. **Belum ada TF otomatis**: transformasi `vision_field` → `base_link` memakai parameter
   statis `mount_*`, bukan TF dinamis.

## Lisensi

Apache-2.0 (lihat `LICENSE`). Skrip eksperimen di `legacy/` disimpan sebagai riwayat
pengembangan — lihat `legacy/README.md`.
