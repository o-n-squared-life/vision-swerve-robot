# Laporan audit & rencana refactor (Phase 1–2)

Bukti di bawah diambil dari repositori apa adanya sebelum perubahan: daftar berkas,
`git status`, jumlah baris, MD5 antar-varian, dan pembacaan sumber. Tidak ada klaim
perilaku tanpa pembacaan kode atau eksekusi.

## 1. Keadaan awal repositori

| Aspek | Temuan |
|---|---|
| Bahasa/framework | Python 3, OpenCV, numpy; TensorFlow Lite (warisan); tidak ada kode ROS |
| Berkas di akar | 46 berkas eksperimen (sebagian besar **untracked**), 4 skrip TFLite *tracked & termodifikasi*, 2 virtualenv (`venv/`, `.venv/`), tanpa `.gitignore` |
| Entry point | tidak ada: setiap eksperimen adalah skrip `__main__` sendiri |
| Konfigurasi | JSON (`config_lapangan_noir.json`) **terduplikasi** di akar dan di dalam paket; sisanya konstanta di dalam skrip |
| Pengujian | tidak ada satu pun tes, tidak ada berkas hasil uji |
| Dokumentasi | `README.md` akar 143 bita — salinan template repositori contoh TFLite, tidak menyebut proyek ini |
| Aset | `test.mp4` (85 MB, tracked), `test1.jpg`, tangkapan layar kalibrasi, `b64.txt` di akar |
| Paket/instalasi | tidak ada `setup.py`/`package.xml`; hanya venv di akar |

## 2. Peta silsilah (bukti: ukuran berkas + MD5 + pembacaan)

```
TFLite_detection_*.py  (+ Train_TFLite*.ipynb, Sample_TFLite_model/, Android/, doc/, examples/, util_scripts/)
        │  pipeline MobileNet-SSD lama, digantikan pendekatan warna
        ▼
selection_object_field.py … selection_object_field27.py   (28 varian)
        │  setiap varian = iterasi berikutnya dari satu skrip monolitik;
        │  v27 = 2728 baris, berisi SEMUA tanggung jawab sekaligus:
        │  kamera+V4L2/picamera2, HSV, ROI, deteksi, tumpukan, prioritas,
        │  jarak, servo, HUD, trackbar kalibrasi, penyimpanan config
        ▼
detection_object*.py · detection_{jarak,space}.py · deteksi_warna_bentuk_{baru,new}.py
        │  cabang paralel/eksperimen di sekitar v27 (berbagi blok kode yang sama)
        ▼
seleksi_objek_lapangan_baru.py · deteksi_objek_lap.py  (turunan berbasis lapangan)
```

Duplikasi terbukti: 28 berkas `selection_object_field*.py` berisi blok fungsi yang sama
berulang (mis. `detect_objects_on_yellow_field`, `assign_pickup_priority_order`) dengan
perbedaan tuning kecil; enam berkas di `older_pipeline/` memuat salinan blok yang sama.

## 3. Masalah yang ditemukan

1. **Tidak ada batas modul**: akuisisi kamera, algoritma, UI, dan persistensi config dalam
   satu berkas 2728 baris; algoritma tidak dapat diuji tanpa GUI/kamera.
2. **Tanpa paket/instalasi**: tidak bisa `import vision_swerve`, tidak ada entry point,
   tidak ada dependensi terdeklarasi.
3. **Konfigurasi terpencar & terduplikasi**: JSON di dua lokasi (identik, MD5
   `95dfa9b8…`), ribuan angka HSV/ambang di dalam kode.
4. **Tanpa pengujian**: tidak ada jaring pengaman untuk refactor — risiko terbesar.
5. **Tanpa integrasi ROS 2**: tidak ada node, topik, QoS, parameter, atau launch; tidak ada
   kesepakatan kerangka koordinat.
6. **Kebersihan repositori**: 46 berkas eksperimen di akar, tanpa `.gitignore`, 85 MB video
   ikut terlacak, dua venv, berkas b64/screenshot sebagai sampah kerja.
7. **State global & efek samping**: `_GLOBAL_STACK_STABILIZER` dan penulisan config saat
   program keluar; sulit diuji paralel.
8. **Tidak ada penanganan kesalahan/janji**: kamera putus = crash/kosong tanpa laporan status;
   tidak ada reconnect, tidak ada status kesehatan.
9. **Tidak ada tipe/dokumentasi mesin**: tanpa type hints, tanpa docstring pada fungsi kunci
   (sebagian sudah ada dalam bahasa Indonesia).

## 4. Komponen yang hilang

Tes otomatis · struktur paket (ament) · node ROS 2 + QoS + parameter + launch ·
dokumentasi kalibrasi & konvensi koordinat · penanganan kamera putus + status ·
entry point mode mandiri yang terpisah dari algoritma · `.gitignore` · lisensi tetap
(Apache-2.0 sudah ada di akar).

## 5. Lingkungan kerja (fakta terukur)

| Komponen | Status |
|---|---|
| Python | 3.14.9 (venv `.venv`) |
| numpy / OpenCV | 2.5.5 / 5.1.0 |
| ROS 2 (`/opt/ros`, `rclpy`, `vision_msgs`) | **tidak terpasang** |
| `picamera2` | **tidak terpasang** (jalur picamera2 tidak dapat diuji di sini) |
| Kamera V4L2 | tidak tersedia di lingkungan ini |

Konsekuensi: verifikasi berhenti pada batas perangkat/ROS; semuanya dilaporkan sebagai
belum diuji di README, bukan diklaim lulus.

## 6. Target arsitektur dan rencana migrasi

Rencana yang dieksekusi (lihat hasil akhir di [`ARCHITECTURE.md`](ARCHITECTURE.md)):

1. **Golden master dulu, refactor kemudian.** Bekukan keluaran v27 pada rangkaian frame
   simulasi (`test/data/golden_detections.json`) sebelum memindahkan kode, agar paritas
   perilaku dapat dibuktikan mesin.
2. Ekstraksi mekanis v27 → modul berlapis di `vision_swerve/` (kamera, segmen, deteksi,
   tumpukan, geometri, prioritas, jarak, transformasi, pipeline, UI, visualisasi,
   standalone) **tanpa mengubah algoritma**.
3. `pipeline.VisionPipeline` sebagai satu-satunya jalur pemrosesan, dipakai bersama mode
   mandiri dan node ROS 2 (tidak ada logika yang disalin dua kali).
4. Node ROS 2 tipis di atas pipeline: parameter, QoS, publikasi, status, reconnect.
5. Berkas paket ament (`package.xml`, `setup.py`, `setup.cfg`, `resource/`, `launch/`,
   YAML) + deklarasi dependensi.
6. Pindahkan eksperimen ke `legacy/` (tanpa menghapus), tulis `.gitignore`, bersihkan akar.
7. Dokumentasi: README, ARCHITECTURE, CALIBRATION, dan catatan `legacy/`.

Prinsip yang dipegang: jangan menulis ulang algoritma yang bekerja; jangan mengarang
kemampuan perangkat keras; jangan menerbitkan koordinat yang tidak dapat dihitung.

## 7. Hasil eksekusi

| Aksi | Jumlah | Bukti |
|---|---|---|
| Dibuat (paket) | 18 modul `vision_swerve/*.py` (4048 baris) | `wc -l`, tes impor |
| Dibuat (paket ROS 2) | `package.xml`, `setup.py`, `setup.cfg`, `requirements.txt`, `resource/vision_swerve`, `config/vision_params.yaml` (46 parameter), `launch/vision.launch.py` | validasi XML/AST/YAML |
| Dibuat (tes) | 9 modul unittest + `test/tools/make_golden.py` + data golden | 54 tes `OK` |
| Dibuat (dokumentasi) | `README.md`, `docs/ARCHITECTURE.md`, `docs/CALIBRATION.md`, `docs/AUDIT.md`, `legacy/README.md` | berkas ini |
| Dipindahkan | 30 berkas `legacy/field_selection/`, 8 `legacy/older_pipeline/`, 14 entri `legacy/tflite/`, 5 aset `legacy/assets/` | `git status` (37 rename terdeteksi) |
| Dihapus | tidak ada kode; hanya `config_lapangan_noir.json` duplikat (byte-identik) dan `__pycache__/` | MD5 sama, salinan arsip disimpan |
| Belum dikerjakan | kalibrasi pada rig, build/run ROS 2, uji perangkat keras | dinyatakan belum diuji |

## 8. Risiko yang tersisa

- **Paritas vs perbaikan**: logika warisan (termasuk peringatan `~bool` Python 3.16) sengaja
  tidak diubah agar golden-master tetap sah; perbaikan perilaku harus dilakukan sebagai
  perubahan terpisah dengan golden baru.
- **Ambang warisan**: `geometry.py`/`priority.py` hasil tuning lapangan asal; lapangan lain
  perlu penyesuaian.
- **Berkas arsip `TFLite_detection_*.py`** sebelumnya dalam keadaan termodifikasi;
  perpindahannya mempertahankan perubahan itu (terekam sebagai rename di git).
