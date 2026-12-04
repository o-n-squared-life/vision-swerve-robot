# Arsipt eksperimen (legacy)

Semua berkas di sini **tidak** dipakai oleh paket produksi `src/vision_swerve/`.
Dipindahkan ke sini agar akar repositori hanya berisi jalur produksi, tanpa menghapus
riwayat pengembangan. Isinya tetap utuh dan dapat dijalankan kembali.

| Direktori | Isi | Keterangan |
|---|---|---|
| `field_selection/` | 28 varian `selection_object_field*.py` ($1..$27 + versi awal), `seleksi_objek_lapangan_baru.py`, `deteksi_objek_lap.py` | Leluhur langsung paket ini. `selection_object_field27.py` (2728 baris) adalah rujukan perilaku: paket port dari versi terakhir ini. |
| `older_pipeline/` | `detection_object*.py`, `detection_jarak.py`, `detection_space.py`, `deteksi_warna_bentuk_*.py`, `jarak_ukurobjek.py` | Iterasi pipeline deteksi sebelum / di sekitar v27. |
| `tflite/` | `TFLite_detection_*.py`, `Train_TFLite*.ipynb`, model `Sample_TFLite_model/`, `deploy_guides/`, `doc/`, `examples/`, `util_scripts/`, `Android/`, `get_pi_requirements.sh`, `coco_ssd_*.zip` | Pipeline lama berbasis TensorFlow Lite (MobileNet SSD). Digantikan oleh segmentasi warna + geometri di paket; disimpan sebagai referensi. |
| `assets/` | `test.mp4`, `test1.jpg`, tangkapan layar kalibrasi, `b64.txt` | Materi uji/screenshot. Berkas besar; tidak lagi ada di akar. |

## Berkas konfigurasi di dalam arsip

`field_selection/config_lapangan_noir.json` dan `older_pipeline/config_lapangan_noir.json`
adalah salinan byte-identik (`md5 95dfa9b896d55475d048e988baffeaf7`) dari JSON asli di akar
repositori, yang sekarang menjadi
`src/vision_swerve/vision_swerve/config_lapangan_noir.json` (satu-satunya salinan kanonik).
Skrip arsip mencari berkas itu relatif terhadap direktori skripnya sendiri
(`SCRIPT_DIR = dirname(abspath(__file__))`), sehingga salinannya ditaruh berdampingan.

## Menghidupkan kembali salah satu skrip

```bash
# Skrip arsip mengandalkan numpy + OpenCV dan mencari config di direktori sendiri.
cd legacy/field_selection
python3 selection_object_field27.py     # atau varian lain
```

Skrip-skrip itu tidak diuji lagi dan tidak punya dependensi yang dipasang oleh paket.
Untuk perilaku produksi, jalankan paket (`vision_standalone` / `vision_node`).

## Catatan git

Direktori ini ikut dilacak git kecuali `assets/` (diabaikan lewat `.gitignore`) karena
berisi video besar.
