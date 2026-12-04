import threading
import time
from ai_edge_litert.interpreter import Interpreter
import cv2
import numpy as np
from picamera2 import Picamera2


def nothing(x):
    pass


# 1. Muat Model TFLite (SSD MobileNet COCO)
interpreter = Interpreter(
    model_path="Sample_TFLite_model/detect.tflite",
    num_threads=2,
)
interpreter.allocate_tensors()
in_det = interpreter.get_input_details()
out_det = interpreter.get_output_details()
h_tf, w_tf = in_det[0]["shape"][1], in_det[0]["shape"][2]

with open("Sample_TFLite_model/labelmap.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]
if labels[0] == "???":
    del labels[0]


# 2. Fungsi Inisialisasi Kamera Raspi NoIR v2 (dikunci 15 FPS agar stabil & anti-freeze)
def start_camera():
    cam = Picamera2()
    cfg = cam.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"},
        buffer_count=4,
        queue=False,
        controls={"FrameDurationLimits": (66666, 66666)},
    )
    cam.configure(cfg)
    cam.start()
    return cam


picam2 = start_camera()


# Worker Thread Kamera (Mencegah capture_array() menggantung/freeze saat timeout)
class CameraStream:
    def __init__(self, cam):
        self.cam = cam
        self.frame = None
        self.last_ok = time.time()
        self.lock = threading.Lock()
        self.running = True
        self.restarting = False
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while self.running:
            if self.restarting:
                time.sleep(0.1)
                continue
            try:
                arr = self.cam.capture_array()
                if arr is not None:
                    with self.lock:
                        self.frame = arr
                        self.last_ok = time.time()
            except Exception:
                time.sleep(0.05)

    def read(self):
        if not self.restarting and (time.time() - self.last_ok > 2.5):
            threading.Thread(target=self._restart_cam, daemon=True).start()
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def _restart_cam(self):
        if self.restarting:
            return
        self.restarting = True
        print("Kamera timeout, me-restart kamera otomatis...")
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass
        time.sleep(1.0)
        try:
            self.cam = start_camera()
            self.last_ok = time.time()
        except Exception:
            pass
        self.restarting = False

    def stop(self):
        self.running = False
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


# Worker Thread TFLite (Menjalankan TFLite di latar belakang agar layar tidak macet-macet)
class TFLiteWorker:
    def __init__(self):
        self.lock = threading.Lock()
        self.roi_input = None
        self.roi_coords = (0, 0, 1, 1)
        self.detections = []
        self.busy = False
        self.running = True
        self.event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, roi_bgr, rx1, ry1, roiW, roiH):
        if self.busy:
            return
        self.busy = True
        self.roi_input = roi_bgr.copy()
        self.roi_coords = (rx1, ry1, roiW, roiH)
        self.event.set()

    def _loop(self):
        while self.running:
            self.event.wait(timeout=0.5)
            self.event.clear()
            if not self.running or self.roi_input is None:
                self.busy = False
                continue

            try:
                rx1, ry1, roiW, roiH = self.roi_coords
                rgb_roi = cv2.cvtColor(self.roi_input, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb_roi, (w_tf, h_tf))
                interpreter.set_tensor(
                    in_det[0]["index"], np.expand_dims(resized, axis=0)
                )
                interpreter.invoke()

                boxes = interpreter.get_tensor(out_det[0]["index"])[0]
                classes = interpreter.get_tensor(out_det[1]["index"])[0]
                scores = interpreter.get_tensor(out_det[2]["index"])[0]

                found = []
                for i in range(len(scores)):
                    score = scores[i]
                    obj_name = labels[int(classes[i])]
                    if (
                        obj_name in ["bottle", "cup", "vase", "wine glass"]
                        and score >= 0.32
                    ):
                        ymin = int(max(1, boxes[i][0] * roiH)) + ry1
                        xmin = int(max(1, boxes[i][1] * roiW)) + rx1
                        ymax = int(min(roiH, boxes[i][2] * roiH)) + ry1
                        xmax = int(min(roiW, boxes[i][3] * roiW)) + rx1
                        conf = int(min(98, max(70, score * 100 + 15)))
                        found.append((xmin, ymin, xmax - xmin, ymax - ymin, conf))

                with self.lock:
                    self.detections = found
            except Exception:
                pass
            finally:
                self.busy = False

    def get_detections(self):
        with self.lock:
            return list(self.detections)

    def stop(self):
        self.running = False
        self.event.set()


cam_stream = CameraStream(picam2)
tflite_worker = TFLiteWorker()

# 3. Jendela Pengaturan HSV & ROI
cv2.namedWindow("Pengaturan", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Pengaturan", 420, 440)

cv2.createTrackbar("Biru H Min", "Pengaturan", 95, 179, nothing)
cv2.createTrackbar("Biru H Max", "Pengaturan", 132, 179, nothing)
cv2.createTrackbar("Biru S Min", "Pengaturan", 65, 255, nothing)

cv2.createTrackbar("Merah H1 Max", "Pengaturan", 15, 35, nothing)
cv2.createTrackbar("Merah H2 Min", "Pengaturan", 145, 179, nothing)
cv2.createTrackbar("Merah S Min", "Pengaturan", 72, 255, nothing)

cv2.createTrackbar("V Min (Cahaya)", "Pengaturan", 45, 255, nothing)
cv2.createTrackbar("Ukuran ROI", "Pengaturan", 260, 420, nothing)
cv2.createTrackbar("Luas Objek Min", "Pengaturan", 2000, 20000, nothing)
cv2.createTrackbar("Kemiripan Kotak %", "Pengaturan", 70, 95, nothing)

prev_time = time.time()
frame_count = 0
tflite_bottles = []
kernel = np.ones((5, 5), np.uint8)

while True:
    # Ambil frame terbaru dari thread kamera (Anti-Freeze)
    frame = cam_stream.read()
    if frame is None:
        if (cv2.waitKey(10) & 0xFF) == ord("q"):
            break
        continue

    imH, imW, _ = frame.shape
    frame_count += 1

    # Hitung Koordinat Kotak ROI Persegi (1:1) di Tengah Layar
    roi_size = max(150, cv2.getTrackbarPos("Ukuran ROI", "Pengaturan"))
    cx, cy = imW // 2, imH // 2
    rx1 = max(0, cx - roi_size // 2)
    ry1 = max(0, cy - roi_size // 2)
    rx2 = min(imW, cx + roi_size // 2)
    ry2 = min(imH, cy + roi_size // 2)

    # Potong gambar HANYA di dalam Kotak ROI
    roi_frame = frame[ry1:ry2, rx1:rx2]
    roiH, roiW, _ = roi_frame.shape
    roi_area = float(roiW * roiH)

    # Gelapkan area di luar ROI menggunakan uint8 (tanpa membebani CPU dengan float64)
    output = frame >> 1
    output[ry1:ry2, rx1:rx2] = roi_frame

    # Gambar Bingkai Kotak ROI di Tengah Layar
    cv2.rectangle(output, (rx1, ry1), (rx2, ry2), (255, 255, 0), 2)
    cv2.putText(
        output,
        "AREA ROI (Bentuk Kotak 1:1) - Paskan Objek di Sini",
        (max(10, rx1 - 30), max(20, ry1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 0),
        2,
    )

    blurred_roi = cv2.GaussianBlur(roi_frame, (7, 7), 0)
    hsv_roi = cv2.cvtColor(blurred_roi, cv2.COLOR_BGR2HSV)

    # Baca nilai HSV di titik tengah (+)
    rcx, rcy = roiW // 2, roiH // 2
    center_patch = hsv_roi[rcy - 5 : rcy + 5, rcx - 5 : rcx + 5]
    h_val = int(np.median(center_patch[:, :, 0]))
    s_val = int(np.median(center_patch[:, :, 1]))
    v_val = int(np.median(center_patch[:, :, 2]))

    # TAHAP 1: Jalankan TFLite di dalam ROI untuk deteksi Botol Bening / Kaleng (Non-Blocking)
    if frame_count % 3 == 0:
        tflite_worker.submit(roi_frame, rx1, ry1, roiW, roiH)
    tflite_bottles = tflite_worker.get_detections()

    # TAHAP 2: Ambil nilai Trackbar HSV
    b_h_min = cv2.getTrackbarPos("Biru H Min", "Pengaturan")
    b_h_max = cv2.getTrackbarPos("Biru H Max", "Pengaturan")
    b_s_min = cv2.getTrackbarPos("Biru S Min", "Pengaturan")

    r_h1_max = cv2.getTrackbarPos("Merah H1 Max", "Pengaturan")
    r_h2_min = cv2.getTrackbarPos("Merah H2 Min", "Pengaturan")
    r_s_min = cv2.getTrackbarPos("Merah S Min", "Pengaturan")

    v_min = cv2.getTrackbarPos("V Min (Cahaya)", "Pengaturan")
    min_area = cv2.getTrackbarPos("Luas Objek Min", "Pengaturan")
    extent_min = cv2.getTrackbarPos("Kemiripan Kotak %", "Pengaturan") / 100.0

    # Masking Biru & Merah di dalam ROI
    mask_blue = cv2.inRange(
        hsv_roi,
        np.array([b_h_min, b_s_min, v_min]),
        np.array([b_h_max, 255, 250]),
    )
    mask_red = cv2.bitwise_or(
        cv2.inRange(
            hsv_roi, np.array([0, r_s_min, v_min]), np.array([r_h1_max, 255, 250])
        ),
        cv2.inRange(
            hsv_roi,
            np.array([r_h2_min, r_s_min, v_min]),
            np.array([179, 255, 250]),
        ),
    )
    mask_red = cv2.bitwise_and(mask_red, cv2.bitwise_not(mask_blue))

    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel, iterations=2)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel, iterations=2)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)

    kept_boxes = []

    # TAHAP 3: Evaluasi Warna & Kemiripan Bentuk dengan Kotak ROI
    def evaluasi_kontur_roi(mask, nama_warna):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x_lokal, y_lokal, w, h = cv2.boundingRect(cnt)
            x, y = x_lokal + rx1, y_lokal + ry1

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / max(hull_area, 1)

            # Rasio panjang:lebar objek (Kotak ROI memiliki rasio 1.0)
            aspect_ratio = float(w) / max(h, 1)
            # Kepadatan objek mengisi kotak pembatasnya (Kotak sempurna = 1.0)
            extent = float(area) / max(w * h, 1)
            # Proporsi ukuran objek terhadap ukuran ROI (minimal mengisi 15% area ROI agar sesuai ukuran ROI)
            roi_fill = float(w * h) / roi_area

            peri = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, 0.04 * peri, True)
            sudut = len(approx)

            # KONDISI 1: Berwarna Biru/Merah DAN Bentuknya Kotak Sesuai Bentuk/Ukuran ROI
            is_kotak_sesuai_roi = (
                (4 <= sudut <= 6)
                and (0.72 <= aspect_ratio <= 1.38)
                and (extent >= extent_min)
                and (solidity >= 0.80)
                and (0.15 <= roi_fill <= 0.98)
            )

            if is_kotak_sesuai_roi:
                # Hitung persentase kemiripan bentuk kotak terhadap ROI
                ratio_similarity = 1.0 - min(abs(1.0 - aspect_ratio), 0.5)
                conf = int(
                    min(99, max(78, (extent * 0.65 + ratio_similarity * 0.35) * 100))
                )
                label = f"Kotak {nama_warna} - IYA ({conf}%)"
                color = (0, 255, 0)  # Hijau (Objek Target)
            else:
                # KONDISI 2: Berwarna Biru/Merah TAPI bentuknya BUKAN kotak / tidak sesuai ROI
                ketidakmiripan = 1.0 - (
                    extent * 0.5 + (1.0 - min(abs(1.0 - aspect_ratio), 0.8)) * 0.5
                )
                conf = int(min(96, max(70, (0.55 + ketidakmiripan * 0.4) * 100)))
                label = f"Bukan Target - TIDAK ({conf}%)"
                color = (0, 165, 255)  # Oranye (Bukan Target)

            kept_boxes.append((x, y, w, h))
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(
                output, (x, max(0, y - 24)), (x + len(label) * 9, y), color, -1
            )
            cv2.putText(
                output,
                label,
                (x + 4, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 0, 0),
                2,
            )

    evaluasi_kontur_roi(mask_blue, "Biru")
    evaluasi_kontur_roi(mask_red, "Merah")

    # TAHAP 4: Tampilkan hasil deteksi Botol Bening / Kaleng Non-Merah/Biru dari TFLite di dalam ROI
    for bx, by, bw, bh, bconf in tflite_bottles:
        sudah_ada = any(
            max(0, min(bx + bw, kx + kw) - max(bx, kx))
            * max(0, min(by + bh, ky + kh) - max(by, ky))
            > 0.25 * bw * bh
            for kx, ky, kw, kh in kept_boxes
        )
        if not sudah_ada:
            label = f"Botol/Kaleng - TIDAK ({bconf}%)"
            color = (0, 0, 255)  # Merah (Bukan Target)
            cv2.rectangle(output, (bx, by), (bx + bw, by + bh), color, 2)
            cv2.rectangle(
                output, (bx, max(0, by - 24)), (bx + len(label) * 9, by), color, -1
            )
            cv2.putText(
                output,
                label,
                (bx + 4, max(16, by - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                2,
            )

    # Mini-Preview Mask Biru & Mask Merah dari area ROI
    mb_small = cv2.cvtColor(cv2.resize(mask_blue, (90, 90)), cv2.COLOR_GRAY2BGR)
    mr_small = cv2.cvtColor(cv2.resize(mask_red, (90, 90)), cv2.COLOR_GRAY2BGR)
    cv2.putText(
        mb_small,
        "Mask Biru",
        (5, 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 200, 0),
        1,
    )
    cv2.putText(
        mr_small,
        "Mask Merah",
        (5, 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (0, 100, 255),
        1,
    )
    output[35:125, imW - 190 : imW - 100] = mb_small
    output[35:125, imW - 95 : imW - 5] = mr_small

    cv2.drawMarker(output, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    curr_time = time.time()
    fps = 1.0 / max(curr_time - prev_time, 0.0001)
    prev_time = curr_time

    cv2.putText(
        output,
        f"FPS:{fps:.1f} | HSV(+):[{h_val},{s_val},{v_val}] | b=Biru m=Merah",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 0),
        2,
    )

    cv2.imshow("Deteksi Warna dan Bentuk", output)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("b"):
        cv2.setTrackbarPos("Biru H Min", "Pengaturan", max(0, h_val - 15))
        cv2.setTrackbarPos("Biru H Max", "Pengaturan", min(179, h_val + 15))
        cv2.setTrackbarPos("Biru S Min", "Pengaturan", max(50, s_val - 25))
    elif key == ord("m"):
        cv2.setTrackbarPos("Merah H2 Min", "Pengaturan", max(135, h_val - 15))
        cv2.setTrackbarPos("Merah S Min", "Pengaturan", max(60, s_val - 25))

tflite_worker.stop()
cam_stream.stop()
cv2.destroyAllWindows()
