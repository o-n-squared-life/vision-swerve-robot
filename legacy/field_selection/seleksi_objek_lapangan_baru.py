import cv2
import numpy as np
import threading
import time
import json
import os
import math
from collections import OrderedDict

# ==========================================
# 1. KONFIGURASI & PEMUAT JSON
# ==========================================
CONFIG_FILE = "system_config.json"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIN_AREA = 600
MIN_CONFIDENCE = 55.0

def load_system_config(filepath=CONFIG_FILE):
    # Urutan titik: [Kiri Bawah, Kiri Atas, Kanan Atas, Kanan Bawah]
    default_cfg = {
        "field_polygon": [[35, 479], [110, 95], [530, 90], [610, 479]],
        "hsv": {
            "MERAH_1": {"lower": [0, 120, 70], "upper": [10, 255, 255]},
            "MERAH_2": {"lower": [170, 120, 70], "upper": [180, 255, 255]},
            "BIRU":    {"lower": [100, 130, 60], "upper": [130, 255, 255]}
        }
    }
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
            if "field_polygon" in data:
                default_cfg["field_polygon"] = data["field_polygon"]
            if "hsv" in data:
                default_cfg["hsv"].update(data["hsv"])
        print(f"[INFO] Konfigurasi berhasil dimuat dari {filepath}")
    else:
        print(f"[PERINGATAN] {filepath} tidak ditemukan, menggunakan nilai default.")

    field_poly = np.array(default_cfg["field_polygon"], dtype=np.int32)
    hsv_cfg = default_cfg["hsv"]
    return (
        field_poly,
        np.array(hsv_cfg["MERAH_1"]["lower"]),
        np.array(hsv_cfg["MERAH_1"]["upper"]),
        np.array(hsv_cfg["MERAH_2"]["lower"]),
        np.array(hsv_cfg["MERAH_2"]["upper"]),
        np.array(hsv_cfg["BIRU"]["lower"]),
        np.array(hsv_cfg["BIRU"]["upper"]),
    )

# ==========================================
# 2. KELAS KAMERA MULTITHREAD (ANTI-LAG)
# ==========================================
class ThreadedCamera:
    def __init__(self, src=0, width=640, height=480):
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.stopped = True
        self.cap.release()

# ==========================================
# 3. PELACAK ID OBJEK (COLOR CENTROID TRACKER)
# ==========================================
class ColorCentroidTracker:
    def __init__(self, max_disappeared=15, max_distance=85):
        self.next_object_id = 1
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, det):
        self.objects[self.next_object_id] = det
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, detections):
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return {}

        if len(self.objects) == 0:
            for det in detections:
                self.register(det)
            return self.objects

        object_ids = list(self.objects.keys())
        used_rows = set()
        used_cols = set()

        pairs = []
        for row, obj_id in enumerate(object_ids):
            prev_det = self.objects[obj_id]
            for col, curr_det in enumerate(detections):
                if prev_det["color"] != curr_det["color"]:
                    continue
                dist = math.hypot(
                    prev_det["centroid"][0] - curr_det["centroid"][0],
                    prev_det["centroid"][1] - curr_det["centroid"][1]
                )
                if dist <= self.max_distance:
                    pairs.append((dist, row, col))

        pairs.sort(key=lambda x: x[0])

        for dist, row, col in pairs:
            if row in used_rows or col in used_cols:
                continue
            obj_id = object_ids[row]
            self.objects[obj_id] = detections[col]
            self.disappeared[obj_id] = 0
            used_rows.add(row)
            used_cols.add(col)

        for row, obj_id in enumerate(object_ids):
            if row not in used_rows:
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(object_id)

        for col, det in enumerate(detections):
            if col not in used_cols:
                self.register(det)

        return {
            obj_id: data for obj_id, data in self.objects.items()
            if self.disappeared[obj_id] == 0
        }

# ==========================================
# 4. FUNGSI KEYAKINAN & PANEL PENGHITUNG (HUD)
# ==========================================
def calculate_confidence(contour_area, w, h):
    bbox_area = float(w * h)
    if bbox_area == 0:
        return 0.0

    rectangularity = min(contour_area / bbox_area, 1.0)
    aspect_ratio = float(w) / float(h)
    ratio_diff = abs(1.0 - aspect_ratio)
    shape_score = max(0.0, 1.0 - (ratio_diff / 0.65))

    confidence = ((0.65 * rectangularity) + (0.35 * shape_score)) * 100.0
    return round(confidence, 1)

def draw_hud_counter(frame, target_red, target_blue, non_target_total, fps):
    roi = frame[10:105, 10:290]
    dark_rect = np.full(roi.shape, (20, 20, 20), dtype=np.uint8)
    cv2.addWeighted(dark_rect, 0.72, roi, 0.28, 0, roi)
    cv2.rectangle(frame, (10, 10), (290, 105), (180, 180, 180), 1)

    total_target = target_red + target_blue
    cv2.putText(frame, f"TARGET (Dalam)      : {total_target}  [M:{target_red} | B:{target_blue}]",
                (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 2)
    cv2.putText(frame, f"BUKAN TARGET (Luar) : {non_target_total}",
                (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 80, 255), 2)
    cv2.putText(frame, f"Total: {total_target + non_target_total} | FPS: {int(fps)}",
                (18, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

# ==========================================
# 5. LOOP UTAMA PEMROSESAN CITRA
# ==========================================
def main():
    (FIELD_POLYGON, LOWER_RED_1, UPPER_RED_1,
     LOWER_RED_2, UPPER_RED_2, LOWER_BLUE, UPPER_BLUE) = load_system_config()

    cam = ThreadedCamera(src=0, width=FRAME_WIDTH, height=FRAME_HEIGHT).start()
    time.sleep(1.0)

    kernel = np.ones((5, 5), np.uint8)
    tracker = ColorCentroidTracker(max_disappeared=15, max_distance=85)
    prev_time = time.time()

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                continue

            # isClosed=False menggambar 3 garis (kiri, atas, kanan) tanpa garis bawah
            cv2.polylines(frame, [FIELD_POLYGON], isClosed=False, color=(0, 255, 255), thickness=2)

            blurred = cv2.GaussianBlur(frame, (5, 5), 0)
            hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

            mask_red1 = cv2.inRange(hsv, LOWER_RED_1, UPPER_RED_1)
            mask_red2 = cv2.inRange(hsv, LOWER_RED_2, UPPER_RED_2)
            mask_red = cv2.bitwise_or(mask_red1, mask_red2)
            mask_blue = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)

            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
            mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
            mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)

            current_detections = []

            for color_name, mask in [("MERAH", mask_red), ("BIRU", mask_blue)]:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < MIN_AREA:
                        continue

                    x, y, w, h = cv2.boundingRect(cnt)
                    conf = calculate_confidence(area, w, h)
                    if conf < MIN_CONFIDENCE:
                        continue

                    centroid = (int(x + w / 2), int(y + h / 2))
                    bottom_center = (int(x + w / 2), int(y + h))
                    is_inside = cv2.pointPolygonTest(FIELD_POLYGON, bottom_center, False) >= 0

                    current_detections.append({
                        "bbox": (x, y, w, h),
                        "centroid": centroid,
                        "bottom_center": bottom_center,
                        "color": color_name,
                        "conf": conf,
                        "is_inside": is_inside
                    })

            tracked_objects = tracker.update(current_detections)

            target_red_count = 0
            target_blue_count = 0
            non_target_count = 0

            for obj_id, det in tracked_objects.items():
                x, y, w, h = det["bbox"]
                bottom_center = det["bottom_center"]
                color_name = det["color"]
                conf = det["conf"]
                is_inside = det["is_inside"]

                if is_inside:
                    status_text = "TARGET"
                    box_color = (0, 255, 0)
                    if color_name == "MERAH":
                        target_red_count += 1
                    else:
                        target_blue_count += 1
                else:
                    status_text = "BUKAN TARGET"
                    box_color = (0, 0, 255)
                    non_target_count += 1

                cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
                cv2.circle(frame, bottom_center, 5, (255, 255, 0), -1)

                label = f"ID#{obj_id} [{status_text}] {color_name} ({conf}%)"
                cv2.putText(frame, label, (max(x - 15, 5), max(y - 8, 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.43, box_color, 2)

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-5)
            prev_time = curr_time

            draw_hud_counter(frame, target_red_count, target_blue_count, non_target_count, fps)

            cv2.imshow("Deteksi Objek Lapangan", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cam.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
