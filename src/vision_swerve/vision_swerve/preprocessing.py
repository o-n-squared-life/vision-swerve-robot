"""Operasi citra murni: rentang hue dengan pembungkusan, pembersihan masker berjangkar lantai."""

from __future__ import annotations

import cv2
import numpy as np


def _inrange_hue_with_wrap(
    hsv_img: np.ndarray, h_center: int, h_width: int, s_min: int, v_min: int
) -> np.ndarray:
    h_low = h_center - h_width
    h_high = h_center + h_width

    if h_low < 0:
        m1 = cv2.inRange(hsv_img, (0, s_min, v_min), (max(0, h_high), 255, 255))
        m2 = cv2.inRange(hsv_img, (180 + h_low, s_min, v_min), (179, 255, 255))
        return cv2.bitwise_or(m1, m2)
    elif h_high > 179:
        m1 = cv2.inRange(hsv_img, (min(179, h_low), s_min, v_min), (179, 255, 255))
        m2 = cv2.inRange(hsv_img, (0, s_min, v_min), (h_high - 180, 255, 255))
        return cv2.bitwise_or(m1, m2)
    else:
        return cv2.inRange(hsv_img, (h_low, s_min, v_min), (h_high, 255, 255))

def _ground_anchored_box_cleanup(mask: np.ndarray, min_area_scaled: float) -> np.ndarray:
    out_mask = mask.copy()
    cnts, _ = cv2.findContours(out_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) >= min_area_scaled:
            x, y, w, h = cv2.boundingRect(c)
            roi_m = out_mask[y:y + h, x:x + w]
            has_bottom = np.any(roi_m[int(h * 0.68):, :] > 0, axis=0)
            col_counts = np.count_nonzero(roi_m, axis=0)
            valid_cols = has_bottom & (col_counts >= 0.35 * h)
            if np.any(valid_cols):
                roi_m[:, ~valid_cols] = 0
                main_w = np.count_nonzero(valid_cols)
                row_counts = np.count_nonzero(roi_m, axis=1)
                roi_m[row_counts < 0.32 * main_w, :] = 0
    return out_mask

