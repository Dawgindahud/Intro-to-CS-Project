"""Vehicle color (and brand, stretch goal).  Owner: Bao Anh.

Contract:
    classify_color(car_crop) -> str      e.g. "red", "white", "unknown"
    classify_brand(car_crop) -> str|None (stretch goal; None until a model exists)

Color uses a simple HSV rule on the middle of the car (no training needed).
TODO (Bao Anh): tune the thresholds on ~30 real crops from our videos.
"""
import cv2
import numpy as np


def classify_color(car_crop) -> str:
    if car_crop is None or car_crop.size == 0:
        return "unknown"
    h, w = car_crop.shape[:2]
    # Middle region: avoids road, windows and wheels as much as possible.
    region = car_crop[int(h * 0.25):int(h * 0.75), int(w * 0.2):int(w * 0.8)]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, sat, val = np.median(hsv[:, 0]), np.median(hsv[:, 1]), np.median(hsv[:, 2])

    if val < 50:
        return "black"
    if sat < 40:
        return "white" if val > 180 else "silver/gray"
    # OpenCV hue range is 0-179
    if hue < 10 or hue >= 165:
        return "red"
    if hue < 22:
        return "orange"
    if hue < 35:
        return "yellow"
    if hue < 85:
        return "green"
    if hue < 130:
        return "blue"
    return "purple"


def classify_brand(car_crop):
    return None  # stretch goal


if __name__ == "__main__":
    import sys
    print(classify_color(cv2.imread(sys.argv[1])))
