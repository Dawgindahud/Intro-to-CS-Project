"""Vehicle color (and brand, stretch goal).  Owner: Bao Anh.

Contract:
    classify_color(crop, vehicle_type=None) -> str   e.g. "red", "white", "silver/gray", "unknown"
    classify_brand(crop) -> str|None                 (stretch goal; None until a model exists)

How it works (no training):
  1. Look only at the part of the crop that is mostly vehicle body: the lower-middle of a car
     (below the windows, above the road) or the front/back fairing of a motorbike (below the rider).
  2. Give every pixel a color name from its HSV value.
  3. If a real color (red, blue, ...) covers at least 12% of that area, it wins: road, tyres and
     windows are never colorful, so a colorful patch is almost always the paint.
     Otherwise the most common of black / white / silver-gray wins.

On 30 hand-labelled vehicles from our test video this got 22/30 right; the old rule
(median HSV of the whole middle of the crop) got 12/30. Most remaining errors are white vs silver
and motorbikes where the rider covers the bike.
"""
import cv2
import numpy as np

# Part of the crop to sample: (top, bottom, left, right) as fractions of height / width.
REGIONS = {
    "car": (0.45, 0.85, 0.15, 0.85),
    "bus": (0.45, 0.85, 0.15, 0.85),
    "truck": (0.45, 0.85, 0.15, 0.85),
    "motorbike": (0.35, 0.75, 0.25, 0.75),
}
NEUTRAL = ("black", "white", "silver/gray")

BLACK_V = 70         # value below this = black
WHITE_V = 140        # value above this and saturation below WHITE_S = white (video is grey and dull)
WHITE_S = 45
COLOR_S = 90         # saturation above this (and not too dark) = a real color
COLOR_SHARE = 0.12   # a real color needs at least this share of the sampled area


def _pixel_colors(hsv):
    h, s, v = (hsv[..., i].astype(int) for i in range(3))
    names = np.full(h.shape, "silver/gray", dtype=object)
    names[(v >= WHITE_V) & (s < WHITE_S)] = "white"
    names[v < BLACK_V] = "black"
    colorful = (s >= COLOR_S) & (v >= 60)
    hue = np.select(  # OpenCV hue range is 0-179
        [(h < 10) | (h >= 165), h < 22, h < 35, h < 85, h < 130],
        ["red", "orange", "yellow", "green", "blue"], "purple")
    names[colorful] = hue[colorful]
    return names


def classify_color(crop, vehicle_type: str = None) -> str:
    if crop is None or crop.size == 0:
        return "unknown"
    h, w = crop.shape[:2]
    top, bottom, left, right = REGIONS.get(vehicle_type, REGIONS["car"])
    region = crop[int(h * top):int(h * bottom), int(w * left):int(w * right)]
    if region.size == 0:
        return "unknown"
    region = cv2.GaussianBlur(region, (5, 5), 0)
    names = _pixel_colors(cv2.cvtColor(region, cv2.COLOR_BGR2HSV)).ravel()
    labels, counts = np.unique(names, return_counts=True)
    share = dict(zip(labels, counts / names.size))

    colorful = {k: v for k, v in share.items() if k not in NEUTRAL}
    if colorful and max(colorful.values()) >= COLOR_SHARE:
        return max(colorful, key=colorful.get)
    return max(NEUTRAL, key=lambda k: share.get(k, 0))


def classify_brand(crop):
    return None  # stretch goal


if __name__ == "__main__":
    # python -m src.attributes data/images/car1.jpg [car|motorbike|bus|truck]
    import sys
    print(classify_color(cv2.imread(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None))
