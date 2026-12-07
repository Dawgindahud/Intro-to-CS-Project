"""Glue code: runs every module on one frame.  Owner: Long.

Data flow:  frame -> vehicles (Anh Khoi) -> car crop -> color (Bao Anh)
                                                     -> plate crop (Tuan Minh) -> text + province (Qanh)
Results are cached per track_id so each vehicle is only processed until its plate is read.
"""
from src import config
from src.attributes import classify_brand, classify_color
from src.ocr import PlateReader, is_valid_plate
from src.plate_detector import PlateDetector
from src.region import plate_to_province
from src.vehicle_detector import VehicleDetector


class Pipeline:
    def __init__(self, gpu: bool = False):
        self.vehicle_detector = VehicleDetector()
        self.plate_detector = PlateDetector()
        self.plate_reader = PlateReader(gpu=gpu)
        self.cache = {}  # track_id -> {"color", "brand", "plate", "province", "tries"}

    def process(self, frame):
        """Returns a list of (vehicle, info) pairs for this frame."""
        results = []
        for v in self.detect(frame):
            info = self.cache.setdefault(v["track_id"], {"tries": 0})
            if info.get("plate") is None and info["tries"] < config.MIN_PLATE_TRIES:
                self._analyse(frame, v, info)
            results.append((v, info))
        return results

    def detect(self, frame):
        return self.vehicle_detector.detect_and_track(frame)

    def _analyse(self, frame, vehicle, info):
        x1, y1, x2, y2 = vehicle["box"]
        car_crop = frame[y1:y2, x1:x2]
        info["tries"] += 1
        if "color" not in info:
            info["color"] = classify_color(car_crop)
            info["brand"] = classify_brand(car_crop)

        found = self.plate_detector.detect_plate(car_crop)
        if found is None:
            return
        text = self.plate_reader.read_plate(found[0])
        if is_valid_plate(text):
            info["plate"] = text
            info["province"] = plate_to_province(text)
