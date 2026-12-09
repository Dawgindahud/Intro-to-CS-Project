"""Glue code: runs every module on one frame.  Owner: Long.

Data flow:  frame -> vehicles (Anh Khoi) -> car crop -> color (Bao Anh)
                                                     -> plate crop (Tuan Minh) -> text + province (Qanh)
Results are cached per track_id so each vehicle is only processed until its plate is read.
If a VehicleLog is given, every confirmed vehicle also gets a CSV row and a crop image
(src/vehicle_log.py), and its color / brand / plate / province are written into that row.
"""
from src import config
from src.attributes import classify_brand, classify_color
from src.ocr import PlateReader, is_valid_plate
from src.plate_detector import PlateDetector
from src.region import plate_to_province
from src.vehicle_detector import VehicleDetector

LOG_FIELDS = ("color", "brand", "plate", "province")


class Pipeline:
    def __init__(self, gpu: bool = False, log=None):
        self.vehicle_detector = VehicleDetector()
        self.plate_detector = PlateDetector()
        self.plate_reader = PlateReader(gpu=gpu)
        self.cache = {}  # track_id -> {"color", "brand", "plate", "province", "tries"}
        self.log = log   # optional VehicleLog

    def process(self, frame, frame_no: int = 0, time_sec: float = 0.0):
        """Returns a list of (vehicle, info) pairs for this frame."""
        vehicles = self.detect(frame)
        if self.log is not None:
            self.log.update(vehicles, frame, frame_no, time_sec)
        results = []
        for v in vehicles:
            info = self.cache.setdefault(v["track_id"], {"tries": 0})
            if info.get("plate") is None and info["tries"] < config.MAX_PLATE_TRIES:
                self._analyse(frame, v, info)
            if self.log is not None:
                self._write_log(v["track_id"], info)
            results.append((v, info))
        return results

    def _write_log(self, track_id, info):
        """Copy new results into the vehicle's CSV row (only when something changed)."""
        record = self.log.get(track_id)
        if record is None:   # not confirmed yet (seen in fewer than min_frames frames)
            return
        changed = {k: info[k] for k in LOG_FIELDS if k in info and record.get(k) != info[k]}
        if changed:
            self.log.set(track_id, **changed)

    def detect(self, frame):
        return self.vehicle_detector.detect_and_track(frame)

    def _analyse(self, frame, vehicle, info):
        x1, y1, x2, y2 = vehicle["box"]
        car_crop = frame[y1:y2, x1:x2]
        info["tries"] += 1
        if "color" not in info:
            info["color"] = classify_color(car_crop, vehicle["vehicle_type"])
            info["brand"] = classify_brand(car_crop)

        found = self.plate_detector.detect_plate(car_crop)
        if found is None:
            return
        plate_crop, (px1, py1, px2, py2) = found
        # Remember where the plate sits inside the vehicle box, so it can be drawn every frame.
        info["plate_box_rel"] = (px1 / max(1, x2 - x1), py1 / max(1, y2 - y1),
                                 px2 / max(1, x2 - x1), py2 / max(1, y2 - y1))
        if py2 - py1 < config.MIN_PLATE_HEIGHT:
            return  # too small to read yet; try again when the vehicle is closer
        text = self.plate_reader.read_plate(plate_crop)
        info["plate_raw"] = text
        if is_valid_plate(text):
            info["plate"] = text
            info["province"] = plate_to_province(text)
