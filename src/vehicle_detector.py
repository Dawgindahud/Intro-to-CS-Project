"""Vehicle detection + tracking.  Owner: Anh Khoi.

Contract:
    VehicleDetector().detect_and_track(frame) -> list[dict]
    each dict: {"track_id": int, "vehicle_type": str, "box": (x1, y1, x2, y2), "conf": float}

Uses our own YOLO11s model (models/vehicle_yolo.pt, classes: motorcycle/car/bus/truck)
fine-tuned on Vietnamese traffic video, with ByteTrack for stable IDs.
Training: see training/ and docs/vehicle_detection.md.
"""
from ultralytics import YOLO

from src import config


class VehicleDetector:
    def __init__(self, model_path: str = config.VEHICLE_MODEL):
        self.model = YOLO(model_path)

    def detect_and_track(self, frame):
        results = self.model.track(
            frame,
            persist=True,                      # keep track IDs between frames
            tracker=config.TRACKER,
            classes=list(config.VEHICLE_CLASSES),
            conf=config.VEHICLE_CONF,
            imgsz=config.VEHICLE_IMGSZ,
            verbose=False,
        )[0]
        vehicles = []
        if results.boxes is None or results.boxes.id is None:
            return vehicles
        for box, cls, conf, tid in zip(
            results.boxes.xyxy.tolist(),
            results.boxes.cls.tolist(),
            results.boxes.conf.tolist(),
            results.boxes.id.tolist(),
        ):
            vehicles.append({
                "track_id": int(tid),
                "vehicle_type": config.VEHICLE_CLASSES.get(int(cls), "vehicle"),
                "box": tuple(int(v) for v in box),
                "conf": float(conf),
            })
        return vehicles


if __name__ == "__main__":
    # Quick test: python -m src.vehicle_detector data/images/street.jpg
    import sys
    import cv2
    img = cv2.imread(sys.argv[1])
    for v in VehicleDetector().detect_and_track(img):
        print(v)
