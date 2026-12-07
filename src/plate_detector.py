"""License plate detection.  Owner: Tuan Minh.

Contract:
    PlateDetector().detect_plate(car_crop) -> (plate_crop, (x1, y1, x2, y2)) or None
    The box is relative to car_crop.

TODO (Tuan Minh): find a pretrained YOLO plate model (Roboflow Universe / Hugging Face),
test it on Vietnamese images, and save the weights to config.PLATE_MODEL.
If it misses Vietnamese plates, fine-tune yolo11n in notebooks/ on Colab.
"""
import os

from src import config


class PlateDetector:
    def __init__(self, model_path: str = config.PLATE_MODEL):
        self.model = None
        if os.path.exists(model_path):
            from ultralytics import YOLO
            self.model = YOLO(model_path)
        else:
            print(f"[plate_detector] No weights at {model_path}; plates will be skipped.")

    def detect_plate(self, car_crop):
        if self.model is None or car_crop is None or car_crop.size == 0:
            return None
        results = self.model(car_crop, conf=config.PLATE_CONF, verbose=False)[0]
        if results.boxes is None or len(results.boxes) == 0:
            return None
        best = int(results.boxes.conf.argmax())
        x1, y1, x2, y2 = (int(v) for v in results.boxes.xyxy[best].tolist())
        h, w = car_crop.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return car_crop[y1:y2, x1:x2], (x1, y1, x2, y2)


if __name__ == "__main__":
    import sys
    import cv2
    out = PlateDetector().detect_plate(cv2.imread(sys.argv[1]))
    if out:
        cv2.imwrite("outputs/plate_crop.jpg", out[0])
        print("Saved outputs/plate_crop.jpg", out[1])
    else:
        print("No plate found")
