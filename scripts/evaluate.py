"""Score plate reading against hand labels.  Owner: Qanh (everyone helps label).

data/labels/plates.csv columns: image,plate      e.g.  car_001.jpg,51F12345
Images live in data/images/. Prints plate accuracy and province accuracy.

    python -m scripts.evaluate
"""
import csv
import os

import cv2

from src.ocr import PlateReader
from src.plate_detector import PlateDetector
from src.region import plate_to_province


def main(labels="data/labels/plates.csv", image_dir="data/images"):
    detector, reader = PlateDetector(), PlateReader()
    total = plate_ok = province_ok = 0
    with open(labels) as f:
        for row in csv.DictReader(f):
            img = cv2.imread(os.path.join(image_dir, row["image"]))
            found = detector.detect_plate(img)
            pred = reader.read_plate(found[0]) if found else ""
            truth = row["plate"].replace("-", "").replace(".", "").upper()
            total += 1
            plate_ok += pred == truth
            province_ok += plate_to_province(pred) == plate_to_province(truth)
            print(f"{row['image']}: truth={truth} pred={pred}")
    print(f"\nPlate accuracy:    {plate_ok}/{total}")
    print(f"Province accuracy: {province_ok}/{total}")


if __name__ == "__main__":
    main()
