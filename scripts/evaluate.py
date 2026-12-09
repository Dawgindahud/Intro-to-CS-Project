"""Research question 1: compare OCR methods on hand-labelled plates (accuracy + speed).
Owner: Qanh (everyone helps label).

data/labels/plates.csv columns: image,plate      e.g.  plate1.jpeg,51F12345
Images live in data/images/.
  - Images that are already cropped plates: use --cropped (skips the plate detector).
  - Images of whole cars: leave it off (needs models/plate_yolo.pt).

    python -m scripts.evaluate --cropped                          # fast-plate-ocr + EasyOCR + Tesseract
    python -m scripts.evaluate --cropped --methods easyocr        # one method only

Prints one table: accuracy with and without cleanup, province accuracy, ms per plate.
Also saves per-image predictions to outputs/eval_<method>.csv for the report.
"""
import argparse
import csv
import os
import time

import cv2

from src.ocr import PlateReader
from src.region import plate_to_province


def load_labels(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("image")]
    for r in rows:
        r["plate"] = "".join(c for c in r["plate"].upper() if c.isalnum())
    return rows


def get_plate_crops(rows, image_dir, cropped):
    detector = None
    if not cropped:
        from src.plate_detector import PlateDetector
        detector = PlateDetector()
    crops = {}
    for r in rows:
        img = cv2.imread(os.path.join(image_dir, r["image"]))
        if img is None:
            print(f"[warn] cannot read {r['image']}")
            crops[r["image"]] = None
        elif cropped:
            crops[r["image"]] = img
        else:
            found = detector.detect_plate(img)
            crops[r["image"]] = found[0] if found else None
    return crops


def evaluate(method, rows, crops):
    reader = PlateReader(backend=method)
    raw_ok = clean_ok = prov_ok = 0
    times = []
    out_rows = []
    for r in rows:
        crop, truth = crops[r["image"]], r["plate"]
        start = time.perf_counter()
        clean = reader.read_plate(crop, clean=True)
        times.append((time.perf_counter() - start) * 1000)
        raw = reader.read_plate(crop, clean=False)
        raw_ok += raw == truth
        clean_ok += clean == truth
        prov_ok += plate_to_province(clean) == plate_to_province(truth)
        out_rows.append([r["image"], truth, raw, clean])

    os.makedirs("outputs", exist_ok=True)
    with open(f"outputs/eval_{method}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "truth", "raw", "cleaned"])
        w.writerows(out_rows)

    n = len(rows)
    # Skip the first timing: it includes model warm-up.
    ms = sum(times[1:]) / max(1, len(times) - 1) if n > 1 else (times[0] if times else 0)
    return {"method": method, "n": n, "raw": raw_ok / n, "clean": clean_ok / n,
            "province": prov_ok / n, "ms": ms}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="data/labels/plates.csv")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--cropped", action="store_true", help="images are already cropped plates")
    parser.add_argument("--methods", nargs="+", default=["fastplate", "easyocr", "tesseract"])
    args = parser.parse_args()

    rows = load_labels(args.labels)
    if not rows:
        raise SystemExit(f"No labels in {args.labels}. Add lines like: plate1.jpeg,51F12345")
    crops = get_plate_crops(rows, args.images, args.cropped)

    results = []
    for m in args.methods:
        try:
            results.append(evaluate(m, rows, crops))
        except (ImportError, RuntimeError) as e:
            print(f"[skip] {m}: {e}. Install it to include this method.")

    print(f"\n{'Method':<10} {'N':>4} {'Raw acc':>8} {'Cleaned acc':>12} {'Province acc':>13} {'ms/plate':>9}")
    for r in results:
        print(f"{r['method']:<10} {r['n']:>4} {r['raw']:>8.0%} {r['clean']:>12.0%} "
              f"{r['province']:>13.0%} {r['ms']:>9.1f}")


if __name__ == "__main__":
    main()
