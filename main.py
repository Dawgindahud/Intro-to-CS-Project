"""Run the full pipeline on a video and save an annotated copy.

    python main.py --video data/videos/street.mp4 --out outputs/result.mp4 [--show] [--gpu]
"""
import argparse
import csv

import cv2

from src import config
from src.pipeline import Pipeline
from src.visualize import draw_vehicle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="outputs/result.mp4")
    parser.add_argument("--show", action="store_true", help="show a live window")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    pipeline = Pipeline(gpu=args.gpu)
    last = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % config.FRAME_SKIP == 0:
            last = pipeline.process(frame)
        for vehicle, info in last:
            draw_vehicle(frame, vehicle, info)
        writer.write(frame)
        if args.show:
            cv2.imshow("result", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # One row per vehicle: handy for the report and for measuring accuracy.
    csv_path = args.out.rsplit(".", 1)[0] + ".csv"
    with open(csv_path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["track_id", "color", "plate", "province"])
        for tid, info in pipeline.cache.items():
            out.writerow([tid, info.get("color"), info.get("plate"), info.get("province")])
    print(f"Saved {args.out} and {csv_path}")


if __name__ == "__main__":
    main()
