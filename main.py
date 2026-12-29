"""Run the full pipeline on a video and save an annotated copy.

    python main.py --video data/videos/street.mp4 --out outputs/result.mp4 [--show] [--gpu]

With --show: click the button in the top-left corner (or press Space) to pause/play,
press q or Esc (or close the window) to stop.
"""
import argparse

import cv2

from src import config
from src.pipeline import Pipeline
from src.player import Player
from src.vehicle_log import VehicleLog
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

    # One row + one crop image per vehicle, e.g. outputs/result.csv and outputs/result_crops/
    csv_path = args.out.rsplit(".", 1)[0] + ".csv"
    log = VehicleLog(csv_path)
    pipeline = Pipeline(gpu=args.gpu, log=log)
    last = []
    player = None
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % config.FRAME_SKIP == 0:
            last = pipeline.process(frame, frame_idx, frame_idx / fps)
        for vehicle, info in last:
            draw_vehicle(frame, vehicle, info)
        writer.write(frame)
        if args.show:
            try:
                if player is None:
                    player = Player()
                player.show(frame)
                if player.quit:
                    break
            except cv2.error:
                # easyocr / fast-plate-ocr install "opencv-python-headless", which has no windows.
                print("[main] Can't open a window with this OpenCV build; still saving the video. To fix: "
                      "pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python")
                args.show = False
        frame_idx += 1

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"Saved {args.out} and {csv_path}  vehicles: {log.counts()}")


if __name__ == "__main__":
    main()
