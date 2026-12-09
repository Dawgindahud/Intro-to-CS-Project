"""Research question 2: vehicle detector size vs speed.  Owner: Anh Khoi.

Runs each YOLO model on the same video and reports frames per second and vehicles found.
Run every model on the SAME laptop. Accuracy is checked by hand: the script saves
outputs/bench_<model>.mp4 so you can count correct / missed / wrong boxes on ~50 vehicles.

    python -m scripts.benchmark_detector --video data/videos/street1.mp4
    python -m scripts.benchmark_detector --video data/videos/street1.mp4 --models yolo11n.pt yolo11s.pt --frame-skip 1 3
"""
import argparse
import os
import time

import cv2
from ultralytics import YOLO

from src import config


def run(model_name, video, frame_skip, max_frames):
    model = YOLO(model_name)
    cap = cv2.VideoCapture(video)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    name = f"{os.path.splitext(model_name)[0]}_skip{frame_skip}"
    writer = cv2.VideoWriter(f"outputs/bench_{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    ids, frames, processed, total_time = set(), 0, 0, 0.0
    last = None
    while frames < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frames % frame_skip == 0:
            start = time.perf_counter()
            last = model.track(frame, persist=True, tracker=config.TRACKER,
                               classes=list(config.VEHICLE_CLASSES), conf=config.VEHICLE_CONF,
                               verbose=False)[0]
            if processed > 0:  # skip warm-up frame
                total_time += time.perf_counter() - start
            processed += 1
            if last.boxes.id is not None:
                ids.update(int(i) for i in last.boxes.id.tolist())
        writer.write(last.plot() if last is not None else frame)
        frames += 1
    cap.release()
    writer.release()

    # Effective FPS = video frames handled per second of model time.
    eff_fps = (frames - frame_skip) / total_time if total_time else 0
    return {"name": name, "frames": frames, "ms": 1000 * total_time / max(1, processed - 1),
            "fps": eff_fps, "vehicles": len(ids)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--models", nargs="+", default=["yolo11n.pt", "yolo11s.pt"])
    parser.add_argument("--frame-skip", nargs="+", type=int, default=[1])
    parser.add_argument("--max-frames", type=int, default=900, help="about 30 s of video")
    args = parser.parse_args()
    os.makedirs("outputs", exist_ok=True)

    results = [run(m, args.video, s, args.max_frames) for m in args.models for s in args.frame_skip]
    print(f"\n{'Setting':<18} {'Frames':>7} {'ms/inference':>13} {'Effective FPS':>14} {'Track IDs':>10}")
    for r in results:
        print(f"{r['name']:<18} {r['frames']:>7} {r['ms']:>13.1f} {r['fps']:>14.1f} {r['vehicles']:>10}")
    print("\nTrack IDs is only a rough count (one car can get several IDs). Check accuracy by hand "
          "on the saved outputs/bench_*.mp4 videos.")


if __name__ == "__main__":
    main()
