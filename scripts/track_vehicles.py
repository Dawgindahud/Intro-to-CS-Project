"""Track vehicles in a video and save vehicles.csv + one crop per vehicle.

    python -m scripts.track_vehicles --video data/videos/street.mp4 [--csv outputs/vehicles.csv] [--no-show]

Example of using VehicleDetector + VehicleLog together. Other modules can copy it:
for each new vehicle, run plate / colour models on its crop, then log.set(track_id, plate=..., colour=...).
"""
import argparse

import cv2

from src.vehicle_detector import VehicleDetector
from src.vehicle_log import VehicleLog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--csv", default="outputs/vehicles.csv")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    args = parser.parse_args()

    detector = VehicleDetector()
    log = VehicleLog(args.csv)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vehicles = detector.detect_and_track(frame)
        log.update(vehicles, frame, frame_no, frame_no / fps)
        frame_no += 1
        if not args.no_show:
            for v in vehicles:
                x1, y1, x2, y2 = v["box"]
                record = log.get(v["track_id"])
                name = record["label"] if record else v["vehicle_type"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, name, (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("track", frame)
            if cv2.waitKey(1) == 27:           # Esc to quit
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Total:", log.counts(), "->", args.csv)


if __name__ == "__main__":
    main()
