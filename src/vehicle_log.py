import csv
from pathlib import Path

import cv2


class VehicleLog:
    """One record per tracked vehicle, saved to a CSV file plus one cropped image per vehicle.
    Owner: vehicle detection/tracking. Input = list from VehicleDetector.detect_and_track().

    Base columns: label, id, type, first_seen_sec, first_seen_frame, crop
    Other members can add columns (plate, province...) with:
        log.set(vehicle_id, plate="51A-12345", province="TP. Ho Chi Minh")
    To get the vehicle image:  cv2.imread(log.get(vehicle_id)["crop"])
    """

    BASE_COLUMNS = ["label", "id", "type", "first_seen_sec", "first_seen_frame", "crop"]

    def __init__(self, path="outputs/vehicles.csv", min_frames=3, crop_dir=None):
        self.path = path
        self.min_frames = min_frames   # frames a track must be seen in before it is logged (filters flicker)
        # crops go in a folder named after the CSV, so each run keeps its own crops
        self.crop_dir = Path(crop_dir) if crop_dir else Path(path).with_suffix("").parent / (Path(path).stem + "_crops")
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.records = {}              # track id -> record dict (confirmed vehicles only)
        self._pending = {}             # track id -> first sighting, waiting to be confirmed
        self._type_count = {}          # type -> how many logged so far
        self._best_area = {}           # track id -> pixel area of the saved crop
        self._save()                   # create the file with headers right away

    def update(self, vehicles, frame, frame_no, time_sec):
        """Call once per frame with the list from VehicleDetector.detect_and_track() and the same frame.
        Returns the vehicles that were logged for the first time in this frame."""
        new_vehicles = []
        for v in vehicles:
            vid = v["track_id"]
            if vid in self.records:
                self._upgrade_crop(vid, v["box"], frame)
                continue
            seen = self._pending.setdefault(
                vid, {"count": 0, "type": v["vehicle_type"], "frame": frame_no, "sec": time_sec})
            seen["count"] += 1
            if seen["count"] >= self.min_frames:
                n = self._type_count.get(seen["type"], 0) + 1
                self._type_count[seen["type"]] = n
                label = f'{seen["type"]} {n}'                     # e.g. "motorcycle 1"
                crop_path = self.crop_dir / f'{label.replace(" ", "_")}.jpg'
                self.records[vid] = {
                    "label": label,
                    "id": vid,
                    "type": seen["type"],
                    "first_seen_sec": round(seen["sec"], 2),
                    "first_seen_frame": seen["frame"],
                    "crop": str(crop_path),
                }
                self._write_crop(vid, v["box"], frame, crop_path)
                del self._pending[vid]
                new_vehicles.append(v)
        if new_vehicles:
            self._save()
        return new_vehicles

    def set(self, vehicle_id, **fields):
        """Add or change fields of a logged vehicle. Returns False if the vehicle is not logged yet."""
        if vehicle_id not in self.records:
            return False
        self.records[vehicle_id].update(fields)
        self._save()
        return True

    def get(self, vehicle_id):
        return self.records.get(vehicle_id)

    def counts(self):
        """How many of each type so far, e.g. {"motorcycle": 12, "car": 5}."""
        return dict(self._type_count)

    # ---- crops ----
    def _clamp(self, bbox, frame):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        return max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)

    def _write_crop(self, vid, bbox, frame, path):
        x1, y1, x2, y2 = self._clamp(bbox, frame)
        if x2 <= x1 or y2 <= y1:
            return
        cv2.imwrite(str(path), frame[y1:y2, x1:x2])
        self._best_area[vid] = (x2 - x1) * (y2 - y1)

    def _upgrade_crop(self, vid, bbox, frame):
        """A vehicle usually gets bigger as it nears the camera: replace the crop when the box
        is clearly larger, but not when it is cut off by the frame edge."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        if x1 <= 0 or y1 <= 0 or x2 >= w or y2 >= h:
            return
        if (x2 - x1) * (y2 - y1) > 1.25 * self._best_area.get(vid, 0):
            self._write_crop(vid, bbox, frame, self.records[vid]["crop"])

    def _save(self):
        columns = list(self.BASE_COLUMNS)
        for record in self.records.values():
            for key in record:
                if key not in columns:
                    columns.append(key)
        try:
            with open(self.path, "w", newline="", encoding="utf-8-sig") as f:  # -sig: Excel shows Vietnamese accents
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(self.records.values())
        except PermissionError:
            print(f"Cannot write {self.path} (is it open in Excel?). Will retry on the next change.")