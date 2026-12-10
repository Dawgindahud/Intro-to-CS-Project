# Vehicle Detection & Tracking

Module `src/vehicle_detector.py` (detect + track, ByteTrack IDs) and `src/vehicle_log.py`
(one record + one crop per vehicle, saved to CSV). Other modules work on the crops.

## Usage

```python
from src.vehicle_detector import VehicleDetector
from src.vehicle_log import VehicleLog

detector = VehicleDetector()                       # models/vehicle_yolo.pt
log = VehicleLog("outputs/vehicles.csv", min_frames=3)

vehicles = detector.detect_and_track(frame)        # [{"track_id", "vehicle_type", "box", "conf"}, ...]
new = log.update(vehicles, frame, frame_no, time_sec)   # call once per frame
log.get(track_id)                                  # record dict (has "crop" path) or None
log.set(track_id, plate="51A-12345", province="TP. Ho Chi Minh") # new CSV columns appear automatically
log.counts()                                       # {"motorbike": 12, "car": 5, ...}
```

Full example: `python -m scripts.track_vehicles --video data/videos/street.mp4`

`outputs/vehicles.csv` columns: `label, track id (id), type, first_seen_sec, first_seen_frame, crop`.
A vehicle is logged only after `min_frames` (default 3) frames, which filters one-frame false detections.
The crop file is replaced by a larger one when the box grows 25% or more (and is not cut by the frame edge),
so run plate/OCR models after the vehicle left the view or after the video ends for best quality.
Plates on motorbikes are in the lower part of the crop (it includes the rider).

## Model information

| | |
|---|---|
| Model | YOLO11s (Ultralytics), fine-tuned from COCO-pretrained weights |
| Classes | motorcycle, car, bus, truck |
| Training | 40 epochs, image size 800, batch 16, Google Colab T4 (about 1.9 h) |
| Validation (best epoch) | mAP50 0.905, mAP50-95 0.689, precision 0.885, recall 0.855 |
| Per-class mAP50 | motorcycle 0.942, car 0.954, truck 0.882, bus 0.843 |
| Tracker | ByteTrack (built into Ultralytics) |
| Dataset | Vietnamese traffic images, day and night subsets: **[add Kaggle dataset name and link here]** |

## Known limitations

- The validation set comes from the same cameras as the training set (different time blocks), so accuracy
  on a brand-new camera will probably be lower. Check results on your own video.
- Dataset labels treat minivans/vans as `bus`, so vans are often detected as `bus`.
- Many far-away vehicles are unlabeled in the dataset, so very small distant vehicles may be missed.
- The model was trained mostly on far-away CCTV views. Close-up street-level video can be misclassified
  (e.g. a large nearby car detected as `bus`).
- Track IDs can change when a vehicle is hidden behind another and comes back, so the vehicle count is
  approximate. Processing every frame (no frame skipping) gives the most stable IDs.

## Tuning

- `VEHICLE_CONF` in `src/config.py` (default 0.4): raise to reduce false detections, lower to catch more vehicles.
- `VEHICLE_IMGSZ` in `src/config.py` (default 800, the training size): lower (e.g. 640) is faster but misses small vehicles.
- `min_frames` in `VehicleLog` (default 3): frames a vehicle must appear in before it is logged.
- Tracker behaviour: in `src/config.py` you can switch `TRACKER = "bytetrack.yaml"` to `"botsort.yaml"`.

## Retraining (optional)

1. Download the Kaggle dataset into `archive/` (`daytime-dataset` and `nighttime-dataset` folders).
2. From the repo root run `python training/prepare_data.py` to build `datasets/vn_traffic` (class mapping, train/val split by time blocks).
3. Train (we used Google Colab with a T4 GPU):
   ```
   yolo detect train model=yolo11s.pt data=training/data.yaml imgsz=800 epochs=40 batch=16 patience=10
   ```
