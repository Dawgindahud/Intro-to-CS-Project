# License Plate Detection & Vehicle Classification

Intro to CS team project. Given a street video, the system boxes each vehicle and shows its
**type**, **color**, **plate number** and **province of registration** (from the Vietnamese plate prefix).

## Pipeline

```
video frame
  -> vehicle detection + tracking (YOLO11n + ByteTrack)        src/vehicle_detector.py
       -> car crop -> color (HSV rule)                          src/attributes.py
       -> car crop -> plate detection (YOLO plate model)        src/plate_detector.py
            -> plate crop -> OCR (EasyOCR + cleanup)            src/ocr.py
                 -> plate text -> province lookup               src/region.py
  -> draw results, save video + CSV                             src/visualize.py, main.py
```

## Team

| Member | Role | Files |
| --- | --- | --- |
| Long | PM + integration | `main.py`, `src/pipeline.py`, `src/visualize.py` |
| Anh Khoi | Vehicle detection + tracking | `src/vehicle_detector.py` |
| Bao Anh | Vehicle color| `src/attributes.py` |
| Tuan Minh | Plate detection | `src/plate_detector.py`, `notebooks/` |
| Qanh | OCR + province + evaluation | `src/ocr.py`, `src/region.py`, `scripts/evaluate.py` |

## Setup

```bash
git clone https://github.com/Dawgindahud/Intro-to-CS-Project.git
cd Intro-to-CS-Project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`easyocr` and `fast-plate-ocr` pull in `opencv-python-headless`, which can't open windows (`--show` then
prints a warning and only saves the video). To get the live window back, run once after installing:

```bash
pip uninstall -y opencv-python-headless opencv-python
pip install opencv-python
```

The vehicle model `models/vehicle_yolo.pt` is committed. Put the plate detector weights at `models/plate_yolo.pt` (see `src/plate_detector.py`).
Videos go in `data/videos/`. Large files are not committed: share them on Google Drive.

## Run

```bash
python main.py --video data/videos/street.mp4 --out outputs/result.mp4 --show
```

In the `--show` window, click the button in the top-left corner or press Space to pause/play, and press q or Esc to stop. The button only appears in the window, not in the saved video.

Test one module on one image:

```bash
python -m src.vehicle_detector data/images/street.jpg
python -m src.plate_detector  data/images/car.jpg
python -m src.ocr             data/images/plate.jpg
python -m src.attributes      data/images/car.jpg
python -m src.region
```

Track vehicles and save a CSV with one cropped image per vehicle (details: [docs/vehicle_detection.md](docs/vehicle_detection.md)):

```bash
python -m scripts.track_vehicles --video data/videos/street.mp4
```

## Experiments (research questions)

**RQ1: OCR methods.** Label plates in `data/labels/plates.csv` (`image,plate`, e.g. `plate1.jpeg,59V254411`), then:

```bash
python -m scripts.evaluate --cropped          # images are cropped plates
python -m scripts.evaluate                    # images are whole cars (needs models/plate_yolo.pt)
```

It compares EasyOCR and Tesseract, with and without cleanup, and prints accuracy and ms per plate.
Per-image results go to `outputs/eval_<method>.csv`. Tesseract is optional and needs two installs:
`pip install pytesseract` and the Tesseract program
([Windows installer](https://github.com/UB-Mannheim/tesseract/wiki), macOS `brew install tesseract`,
Ubuntu `sudo apt install tesseract-ocr`). If it is missing, the script skips it.

**RQ2: detector size vs speed.** Run on the same laptop for every model:

```bash
python -m scripts.benchmark_detector --video data/videos/street1.mp4 --models yolo11n.pt yolo11s.pt --frame-skip 1 3
```

It prints ms per inference and effective FPS, and saves `outputs/bench_*.mp4` for counting
correct and missed vehicles by hand.

## Team rules

- Only edit the files you own. Need a change in someone else's file? Ask them.
- Keep the function contracts at the top of each file. If you must change one, tell Long first.
- Work on a branch (`git checkout -b anhkhoi-tracking`), open a pull request, Long merges.
- Pull `main` every morning: `git pull origin main`.
