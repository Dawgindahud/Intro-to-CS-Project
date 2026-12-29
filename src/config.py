"""Shared settings. Change values here, not inside each module."""

# Models
VEHICLE_MODEL = "models/vehicle_yolo.pt"  # our YOLO11s, trained on Vietnamese traffic (motorcycle/car/bus/truck)
PLATE_MODEL = "models/plate_yolo.pt"  # Tuan Minh: put the plate detector weights here
TRACKER = "bytetrack.yaml"            # built into ultralytics

# Class ids of models/vehicle_yolo.pt -> vehicle type names ("motorbike" is what the rest of the code uses)
VEHICLE_CLASSES = {0: "motorbike", 1: "car", 2: "bus", 3: "truck"}

# Thresholds
VEHICLE_CONF = 0.4
VEHICLE_IMGSZ = 800   # the size the vehicle model was trained at
PLATE_CONF = 0.3
MIN_VEHICLE_HEIGHT = 140  # px; smaller (far away) vehicles are not searched for a plate and use up no tries.
                          # On test.mp4 no plate was ever read on a vehicle under ~170 px tall, and searching
                          # them used up the 40 tries before most vehicles came close enough to read.
MAX_PLATE_TRIES = 100 # frames we keep trying to read one vehicle's plate, counted only once it is MIN_VEHICLE_HEIGHT tall
PLATE_VOTES = 2       # keep reading until the same plate text comes out this many times. Until then the most
                      # common read is shown. First reads are often from a half-visible plate (e.g. 43A2007
                      # instead of 43A38827), and the second matching read fixes them.
MIN_PLATE_HEIGHT = 20 # px; shorter plates are misread (13 px failed; 18-19 px gave a different text almost every
                      # frame), so we wait for the vehicle to come closer.
                      # Height, not width: square two-line motorbike plates are only ~35-60 px wide.
OCR_PLATE_HEIGHT = 64 # px; EasyOCR/Tesseract only: plate crops are resized to this height

# Plate OCR
OCR_BACKEND = "fastplate"             # "fastplate" (best on our video), "easyocr" or "tesseract"
FASTPLATE_MODEL = "cct-xs-v2-global-model"  # used only if the local files below are missing (then downloaded)
# Local copy of that model (MIT licence, github.com/ankandrew/fast-plate-ocr), so no download is needed
FASTPLATE_ONNX = "models/plate_ocr/cct_xs_v2_global.onnx"
FASTPLATE_CONFIG = "models/plate_ocr/cct_xs_v2_global_plate_config.yaml"

# Speed
FRAME_SKIP = 3        # run the heavy pipeline on every Nth frame only
