"""Shared settings. Change values here, not inside each module."""

# Models
VEHICLE_MODEL = "yolo11n.pt"          # downloaded automatically by ultralytics on first run
PLATE_MODEL = "models/plate_yolo.pt"  # Tuan Minh: put the plate detector weights here
TRACKER = "bytetrack.yaml"            # built into ultralytics

# COCO class ids -> our vehicle type names
VEHICLE_CLASSES = {2: "car", 3: "motorbike", 5: "bus", 7: "truck"}

# Thresholds
VEHICLE_CONF = 0.4
PLATE_CONF = 0.3
MIN_PLATE_TRIES = 5   # how many frames we try to read a plate for one vehicle before giving up

# Speed
FRAME_SKIP = 3        # run the heavy pipeline on every Nth frame only
