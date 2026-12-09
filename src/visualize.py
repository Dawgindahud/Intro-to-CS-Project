"""Draw results on the frame.  Owner: Long."""
import cv2

from src.region import to_ascii

COLORS = {"car": (0, 200, 0), "motorbike": (255, 160, 0), "bus": (0, 140, 255), "truck": (0, 0, 220)}


def draw_vehicle(frame, vehicle: dict, info: dict):
    x1, y1, x2, y2 = vehicle["box"]
    color = COLORS.get(vehicle["vehicle_type"], (200, 200, 200))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Plate box (yellow), placed inside the vehicle's current box.
    if info.get("plate_box_rel"):
        rx1, ry1, rx2, ry2 = info["plate_box_rel"]
        w, h = x2 - x1, y2 - y1
        cv2.rectangle(frame, (x1 + int(rx1 * w), y1 + int(ry1 * h)),
                      (x1 + int(rx2 * w), y1 + int(ry2 * h)), (0, 255, 255), 2)

    lines = [f"#{vehicle['track_id']} {vehicle['vehicle_type']} | {info.get('color', '?')}"]
    if info.get("plate"):
        lines.append(f"{info['plate']} | {to_ascii(info.get('province', ''))}")  # putText can't draw accents
    elif info.get("plate_raw"):
        lines.append(f"{info['plate_raw']}?")   # read, but not a valid plate yet
    if info.get("brand"):
        lines.append(info["brand"])

    for i, text in enumerate(lines):
        y = max(15, y1 - 8 - 18 * (len(lines) - 1 - i))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y - th - 4), (x1 + tw + 4, y + 4), color, -1)
        cv2.putText(frame, text, (x1 + 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame
