"""Plate OCR.  Owner: Qanh.

Contract:
    PlateReader().read_plate(plate_crop) -> str   (cleaned, e.g. "51F12345", "" if unreadable)

Vietnamese plates can have one line (cars: 51F-123.45) or two lines (motorbikes: 59-X1 / 123.45).
EasyOCR returns each line separately, so we sort the pieces top-to-bottom, left-to-right and join them.
"""
import re

import cv2

ALLOWLIST = "ABCDEFGHKLMNPSTUVXYZ0123456789-."

# Common OCR confusions. Position matters: the first two characters are always digits,
# the third is always a letter (series).
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}
TO_LETTER = {"0": "D", "1": "T", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}


def clean_text(raw: str) -> str:
    """Fix common confusions using the Vietnamese plate layout: 2 digits, letter(s), then digits."""
    text = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if len(text) < 7:
        return text
    chars = list(text)
    for i in (0, 1):                       # province code: digits
        chars[i] = TO_DIGIT.get(chars[i], chars[i])
    chars[2] = TO_LETTER.get(chars[2], chars[2])  # series letter
    for i in range(4, len(chars)):         # serial number: digits
        chars[i] = TO_DIGIT.get(chars[i], chars[i])
    return "".join(chars)


def is_valid_plate(text: str) -> bool:
    # 2-digit province + 1-2 letters (+ optional digit) + 4-5 digits
    return re.fullmatch(r"\d{2}[A-Z]{1,2}\d?\d{4,5}", text) is not None


class PlateReader:
    def __init__(self, gpu: bool = False):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=gpu)

    def read_plate(self, plate_crop) -> str:
        if plate_crop is None or plate_crop.size == 0:
            return ""
        img = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        pieces = self.reader.readtext(img, allowlist=ALLOWLIST, detail=1)
        if not pieces:
            return ""
        # Sort by line (top to bottom), then left to right.
        line_height = img.shape[0] / 3
        pieces.sort(key=lambda p: (round(p[0][0][1] / line_height), p[0][0][0]))
        return clean_text("".join(p[1] for p in pieces))


if __name__ == "__main__":
    import sys
    print(PlateReader().read_plate(cv2.imread(sys.argv[1])))
