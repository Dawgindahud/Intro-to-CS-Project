"""Plate OCR.  Owner: Qanh.

Contract:
    PlateReader().read_plate(plate_crop) -> str   (cleaned, e.g. "51F12345", "" if unreadable)

Vietnamese plates can have one line (cars: 51F-123.45) or two lines (motorbikes: 59-X1 / 123.45).

Backends (config.OCR_BACKEND):
  - "fastplate" (default): fast-plate-ocr, a model trained only on licence plates from many countries.
    Reads one- and two-line plates directly. On 6 hand-labelled plates from our test video it read
    4/6 exactly; EasyOCR read 0/6.
  - "easyocr": general text OCR. Returns each line separately, so we sort the pieces top-to-bottom,
    left-to-right and join them. Struggles with the narrow plate font.
  - "tesseract": optional, needs the Tesseract program installed.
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
    """backend: "easyocr" (default) or "tesseract" (needs pytesseract + the Tesseract program)."""

    def __init__(self, gpu: bool = False, backend: str = None):
        from src import config
        backend = backend or config.OCR_BACKEND
        self.backend = backend
        if backend == "fastplate":
            try:
                self.reader = self._load_fastplate(config)
                self.gray_input = self.reader.config.image_color_mode == "grayscale"
            except Exception as e:  # e.g. no internet for the first-run download
                print(f"[ocr] Could not load fast-plate-ocr ({e}). Falling back to EasyOCR.")
                backend = self.backend = "easyocr"
        if backend == "easyocr":
            import easyocr
            self.reader = easyocr.Reader(["en"], gpu=gpu)
        elif backend == "tesseract":
            import pytesseract
            try:
                pytesseract.get_tesseract_version()
            except Exception:
                raise RuntimeError("the Tesseract program is not installed or not on PATH")
            self.reader = pytesseract
        elif backend != "fastplate":
            raise ValueError(f"Unknown OCR backend: {backend}")

    def read_plate(self, plate_crop, clean: bool = True) -> str:
        """clean=False returns the raw text (letters/digits only), for comparing with/without cleanup."""
        if plate_crop is None or plate_crop.size == 0:
            return ""
        if self.backend == "fastplate":
            raw = self._read_fastplate(plate_crop)
            return clean_text(raw) if clean else re.sub(r"[^A-Z0-9]", "", raw.upper())
        img = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        # Video plates are tiny (often ~20 px tall): scale to a fixed height and pad the edges,
        # which EasyOCR reads much better than a plain 2x resize.
        from src import config
        scale = config.OCR_PLATE_HEIGHT / img.shape[0]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
        raw = self._read_easyocr(img) if self.backend == "easyocr" else self._read_tesseract(img)
        return clean_text(raw) if clean else re.sub(r"[^A-Z0-9]", "", raw.upper())

    @staticmethod
    def _load_fastplate(config):
        import os
        from fast_plate_ocr import LicensePlateRecognizer
        if os.path.exists(config.FASTPLATE_ONNX) and os.path.exists(config.FASTPLATE_CONFIG):
            return LicensePlateRecognizer(onnx_model_path=config.FASTPLATE_ONNX,
                                          plate_config_path=config.FASTPLATE_CONFIG, device="cpu")
        return LicensePlateRecognizer(config.FASTPLATE_MODEL, device="cpu")

    def _read_fastplate(self, plate_crop) -> str:
        # The model does its own resizing; it expects RGB (or grayscale) arrays, not OpenCV's BGR.
        code = cv2.COLOR_BGR2GRAY if self.gray_input else cv2.COLOR_BGR2RGB
        pred = self.reader.run(cv2.cvtColor(plate_crop, code))[0]
        return getattr(pred, "plate", str(pred))

    def _read_easyocr(self, img) -> str:
        pieces = self.reader.readtext(img, allowlist=ALLOWLIST, detail=1)
        if not pieces:
            return ""
        # Sort by line (top to bottom), then left to right.
        line_height = img.shape[0] / 3
        pieces.sort(key=lambda p: (round(p[0][0][1] / line_height), p[0][0][0]))
        return "".join(p[1] for p in pieces)

    def _read_tesseract(self, img) -> str:
        img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        # psm 6 = a block of text, so two-line plates come back top line first.
        config = f"--psm 6 -c tessedit_char_whitelist={ALLOWLIST}"
        return self.reader.image_to_string(img, config=config)


if __name__ == "__main__":
    # python -m src.ocr data/images/plate1.jpg [fastplate|easyocr|tesseract]
    import sys
    backend = sys.argv[2] if len(sys.argv) > 2 else None
    print(PlateReader(backend=backend).read_plate(cv2.imread(sys.argv[1])))
