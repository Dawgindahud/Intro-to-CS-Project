"""Province lookup from the plate prefix.  Owner: Qanh.

Contract:
    plate_to_province("51F12345") -> "TP. Hồ Chí Minh"   ("Unknown" if not found)
    to_ascii("TP. Hồ Chí Minh")   -> "TP. Ho Chi Minh"    (for the video overlay; OpenCV can't draw accents)

Table: the 34 provinces after the 2025 merger, plus 80 = central traffic police.
Supplied by Long (2026-12-09). Old plates keep their code, so each new province owns
the codes of the provinces merged into it (e.g. Đà Nẵng = 43 and 92).
"""
import unicodedata

PROVINCES = {
    "An Giang": [68, 67],
    "Bắc Ninh": [99, 98],
    "Cà Mau": [69, 94],
    "Cần Thơ": [65, 83, 95],
    "Cao Bằng": [11],
    "Đà Nẵng": [43, 92],
    "Đắk Lắk": [47, 78],
    "Điện Biên": [27],
    "Đồng Nai": [60, 39, 93],
    "Đồng Tháp": [66, 63],
    "Gia Lai": [81, 77],
    "Hà Nội": [29, 30, 31, 32, 33, 40],
    "Hà Tĩnh": [38],
    "Hải Phòng": [15, 16, 34],
    "Hưng Yên": [89, 17],
    "Khánh Hòa": [79, 85],
    "Lai Châu": [25],
    "Lâm Đồng": [49, 48, 86],
    "Lạng Sơn": [12],
    "Lào Cai": [24, 21],
    "Nghệ An": [37],
    "Ninh Bình": [35, 18, 90],
    "Phú Thọ": [19, 28, 88],
    "Quảng Ngãi": [76, 82],
    "Quảng Ninh": [14],
    "Quảng Trị": [74, 73],
    "Sơn La": [26],
    "Tây Ninh": [70, 62],
    "Thái Nguyên": [20, 97],
    "Thanh Hóa": [36],
    "Thừa Thiên Huế": [75],
    "TP. Hồ Chí Minh": [41, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 61, 72],
    "Tuyên Quang": [22, 23],
    "Vĩnh Long": [64, 71, 84],
    "Cục Cảnh sát giao thông (Trung ương)": [80],
}

PROVINCE_CODES = {code: name for name, codes in PROVINCES.items() for code in codes}


def plate_to_province(plate_text: str) -> str:
    if len(plate_text) < 2 or not plate_text[:2].isdigit():
        return "Unknown"
    return PROVINCE_CODES.get(int(plate_text[:2]), "Unknown")


def to_ascii(text: str) -> str:
    """Remove Vietnamese accents: cv2.putText can only draw plain ASCII."""
    text = text.replace("Đ", "D").replace("đ", "d")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


if __name__ == "__main__":
    for t in ["51F12345", "30A99999", "43C11111", "92A12345", "80B12345", "XX"]:
        print(t, "->", plate_to_province(t), "/", to_ascii(plate_to_province(t)))
