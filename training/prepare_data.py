"""Build the vehicle training dataset (class mapping + train/val split).

Run from the repo root:  python training/prepare_data.py
Needs the Kaggle dataset in archive/ (daytime-dataset, nighttime-dataset).
Writes datasets/vn_traffic and training/data.yaml.
"""
import random, shutil
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import re
from tqdm import tqdm

# ---------- CONFIG ----------
NEW = ["motorcycle", "car", "bus", "truck"]            # final class IDs 0..3
DATASETS = {
    "day":   {"root": Path("archive/daytime-dataset"),
              "ids": {0: "motorcycle", 1: "car", 2: "bus", 3: "truck"}},
    "night": {"root": Path("archive/nighttime-dataset"),
              "ids": {4: "motorcycle", 5: "car", 6: "bus", 7: "truck"}},   # 6/7 = verify with diag3.py
}
ONLY_PREFIX = {"day": None, "night": None}   # e.g. {"night": "cam_"} to drop non-camera night videos
DST = Path("datasets/vn_traffic")
MAX_PER_DATASET = 4000      # unique frames taken from each dataset
MAX_SIDE = 800
VAL_RATIO = 0.2
random.seed(42)
# ----------------------------

def source_key(base):
    """Which camera/video a frame came from."""
    if base.startswith("cam_"):
        return "_".join(base.split("_")[:2])
    return base.split("_mp4")[0].split("_jpg")[0]

if DST.exists():
    shutil.rmtree(DST)
for s in ("train", "val"):
    (DST / "images" / s).mkdir(parents=True)
    (DST / "labels" / s).mkdir(parents=True)

stats = Counter()
for tag, cfg in DATASETS.items():
    root, idmap = cfg["root"], cfg["ids"]
    imgs = {p.stem: p for p in root.rglob("*.jpg")}
    groups = defaultdict(list)                       # unique frame -> its augmented copies
    for p in root.rglob("*.txt"):
        if p.stem in imgs:
            groups[p.stem.split("_jpg.rf.")[0]].append(p)
    bases = list(groups)
    pre = ONLY_PREFIX.get(tag)
    if pre:
        bases = [b for b in bases if b.startswith(pre)]
    print(f"\n===== {tag}: {len(imgs)} images -> {len(bases)} unique frames =====")

    random.shuffle(bases)
    bases = bases[:MAX_PER_DATASET]

    # split whole cameras/videos into val so val frames are never neighbours of train frames
        # block split: per camera/video, consecutive frames go in blocks; ~1 in 5 blocks -> val
    def frame_idx(b):
        nums = re.findall(r"\d+", b)
        return int(nums[-1]) if nums else 0

    BLOCK = 40                                        # frames per block
    by_src = defaultdict(list)
    for b in bases:
        by_src[source_key(b)].append(b)
    val_bases = set()
    for s, items in by_src.items():
        items.sort(key=frame_idx)
        offset = random.randrange(5)                  # so short cameras don't all land in train
        for i in range(0, len(items), BLOCK):
            if (i // BLOCK + offset) % 5 == 0:
                val_bases.update(items[i:i + BLOCK])
    print(f"{len(by_src)} sources, block split")

    for b in tqdm(bases, desc=tag):
        lbl = random.choice(groups[b])
        lines = []
        for line in lbl.read_text().splitlines():
            q = line.split()
            if len(q) < 5: continue
            cid = int(float(q[0]))
            if cid in idmap:
                lines.append(f"{NEW.index(idmap[cid])} " + " ".join(q[1:5]))
        if not lines:
            continue                                  # skip frames with no usable labels
        im = cv2.imread(str(imgs[lbl.stem]))
        if im is None:
            continue
        h, w = im.shape[:2]
        if max(h, w) > MAX_SIDE:
            sc = MAX_SIDE / max(h, w)
            im = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        split = "val" if b in val_bases else "train"
        name = f"{tag}_{b}"
        cv2.imwrite(str(DST / "images" / split / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (DST / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        stats[(tag, split, "images")] += 1
        for l in lines:
            stats[(tag, split, NEW[int(l.split()[0])])] += 1

(Path(__file__).parent / "data.yaml").write_text(
    "path: datasets/vn_traffic\ntrain: images/train\nval: images/val\nnames:\n"
    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NEW)))

print("\n===== SUMMARY =====")
for tag in DATASETS:
    for split in ("train", "val"):
        row = {k[2]: v for k, v in stats.items() if k[0] == tag and k[1] == split}
        print(tag, split, row)