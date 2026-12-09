import json
import shutil
from pathlib import Path

import yaml

# =========================
# CONFIG
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "plantnet_300K_small"
DST_ROOT = PROJECT_ROOT / "plantnet300K_yolo"

SPLITS = ["train", "val", "test"]

# =========================
# LOAD CLASS NAMES
# =========================
species_file = SRC_ROOT / "plantnet300K_species_names.json"
with open(species_file, "r", encoding="utf-8") as f:
    species_map = json.load(f)

# species_map is like:
# {"1355868": "Lactuca_virosa", ...}
# We sort by numeric folder id so class indices are stable.
sorted_class_ids = sorted(species_map.keys(), key=lambda x: int(x))
class_id_to_idx = {class_id: idx for idx, class_id in enumerate(sorted_class_ids)}
class_names = [species_map[class_id] for class_id in sorted_class_ids]

# =========================
# CREATE YOLO FOLDERS
# =========================
for split in SPLITS:
    (DST_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
    (DST_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

# =========================
# PROCESS IMAGES
# =========================
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in SPLITS:
    src_split_dir = SRC_ROOT / split
    if not src_split_dir.exists():
        print(f"Skip missing split: {split}")
        continue

    for class_dir in src_split_dir.iterdir():
        if not class_dir.is_dir():
            continue

        class_id = class_dir.name
        if class_id not in class_id_to_idx:
            print(f"Unknown class folder: {class_id}")
            continue

        class_idx = class_id_to_idx[class_id]
        for img_path in class_dir.iterdir():
            if img_path.suffix.lower() not in image_exts:
                continue

            # Make unique filename to avoid collisions
            new_base = f"{class_id}_{img_path.stem}"
            dst_img = DST_ROOT / "images" / split / f"{new_base}{img_path.suffix.lower()}"
            dst_lbl = DST_ROOT / "labels" / split / f"{new_base}.txt"

            shutil.copy2(img_path, dst_img)

            # YOLO format:
            # class_id x_center y_center width height
            # Full-image placeholder box = 0.5 0.5 1.0 1.0
            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.write(f"{class_idx} 0.5 0.5 1.0 1.0\n")

# =========================
# WRITE data.yaml
# =========================
# Ultralytics resolves these paths relative to the YAML file.
dataset_config = {
    **{split: f"images/{split}" for split in SPLITS},
    "nc": len(class_names),
    "names": class_names,
}

with open(DST_ROOT / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(dataset_config, f, allow_unicode=True, sort_keys=False)

print("Done.")
print(f"YOLO dataset saved to: {DST_ROOT.resolve()}")
print("data.yaml created.")