import random
import shutil
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "plantnet_300K"
DST_ROOT = PROJECT_ROOT / "plantnet_300K_small"
SPLITS = ("train", "val", "test")

MAX_IMAGES_PER_CLASS = 50
TARGET_SIZE = (224, 224)   # resize to save space
QUALITY = 85               # JPEG quality
random.seed(42)

def resize_and_save(src_path: Path, dst_path: Path):
    with Image.open(src_path) as img:
        img = img.convert("RGB")
        img = img.resize(TARGET_SIZE)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst_path, format="JPEG", quality=QUALITY, optimize=True)

def main():
    species_file = SRC_ROOT / "plantnet300K_species_names.json"
    if not species_file.is_file():
        raise FileNotFoundError(f"Species names file not found: {species_file}")
    for split in SPLITS:
        if not (SRC_ROOT / split).is_dir():
            raise FileNotFoundError(f"Dataset split not found: {SRC_ROOT / split}")

    if DST_ROOT.exists():
        shutil.rmtree(DST_ROOT)

    DST_ROOT.mkdir()
    shutil.copy2(species_file, DST_ROOT / species_file.name)

    for split in SPLITS:
        split_dir = SRC_ROOT / split

        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue

            images = [
                p for p in class_dir.iterdir()
                if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
            ]

            random.shuffle(images)
            images = images[:MAX_IMAGES_PER_CLASS]

            for img_path in images:
                out_path = DST_ROOT / split / class_dir.name / f"{img_path.stem}.jpg"
                resize_and_save(img_path, out_path)

            print(f"{split}/{class_dir.name}: kept {len(images)} images")

    print(f"\nSmall dataset created at: {DST_ROOT.resolve()}")

if __name__ == "__main__":
    main()