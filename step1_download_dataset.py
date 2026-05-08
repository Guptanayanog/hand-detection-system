"""
step1_download_dataset.py
--------------------------
Downloads the ASL (American Sign Language) Alphabet dataset from Kaggle.

Dataset used:
  Name    : ASL Alphabet
  Link    : kaggle.com/datasets/grassknoted/asl-alphabet
  Classes : 29 (A-Z + space + nothing + del)
  Images  : ~87,000 training images (3000 per class)
  Format  : 200x200 RGB images, one folder per class
  Real photos of hands making ASL signs

KAGGLE API KEY SETUP:
  1. Go to kaggle.com → Profile → Settings → API → Create New Token
  2. Place kaggle.json at: C:\\Users\\<you>\\.kaggle\\kaggle.json

Then run:
    python step1_download_dataset.py
"""

import os
from pathlib import Path
import config


def check_kaggle():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print(f"\n[ERROR] kaggle.json not found at: {kaggle_json}")
        print("  1. Go to kaggle.com → Settings → API → Create New Token")
        print(f"  2. Place kaggle.json at: {kaggle_json}")
        return False
    return True


def download():
    out = Path(config.DATASET_DIR)
    out.mkdir(parents=True, exist_ok=True)

    print("\n[INFO] Downloading ASL Alphabet dataset …")
    print("[INFO] Size: ~1 GB — this may take 5-15 minutes …\n")

    import kaggle
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        "grassknoted/asl-alphabet",
        path=str(out),
        unzip=True
    )
    print(f"[✓] Dataset downloaded → {out}")


def merge_samples():
    """Merge user-collected samples with Kaggle dataset."""
    samples_dir = Path(config.SAMPLES_DIR)
    if not samples_dir.exists():
        print("[INFO] No personal samples found — using Kaggle dataset only.")
        return

    import shutil
    print("\n[INFO] Merging personal samples with Kaggle dataset …")
    merged = 0

    for cls_dir in samples_dir.iterdir():
        if not cls_dir.is_dir():
            continue
        cls_name = cls_dir.name.upper()
        imgs = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png"))

        # Find matching class in downloaded dataset
        # ASL dataset structure: asl_alphabet_train/<class>/
        target_dirs = [
            Path(config.DATASET_DIR) / "asl_alphabet_train" / "asl_alphabet_train" / cls_name,
            Path(config.DATASET_DIR) / "asl_alphabet_train" / cls_name,
        ]
        target = None
        for td in target_dirs:
            if td.exists():
                target = td; break

        if target is None:
            target = target_dirs[0]
            target.mkdir(parents=True, exist_ok=True)

        for i, img_path in enumerate(imgs):
            dst = target / f"sample_{i}_{img_path.name}"
            shutil.copy(img_path, dst)
            merged += 1

    print(f"[✓] Merged {merged} personal sample images into dataset")


def show_summary():
    print("\n── Dataset Summary ─────────────────────────────────")
    base = Path(config.DATASET_DIR)
    for possible in ["asl_alphabet_train/asl_alphabet_train", "asl_alphabet_train"]:
        train_dir = base / possible
        if train_dir.exists():
            classes = [f for f in train_dir.iterdir() if f.is_dir()]
            print(f"  Classes  : {len(classes)}")
            total = sum(len(list(c.glob("*.jpg"))) for c in classes)
            print(f"  Total    : {total} images")
            print(f"  Per class: ~{total//max(len(classes),1)} images")
            break
    print("────────────────────────────────────────────────────")
    print("\n[✓] Done! Now run: python step2_data_analysis.py")


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 1 — DOWNLOADING ASL SIGN LANGUAGE DATASET")
    print("=" * 55)

    if not check_kaggle():
        exit(1)

    try:
        download()
        merge_samples()
        show_summary()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print("\nManual download option:")
        print("  1. Go to: kaggle.com/datasets/grassknoted/asl-alphabet")
        print("  2. Download and extract into: data/raw/")
        print("  3. Structure should be: data/raw/asl_alphabet_train/<CLASS>/*.jpg")
