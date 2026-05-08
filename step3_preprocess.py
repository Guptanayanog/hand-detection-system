"""
step3_preprocess.py
--------------------
Prepares the ASL dataset:
  - Balances all 29 classes to target count
  - Applies augmentation to under-represented classes
  - Converts to grayscale 64x64
  - Splits into train/val/test (75/15/10)

Run:
    python step3_preprocess.py
"""

import os
import shutil
import random
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import config

random.seed(42)
np.random.seed(42)


def find_train_dir():
    base = Path(config.DATASET_DIR)
    for possible in [
        "asl_alphabet_train/asl_alphabet_train",
        "asl_alphabet_train",
        ""
    ]:
        path = base / possible if possible else base
        if path.exists():
            classes = [f for f in path.iterdir() if f.is_dir()]
            if len(classes) >= 5:
                return path
    return None


def augment(img: np.ndarray) -> list:
    """Standard augmentations for sign images."""
    h, w = img.shape[:2]
    aug  = []

    aug.append(cv2.flip(img, 1))

    for angle in [10, -10, 20, -20]:
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        aug.append(cv2.warpAffine(img, M, (w, h)))

    aug.append(cv2.convertScaleAbs(img, alpha=1.3, beta=15))
    aug.append(cv2.convertScaleAbs(img, alpha=0.7, beta=-10))

    # Zoom in
    crop = int(h * 0.85)
    start = (h - crop) // 2
    zoomed = img[start:start+crop, start:start+crop]
    aug.append(cv2.resize(zoomed, (w, h)))

    return aug


def preprocess(target: int = 1500):
    train_dir = find_train_dir()
    if train_dir is None:
        print("[ERROR] Dataset not found. Run step1_download_dataset.py first.")
        return False

    class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
    print(f"\n[INFO] Found {len(class_dirs)} classes in {train_dir}")
    print(f"[INFO] Balancing to {target} images per class …\n")

    balanced = Path("data/balanced")

    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        out      = balanced / cls_name
        out.mkdir(parents=True, exist_ok=True)

        imgs = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png"))
        if not imgs:
            continue

        if len(imgs) > target:
            imgs = random.sample(imgs, target)

        count = 0
        for img_path in tqdm(imgs, desc=f"  {cls_name:8s} (orig)", leave=False):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            img = cv2.resize(img, config.IMG_SIZE)
            cv2.imwrite(str(out / f"orig_{count}.jpg"), img)
            count += 1

        aug_idx = 0
        while count < target:
            src = cv2.imread(str(random.choice(imgs)), cv2.IMREAD_GRAYSCALE)
            if src is None: continue
            src = cv2.resize(src, config.IMG_SIZE)
            for a in augment(src):
                if count >= target: break
                cv2.imwrite(str(out / f"aug_{aug_idx}.jpg"), a)
                count += 1; aug_idx += 1

        print(f"  {cls_name:10s} → {count} images")

    print("\n[INFO] Splitting into train / val / test …")
    _split(balanced, config.TRAIN_DIR, config.VAL_DIR, config.TEST_DIR)
    return True


def _split(src, train_out, val_out, test_out, val=0.15, test=0.10):
    for cls_dir in Path(src).iterdir():
        if not cls_dir.is_dir(): continue
        imgs = list(cls_dir.glob("*.jpg"))
        random.shuffle(imgs)

        n  = len(imgs)
        nt = int(n * test)
        nv = int(n * val)

        splits = {
            train_out : imgs[nt+nv:],
            val_out   : imgs[nt:nt+nv],
            test_out  : imgs[:nt]
        }
        for base, split_imgs in splits.items():
            out = Path(base) / cls_dir.name
            out.mkdir(parents=True, exist_ok=True)
            for p in split_imgs:
                shutil.copy(p, out / p.name)

        print(f"    {cls_dir.name:10s}  "
              f"train={len(splits[train_out])}  "
              f"val={len(splits[val_out])}  "
              f"test={len(splits[test_out])}")


def verify():
    sample_cls = list(Path(config.TRAIN_DIR).iterdir())[0]
    imgs = list(sample_cls.glob("*.jpg"))
    if imgs:
        img = cv2.imread(str(imgs[0]), cv2.IMREAD_GRAYSCALE)
        print(f"\n[✓] Sample image shape: {img.shape} — class: {sample_cls.name}")


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 3 — BALANCING, AUGMENTATION & SPLITTING")
    print("=" * 55)
    ok = preprocess(target=1500)
    if ok:
        verify()
        print("\n[✓] Done! Now run: python step4_train.py")
