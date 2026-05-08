"""
step2_data_analysis.py
-----------------------
Analyzes the ASL dataset:
  - Class distribution bar chart
  - Sample images grid per class
  - Image size distribution
  - Dataset summary statistics

Run:
    python step2_data_analysis.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2
from pathlib import Path
import config

os.makedirs("models", exist_ok=True)


def find_train_dir():
    """Locate the training directory regardless of extraction structure."""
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


def analyze_dataset():
    train_dir = find_train_dir()
    if train_dir is None:
        print("[ERROR] Dataset not found. Run step1_download_dataset.py first.")
        return None

    classes = sorted([f for f in train_dir.iterdir() if f.is_dir()],
                     key=lambda x: x.name)
    class_info = {}
    for cls in classes:
        imgs = list(cls.glob("*.jpg")) + list(cls.glob("*.png"))
        if imgs:
            class_info[cls.name] = imgs

    total = sum(len(v) for v in class_info.values())
    print(f"\n── ASL Dataset Summary ─────────────────────────────")
    print(f"  Total images : {total}")
    print(f"  Classes      : {len(class_info)}")
    print(f"  Per class    : ~{total//max(len(class_info),1)} images")
    print(f"  Location     : {train_dir}")
    print(f"────────────────────────────────────────────────────")

    # Color: letters = blue, special = amber
    colors = []
    for cls in class_info.keys():
        if cls.upper() in [c for c in config.SIGN_CLASSES if len(c) > 1]:
            colors.append("#EF9F27")  # amber for special
        else:
            colors.append("#378ADD")  # blue for letters

    # Class distribution
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("ASL Sign Language Dataset Analysis", fontsize=14, fontweight="bold")

    cls_names  = list(class_info.keys())
    cls_counts = [len(v) for v in class_info.values()]

    axes[0].bar(cls_names, cls_counts, color=colors, edgecolor="#444", linewidth=0.6)
    axes[0].set_title("Class Distribution (Images per Sign)", fontweight="bold")
    axes[0].set_ylabel("Number of Images")
    axes[0].tick_params(axis='x', rotation=70, labelsize=8)
    axes[0].axhline(y=np.mean(cls_counts), color='red', linestyle='--',
                    linewidth=1, label=f"Mean: {np.mean(cls_counts):.0f}")
    axes[0].legend()

    # Image size distribution (sample 200)
    widths, heights = [], []
    all_imgs = [img for imgs in class_info.values() for img in imgs]
    sample   = np.random.choice(all_imgs, min(200, len(all_imgs)), replace=False)

    for img_path in sample:
        img = cv2.imread(str(img_path))
        if img is not None:
            h, w = img.shape[:2]
            heights.append(h); widths.append(w)

    axes[1].hist2d(widths, heights, bins=20, cmap="Blues")
    axes[1].set_title("Image Size Distribution (W × H)", fontweight="bold")
    axes[1].set_xlabel("Width (px)"); axes[1].set_ylabel("Height (px)")

    plt.tight_layout()
    plt.savefig("models/dataset_analysis.png", dpi=130)
    plt.show(); plt.close()
    print("[✓] Saved → models/dataset_analysis.png")

    # Sample images grid (A-Z + special)
    show_classes = list(class_info.keys())[:29]
    ncols = 6
    nrows = (len(show_classes) + ncols - 1) // ncols

    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(14, nrows * 2.5))
    fig2.suptitle("ASL Dataset — Sample Images per Sign Class",
                  fontsize=13, fontweight="bold")

    for idx, cls in enumerate(show_classes):
        r, c = divmod(idx, ncols)
        ax   = axes2[r][c] if nrows > 1 else axes2[c]
        imgs = class_info[cls]
        img  = cv2.imread(str(np.random.choice(imgs)))
        if img is not None:
            img = cv2.cvtColor(cv2.resize(img, (100, 100)), cv2.COLOR_BGR2RGB)
            ax.imshow(img)
        ax.set_title(cls, fontsize=10, fontweight="bold",
                     color="#185FA5" if len(cls) == 1 else "#BA7517")
        ax.axis("off")

    # Hide empty subplots
    for idx in range(len(show_classes), nrows * ncols):
        r, c = divmod(idx, ncols)
        ax   = axes2[r][c] if nrows > 1 else axes2[c]
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("models/sample_sign_images.png", dpi=130, bbox_inches="tight")
    plt.show(); plt.close()
    print("[✓] Saved → models/sample_sign_images.png")

    return class_info, train_dir


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 2 — DATA LOADING & INITIAL ANALYSIS")
    print("=" * 55)
    result = analyze_dataset()
    if result:
        print("\n[✓] Analysis complete! Now run: python step3_preprocess.py")
