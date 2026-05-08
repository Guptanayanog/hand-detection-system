"""
collect_samples.py
-------------------
Captures your own hand sign images from webcam.
Run this to add YOUR OWN samples to the training data.

For each sign class:
  - A green box shows on screen (the ROI — Region of Interest)
  - Position your hand inside the box
  - Press SPACE to capture 50 images automatically
  - Press Q to quit

Usage:
    python collect_samples.py

Samples are saved to: samples/<CLASS_NAME>/
"""

import cv2
import os
import time
import numpy as np
from pathlib import Path
import config


def collect_samples_for_class(cap, class_name: str, save_dir: Path, count: int = 50):
    """Capture `count` images for one sign class."""
    save_dir.mkdir(parents=True, exist_ok=True)
    captured = 0

    print(f"\n  [{class_name}] Position your hand and press SPACE to capture")
    print(f"  Target: {count} images  |  Press Q to skip this class\n")

    while captured < count:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror for natural feel
        display = frame.copy()

        # Draw ROI box
        rx, ry, rw, rh = config.ROI_X, config.ROI_Y, config.ROI_W, config.ROI_H
        cv2.rectangle(display, (rx, ry), (rx+rw, ry+rh), (0, 255, 0), 2)

        # Status text
        cv2.putText(display, f"Class: {class_name}", (rx, ry - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, f"Captured: {captured}/{count}", (rx, ry - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
        cv2.putText(display, "SPACE = capture  |  Q = skip", (10, display.shape[0]-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Sign Sample Collector", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print(f"  Skipped {class_name}")
            break
        elif key == ord(' '):
            # Burst capture — take 50 images automatically
            print(f"  Capturing {count} images …")
            while captured < count:
                ret2, frame2 = cap.read()
                if not ret2:
                    break
                frame2 = cv2.flip(frame2, 1)
                roi    = frame2[ry:ry+rh, rx:rx+rw]
                roi    = cv2.resize(roi, config.IMG_SIZE)
                gray   = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

                filename = save_dir / f"{class_name}_{captured}.jpg"
                cv2.imwrite(str(filename), gray)
                captured += 1

                # Show progress
                progress = frame2.copy()
                cv2.rectangle(progress, (rx, ry), (rx+rw, ry+rh), (0, 200, 255), 2)
                cv2.putText(progress, f"Capturing: {captured}/{count}",
                            (rx, ry-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
                cv2.imshow("Sign Sample Collector", progress)
                cv2.waitKey(30)

            print(f"  [✓] {captured} images saved → {save_dir}")

    return captured


def run_collector():
    print("=" * 55)
    print("     SIGN LANGUAGE SAMPLE COLLECTOR")
    print("=" * 55)
    print("\nThis tool captures your own hand sign images.")
    print(f"Samples saved to: {config.SAMPLES_DIR}/\n")

    print("Which classes to collect?")
    print("1. Collect ALL classes (A-Z + space + nothing + del)")
    print("2. Select specific classes")
    choice = input("\nChoose [1/2]: ").strip()

    if choice == "1":
        classes = config.SIGN_CLASSES
    else:
        print(f"\nAvailable classes: {', '.join(config.SIGN_CLASSES)}")
        user_input = input("Enter class names separated by comma (e.g. A,B,C,HELLO): ").upper()
        classes = [c.strip() for c in user_input.split(",") if c.strip()]

    if not classes:
        print("[ERROR] No classes selected."); return

    count_per = int(input(f"\nImages per class (default {config.SAMPLES_PER_CLASS}): ").strip()
                    or config.SAMPLES_PER_CLASS)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam."); return

    print(f"\n[INFO] Starting collection for {len(classes)} class(es)")
    print("[INFO] Position your hand in the GREEN BOX → press SPACE to capture\n")

    total = 0
    for cls in classes:
        save_dir = Path(config.SAMPLES_DIR) / cls
        n = collect_samples_for_class(cap, cls, save_dir, count_per)
        total += n

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n[✓] Sample collection complete!")
    print(f"    Total images captured: {total}")
    print(f"    Location: {config.SAMPLES_DIR}/")
    print("\n[INFO] These samples will be merged with the Kaggle dataset during training.")
    print("[INFO] Now run: python step1_download_dataset.py")


if __name__ == "__main__":
    run_collector()
