"""
step5_evaluate.py
------------------
Evaluates the trained sign language model.

Outputs:
  • Confusion matrix heatmap
  • Per-class accuracy bar chart
  • Classification report (precision, recall, F1)
  • Overall test accuracy

Run:
    python step5_evaluate.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

os.makedirs("models", exist_ok=True)


def evaluate():
    if not Path(config.MODEL_PATH).exists():
        print("[ERROR] Model not found. Run step4_train.py first.")
        return

    print("[INFO] Loading model …")
    model = load_model(config.MODEL_PATH)

    test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        config.TEST_DIR,
        target_size=config.IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    class_names = list(test_gen.class_indices.keys())
    print(f"[INFO] Evaluating on {test_gen.samples} test images …")

    y_pred = np.argmax(model.predict(test_gen, verbose=1), axis=1)
    y_true = test_gen.classes

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n── Overall Metrics ─────────────────────────────────")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print("────────────────────────────────────────────────────")
    print("\n── Per-Class Report ────────────────────────────────")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Confusion matrix (A-Z only for readability)
    letter_idx = [i for i, n in enumerate(class_names) if len(n) == 1]
    letter_names = [class_names[i] for i in letter_idx]

    if letter_idx:
        mask = np.isin(y_true, letter_idx)
        yt_l = y_true[mask]
        yp_l = y_pred[mask]
        # Remap to 0..N
        remap = {old: new for new, old in enumerate(letter_idx)}
        yt_l  = np.array([remap.get(v, 0) for v in yt_l])
        yp_l  = np.array([remap.get(v, 0) for v in yp_l])
        cm    = confusion_matrix(yt_l, yp_l)

        fig, ax = plt.subplots(figsize=(16, 13))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=letter_names, yticklabels=letter_names, ax=ax,
                    annot_kws={"size": 7})
        ax.set_title("Confusion Matrix (A–Z Letters)", fontsize=13, fontweight="bold")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig("models/confusion_matrix.png", dpi=130)
        plt.show(); plt.close()
        print("[✓] Saved → models/confusion_matrix.png")

    # Per-class accuracy bar
    per_cls = [accuracy_score(y_true[y_true==i], y_pred[y_true==i])
               if (y_true==i).sum() > 0 else 0 for i in range(len(class_names))]

    colors = ["#378ADD" if len(n)==1 else "#EF9F27" for n in class_names]

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(class_names, per_cls, color=colors, edgecolor="#444", lw=0.5)
    ax.set_ylim(0, 1.12)
    ax.set_title("Per-Class Accuracy (A–Z + special classes)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.tick_params(axis='x', rotation=60, labelsize=9)
    for i, v in enumerate(per_cls):
        ax.text(i, v+0.01, f"{v:.0%}", ha="center", fontsize=7, rotation=70)
    plt.tight_layout()
    plt.savefig("models/per_class_accuracy.png", dpi=130)
    plt.show(); plt.close()
    print("[✓] Saved → models/per_class_accuracy.png")

    # Save metrics
    np.save("models/eval_metrics.npy", {
        "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1,
        "classes": class_names,
        "per_class": dict(zip(class_names, per_cls))
    })
    print("[✓] Saved → models/eval_metrics.npy")
    print("\n[✓] Done! Now run: streamlit run app.py")


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 5 — MODEL EVALUATION")
    print("=" * 55)
    evaluate()
