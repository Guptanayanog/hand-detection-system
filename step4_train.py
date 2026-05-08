"""
step4_train.py
---------------
Trains a CNN on 64x64 grayscale ASL sign images.

Architecture:
  Input(64x64x1)
  → Conv32 x2 → MaxPool → Dropout
  → Conv64 x2 → MaxPool → Dropout
  → Conv128 x2 → MaxPool → Dropout
  → GlobalAvgPool → Dense(512) → Dropout
  → Dense(29, softmax)

Output:
  models/sign_language_model.h5

Run:
    python step4_train.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    BatchNormalization, GlobalAveragePooling2D, Input
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam

os.makedirs("models", exist_ok=True)


def build_model(num_classes: int) -> tf.keras.Model:
    """
    Custom CNN for 64x64 grayscale ASL hand sign images.
    """
    model = Sequential([
        Input(shape=(64, 64, 1)),

        # Block 1
        Conv2D(32, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(32, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2), Dropout(0.25),

        # Block 2
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2), Dropout(0.25),

        # Block 3
        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2), Dropout(0.3),

        # Classifier
        GlobalAveragePooling2D(),
        Dense(512, activation="relu"),
        BatchNormalization(), Dropout(0.4),
        Dense(num_classes, activation="softmax")
    ], name="SignLanguageCNN")

    model.compile(
        optimizer=Adam(config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def get_generators():
    train_aug = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2]
    )
    plain = ImageDataGenerator(rescale=1./255)
    kw = dict(
        target_size=config.IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical"
    )

    train = train_aug.flow_from_directory(config.TRAIN_DIR, shuffle=True,  **kw)
    val   = plain.flow_from_directory(config.VAL_DIR,   shuffle=False, **kw)
    test  = plain.flow_from_directory(config.TEST_DIR,  shuffle=False, **kw)
    return train, val, test


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Sign Language Model — Training History",
                 fontsize=13, fontweight="bold")

    for ax, key, label in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "loss",     "Loss")
    ]:
        ax.plot(history.history[key],          label="Train",
                color="#378ADD", linewidth=2)
        ax.plot(history.history[f"val_{key}"], label="Val",
                color="#D85A30", linewidth=2, linestyle="--")
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.legend(); ax.grid(alpha=0.3)
        if key == "accuracy":
            ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig("models/training_history.png", dpi=130)
    plt.show(); plt.close()
    print("[✓] Saved → models/training_history.png")


def train():
    if not Path(config.TRAIN_DIR).exists():
        print("[ERROR] Training data not found. Run step3_preprocess.py first.")
        return

    print("\n[INFO] Loading data generators …")
    train_gen, val_gen, test_gen = get_generators()

    print(f"  Train   : {train_gen.samples} images")
    print(f"  Val     : {val_gen.samples} images")
    print(f"  Test    : {test_gen.samples} images")
    print(f"  Classes : {train_gen.num_classes} → {list(train_gen.class_indices.keys())}")

    model = build_model(train_gen.num_classes)
    model.summary()

    callbacks = [
        ModelCheckpoint(config.MODEL_PATH, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=8,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=4, min_lr=1e-6, verbose=1)
    ]

    print(f"\n[INFO] Training for up to {config.EPOCHS} epochs …")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config.EPOCHS,
        callbacks=callbacks
    )

    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"\n[✓] Test Accuracy : {acc*100:.2f}%")
    print(f"[✓] Model saved   → {config.MODEL_PATH}")

    np.save(config.HISTORY_PATH, history.history)
    np.save("models/class_indices.npy", train_gen.class_indices)
    plot_history(history)

    print("\n[✓] Training complete! Now run: python step5_evaluate.py")


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 4 — MODEL TRAINING (ASL CNN)")
    print("=" * 55)
    gpu = len(tf.config.list_physical_devices("GPU")) > 0
    print(f"[INFO] GPU: {'Available ✓' if gpu else 'Not found — using CPU (slower)'}")
    train()
