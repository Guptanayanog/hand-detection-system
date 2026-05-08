"""
config.py — Central settings for Sign Language Detection System
"""

import cv2
from datetime import time as dtime

# ── Time Window ───────────────────────────────────────────────────────────────
START_TIME   = dtime(18, 0)    # 6:00 PM
END_TIME     = dtime(22, 0)    # 10:00 PM

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_DIR  = "data/raw"
TRAIN_DIR    = "data/train"
VAL_DIR      = "data/val"
TEST_DIR     = "data/test"
SAMPLES_DIR  = "samples"
MODEL_PATH   = "models/sign_language_model.h5"
HISTORY_PATH = "models/training_history.npy"
OUTPUT_DIR   = "output"

# ── Haar Cascade ──────────────────────────────────────────────────────────────
HAND_CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ── Model Settings ────────────────────────────────────────────────────────────
IMG_SIZE     = (64, 64)
BATCH_SIZE   = 32
EPOCHS       = 30
LEARNING_RATE= 0.001

# ── ASL Sign Classes (26 letters A-Z + SPACE + NOTHING) ──────────────────────
# Using ASL Alphabet Dataset from Kaggle
SIGN_CLASSES = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','space','nothing','del'
]
NUM_CLASSES  = len(SIGN_CLASSES)

# ── Known Words (formed from signs) ──────────────────────────────────────────
# These are words the model can spell out letter by letter
KNOWN_WORDS  = [
    "HELLO", "HELP", "LOVE", "GOOD",
    "NICE", "FINE", "OPEN", "SIGN"
]

# ── Sample Collection ─────────────────────────────────────────────────────────
SAMPLES_PER_CLASS = 50   # images captured per sign class during collection

# ── Detection ─────────────────────────────────────────────────────────────────
CONF_THRESHOLD    = 0.70   # minimum confidence to accept prediction
ROI_X, ROI_Y      = 100, 100
ROI_W, ROI_H      = 300, 300
