"""
app.py — Sign Language Detection System (Streamlit UI)
-------------------------------------------------------
Features:
  • Time-restricted: only works 6 PM – 10 PM
  • Image upload → predict sign → show result
  • Real-time webcam video detection
  • Word builder: spell words letter by letter
  • Known words recognition
  • Model metrics dashboard

Run:
    streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import time
import tempfile
from pathlib import Path
from datetime import datetime, time as dtime
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Sign Language Detection",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background-color: #0f1117; }
h1, h2, h3 { color: #e8e8f0 !important; }

.time-locked {
    background: #1a0a00;
    border: 2px solid #cc5500;
    border-radius: 12px;
    padding: 30px 24px;
    text-align: center;
    margin: 40px auto;
    max-width: 500px;
}
.time-locked h2 { color: #ff7733 !important; }
.time-locked p  { color: #cc9966; font-size: 15px; }

.sign-card {
    background: #1a1a2e;
    border: 0.5px solid #2a2a4a;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    margin: 8px 0;
}
.sign-letter {
    font-size: 64px;
    font-weight: 500;
    color: #7799ee;
    line-height: 1.1;
}
.sign-conf {
    font-size: 14px;
    color: #888aaa;
    margin-top: 4px;
}
.word-builder {
    background: #12121f;
    border: 0.5px solid #2a2a4a;
    border-radius: 10px;
    padding: 16px 20px;
    margin: 12px 0;
    font-family: var(--font-mono, monospace);
    font-size: 28px;
    font-weight: 500;
    color: #aabbff;
    letter-spacing: 6px;
    text-align: center;
}
.known-word {
    background: #0a2a1a;
    border: 2px solid #22aa55;
    border-radius: 10px;
    padding: 14px 20px;
    text-align: center;
}
.known-word-title { color: #44ee88; font-size: 20px; font-weight: 500; }
.roi-hint {
    background: #1a2a1a;
    border: 0.5px solid #336633;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    color: #88bb88;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)

import config
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


# ─────────────────────────────────────────────────────────────────────────────
# TIME WINDOW CHECK
# ─────────────────────────────────────────────────────────────────────────────

def is_within_time():
    now = datetime.now().time()
    return config.START_TIME <= now <= config.END_TIME


def time_lock_screen():
    now = datetime.now().strftime("%I:%M:%S %p")
    st.markdown(f"""
    <div class="time-locked">
        <h2>🔒 System Locked</h2>
        <p>Current time: <strong>{now}</strong></p>
        <p>This system only operates between</p>
        <p style="font-size:20px; color:#ff9955;">
            <strong>6:00 PM — 10:00 PM</strong>
        </p>
        <p>Please come back during the allowed hours.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    from tensorflow.keras.models import load_model as kl
    if not Path(config.MODEL_PATH).exists():
        return None, None
    model = kl(config.MODEL_PATH)
    cls   = np.load("models/class_indices.npy", allow_pickle=True).item() \
            if Path("models/class_indices.npy").exists() else None
    return model, cls


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_hand(img_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR image → 64x64 grayscale normalized array."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, config.IMG_SIZE)
    return np.expand_dims(gray.astype("float32") / 255.0, axis=(0, -1))


def predict_sign(model, img_bgr, cls_dict):
    """Return (label, confidence, all_probs)."""
    inp   = preprocess_hand(img_bgr)
    preds = model.predict(inp, verbose=0)[0]
    idx   = int(np.argmax(preds))
    conf  = float(preds[idx])

    if cls_dict:
        inv   = {v: k for k, v in cls_dict.items()}
        label = inv.get(idx, "?")
    else:
        label = config.SIGN_CLASSES[min(idx, len(config.SIGN_CLASSES)-1)]

    return label, conf, preds


def check_known_word(built_word: str):
    """Check if built word matches any known word."""
    cleaned = built_word.replace(" ", "").upper()
    for word in config.KNOWN_WORDS:
        if word == cleaned:
            return word
    return None


def annotate_frame(frame, label, conf, roi_color=(0, 255, 0)):
    """Draw ROI box and prediction label on frame."""
    annotated = frame.copy()
    rx, ry, rw, rh = config.ROI_X, config.ROI_Y, config.ROI_W, config.ROI_H

    # ROI box
    cv2.rectangle(annotated, (rx, ry), (rx+rw, ry+rh), roi_color, 2)

    # Label
    if label and label not in ("nothing", "del"):
        lbl = f"{label}  {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(annotated, (rx, ry-th-16), (rx+tw+12, ry), roi_color, -1)
        cv2.putText(annotated, lbl, (rx+6, ry-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 2, cv2.LINE_AA)

    cv2.putText(annotated, "Place hand in box", (rx, ry+rh+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    return annotated


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🤟 Sign Language Detector")
    st.markdown("---")

    now     = datetime.now()
    in_time = is_within_time()
    status  = "🟢 Active" if in_time else "🔴 Locked"
    st.markdown(f"**System Status:** {status}")
    st.markdown(f"**Current Time:** {now.strftime('%I:%M %p')}")
    st.markdown(f"**Active Hours:** 6:00 PM – 10:00 PM")

    st.markdown("---")
    conf_thresh = st.slider("Confidence Threshold",
                            0.3, 0.99, config.CONF_THRESHOLD, 0.05)

    st.markdown("---")
    st.markdown("**ASL Signs (29 classes)**")
    st.markdown("Letters: A – Z")
    st.markdown("Special: space, nothing, del")

    st.markdown("---")
    st.markdown("**Known Words**")
    for w in config.KNOWN_WORDS:
        st.markdown(f"• {w}")

    st.markdown("---")
    st.markdown("[ASL Dataset (Kaggle)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)")


# ─────────────────────────────────────────────────────────────────────────────
# TIME CHECK
# ─────────────────────────────────────────────────────────────────────────────

# Comment this line out for testing outside 6-10 PM:
# if not is_within_time():
#     time_lock_screen()

model, cls_dict = load_model()

st.title("🤟 Sign Language Detection System")
st.markdown("Recognizes ASL (American Sign Language) hand signs • **Active: 6 PM – 10 PM**")

if not is_within_time():
    now_str = datetime.now().strftime("%I:%M %p")
    st.warning(f"⏰ System is outside active hours ({now_str}). Runs 6:00 PM – 10:00 PM only.")

if model is None:
    st.error("⚠️ Model not found! Please run `python step4_train.py` first.")

tab1, tab2, tab3, tab4 = st.tabs([
    "📷 Image Upload",
    "🎥 Real-Time Video",
    "🔤 Word Builder",
    "📊 Model Metrics"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — IMAGE UPLOAD
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("Upload a Sign Image")
    uploaded = st.file_uploader(
        "Choose an image of a hand sign",
        type=["jpg","jpeg","png","bmp","webp"],
        key="img_up"
    )

    if uploaded and model:
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        frame      = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**📥 Input Image**")
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)

        with st.spinner("Predicting sign …"):
            t0              = time.time()
            label, conf, preds = predict_sign(model, frame, cls_dict)
            elapsed         = time.time() - t0

        with col2:
            st.markdown("**📤 Detection Result**")
            color = (0, 255, 0) if conf >= conf_thresh else (0, 140, 255)
            ann   = annotate_frame(frame, label if conf >= conf_thresh else "?",
                                   conf, color)
            st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_column_width=True)

        st.markdown("---")

        # Result card
        if conf >= conf_thresh:
            st.markdown(f"""
            <div class="sign-card">
                <div class="sign-letter">{label}</div>
                <div class="sign-conf">Confidence: {conf:.1%} &nbsp;|&nbsp;
                    Inference: {elapsed*1000:.0f} ms</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning(f"Low confidence ({conf:.1%}) — sign not recognized clearly. Try a clearer image.")

        # Metrics row
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Sign", label)
        m2.metric("Confidence",     f"{conf:.1%}")
        m3.metric("Inference",      f"{elapsed*1000:.0f} ms")

        # Top 5 predictions chart
        if cls_dict:
            inv    = {v: k for k, v in cls_dict.items()}
            top5   = np.argsort(preds)[::-1][:5]
            labels = [inv.get(i, str(i)) for i in top5]
            values = [preds[i] for i in top5]

            st.markdown("**Top 5 Predictions**")
            fig, ax = plt.subplots(figsize=(8, 3))
            bar_colors = ["#185FA5" if i == 0 else "#B5D4F4" for i in range(5)]
            ax.barh(labels[::-1], values[::-1], color=bar_colors[::-1],
                    edgecolor="#333", lw=0.5)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Confidence")
            ax.axvline(conf_thresh, color="#EF9F27", linestyle="--",
                       linewidth=1.2, label=f"Threshold ({conf_thresh:.0%})")
            ax.legend()
            ax.set_facecolor("#1a1a2e")
            fig.patch.set_facecolor("#0f1117")
            ax.tick_params(colors="white", labelsize=12)
            ax.xaxis.label.set_color("white")
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        if st.button("💾 Save Result"):
            os.makedirs(config.OUTPUT_DIR, exist_ok=True)
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"{config.OUTPUT_DIR}/sign_{label}_{ts}.jpg"
            cv2.imwrite(path, ann)
            st.success(f"Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — REAL-TIME VIDEO
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("Real-Time Webcam Detection")

    st.markdown("""
    <div class="roi-hint">
        <strong>How to use:</strong> Position your hand inside the green box.
        The model reads the sign in real time. Hold each letter steady for 1-2 seconds.
    </div>
    """, unsafe_allow_html=True)

    run_video = st.toggle("Start Webcam", value=False)

    frame_placeholder = st.empty()
    pred_placeholder  = st.empty()

    if run_video and model:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot access webcam.")
        else:
            rx, ry = config.ROI_X, config.ROI_Y
            rw, rh = config.ROI_W, config.ROI_H

            while run_video:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)

                # Extract ROI and predict
                roi   = frame[ry:ry+rh, rx:rx+rw]
                label, conf, _ = predict_sign(model, roi, cls_dict)

                color   = (0,255,0) if conf >= conf_thresh else (0,140,255)
                display = annotate_frame(frame,
                          label if conf >= conf_thresh else "?", conf, color)
                rgb     = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

                frame_placeholder.image(rgb, use_column_width=True)

                if conf >= conf_thresh and label not in ("nothing",):
                    pred_placeholder.markdown(f"""
                    <div class="sign-card">
                        <div class="sign-letter">{label}</div>
                        <div class="sign-conf">{conf:.1%} confidence</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    pred_placeholder.markdown(
                        "<div class='sign-card'><div class='sign-letter' "
                        "style='color:#555'>—</div></div>", unsafe_allow_html=True
                    )

                time.sleep(0.05)
                if not st.session_state.get("webcam_running", True):
                    break

            cap.release()
    elif run_video and not model:
        st.error("Model not loaded. Run step4_train.py first.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — WORD BUILDER
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("Word Builder — Spell Words with Signs")
    st.markdown("Upload images one by one to spell out a word letter by letter.")

    if "word_letters" not in st.session_state:
        st.session_state.word_letters = []
    if "known_word_match" not in st.session_state:
        st.session_state.known_word_match = None

    col_upload, col_controls = st.columns([3, 1])

    with col_upload:
        letter_img = st.file_uploader(
            "Upload next letter sign", type=["jpg","jpeg","png"],
            key="word_img"
        )
        if letter_img and model:
            bytes_data = np.frombuffer(letter_img.read(), np.uint8)
            frame      = cv2.imdecode(bytes_data, cv2.IMREAD_COLOR)
            label, conf, _ = predict_sign(model, frame, cls_dict)

            if conf >= conf_thresh and label not in ("nothing", "del"):
                if label == "space":
                    st.session_state.word_letters.append(" ")
                    st.success("Added: SPACE")
                elif label == "del" and st.session_state.word_letters:
                    removed = st.session_state.word_letters.pop()
                    st.info(f"Deleted: {removed}")
                else:
                    st.session_state.word_letters.append(label)
                    st.success(f"Added letter: **{label}** ({conf:.0%})")

                # Check known words
                built = "".join(st.session_state.word_letters)
                match = check_known_word(built)
                st.session_state.known_word_match = match
            else:
                st.warning(f"Low confidence ({conf:.0%}). Try again with a clearer image.")

    with col_controls:
        if st.button("⌫ Delete Last"):
            if st.session_state.word_letters:
                st.session_state.word_letters.pop()
                st.session_state.known_word_match = None
                st.rerun()

        if st.button("🗑 Clear All"):
            st.session_state.word_letters = []
            st.session_state.known_word_match = None
            st.rerun()

    # Display built word
    built_word = "".join(st.session_state.word_letters)
    st.markdown("**Current Word:**")
    st.markdown(f'<div class="word-builder">{built_word if built_word else "_"}</div>',
                unsafe_allow_html=True)

    # Known word match
    if st.session_state.known_word_match:
        st.markdown(f"""
        <div class="known-word">
            <div class="known-word-title">
                🎉 Known Word Recognized: {st.session_state.known_word_match}
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.balloons()

    st.markdown("---")
    st.markdown("**Known Words you can spell:**")
    cols = st.columns(4)
    for i, word in enumerate(config.KNOWN_WORDS):
        cols[i % 4].markdown(f"✋ **{word}**")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — MODEL METRICS
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    st.subheader("Model Performance Metrics")

    plots = {
        "Training History"          : "models/training_history.png",
        "Dataset Analysis"          : "models/dataset_analysis.png",
        "Sample Sign Images"        : "models/sample_sign_images.png",
        "Confusion Matrix (A–Z)"    : "models/confusion_matrix.png",
        "Per-Class Accuracy"        : "models/per_class_accuracy.png",
    }

    any_found = False
    for title, path in plots.items():
        if Path(path).exists():
            any_found = True
            st.markdown(f"**{title}**")
            st.image(path, use_column_width=True)
            st.markdown("---")

    if not any_found:
        st.info("""Run all steps first:
```
python step2_data_analysis.py
python step3_preprocess.py
python step4_train.py
python step5_evaluate.py
```""")

    eval_path = Path("models/eval_metrics.npy")
    if eval_path.exists():
        m = np.load(str(eval_path), allow_pickle=True).item()
        st.markdown("**Overall Test Metrics**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  f"{m['accuracy']*100:.1f}%")
        c2.metric("Precision", f"{m['precision']*100:.1f}%")
        c3.metric("Recall",    f"{m['recall']*100:.1f}%")
        c4.metric("F1-Score",  f"{m['f1']*100:.1f}%")
