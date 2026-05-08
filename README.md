# 🤟 Sign Language Detection System — CNN + Streamlit

ML system that recognizes ASL (American Sign Language) hand signs in real time.

---

## Features
- **Image upload** — upload a sign photo → get prediction
- **Real-time webcam** — live sign detection with green ROI box
- **Word Builder** — upload letters one by one to spell known words
- **Known words** — HELLO, HELP, LOVE, GOOD, NICE, FINE, OPEN, SIGN
- **Time restricted** — only active between **6:00 PM – 10:00 PM**
- **Sample collection** — capture your own hand signs from webcam
- **Model metrics** dashboard (training history, confusion matrix)

---

## Pipeline

| Step | Script | Description |
|------|--------|-------------|
| 0 | `collect_samples.py` | Capture your own hand sign images from webcam |
| 1 | `step1_download_dataset.py` | Download ASL Alphabet dataset from Kaggle |
| 2 | `step2_data_analysis.py` | Class distribution + sample image analysis |
| 3 | `step3_preprocess.py` | Balance, augment, split dataset |
| 4 | `step4_train.py` | Train CNN model |
| 5 | `step5_evaluate.py` | Confusion matrix, F1, per-class accuracy |
| 6 | `streamlit run app.py` | Launch Streamlit GUI |

---

## Dataset

| Dataset | Source | Classes | Images |
|---------|--------|---------|--------|
| **ASL Alphabet** | [Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) | 29 (A-Z + space + nothing + del) | ~87,000 real hand photos |

---

## Setup

```bash
git clone https://github.com/<username>/sign-language-detection.git
cd sign-language-detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Kaggle API Key
1. kaggle.com → Settings → API → Create New Token
2. Place `kaggle.json` at `C:\Users\<you>\.kaggle\kaggle.json`

---

## Run Order

```bash
python collect_samples.py          # optional: capture your own signs
python step1_download_dataset.py   # download ASL dataset
python step2_data_analysis.py
python step3_preprocess.py
python step4_train.py
python step5_evaluate.py
streamlit run app.py               # opens at localhost:8501
```

---

## Model Architecture

```
Input(64×64×1 grayscale)
→ Conv32 → Conv32 → BN → MaxPool → Dropout
→ Conv64 → Conv64 → BN → MaxPool → Dropout
→ Conv128 → Conv128 → BN → MaxPool → Dropout
→ GlobalAvgPool → Dense(512) → BN → Dropout
→ Dense(29, softmax)
```

---

## Time Restriction
System operates only **6:00 PM – 10:00 PM**. Configured in `config.py`:
```python
START_TIME = dtime(18, 0)   # 6:00 PM
END_TIME   = dtime(22, 0)   # 10:00 PM
```
