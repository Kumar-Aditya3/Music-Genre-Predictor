# 🎵 Music Genre Classification using Deep Learning

## 📌 Project Overview

This project automatically classifies music tracks into different genres using a Deep Learning model. Audio files are processed to extract Mel Spectrogram images, which are then used to fine-tune a MobileNetV2 CNN. Results are served through an animated web interface.

**Dataset:** MTG-Jamendo (55,000 tracks, 195 tags, ~229 GB mel-spectrograms)  
**Models:** MobileNetV2 with Transfer Learning + Custom CNN + Transformer + YAMNet embeddings  
**UI:** Animated Flask Web App (drag & drop → waveform → genre chart)

---

## 🚀 Features

- Automatic music genre prediction from MP3/WAV/OGG/FLAC files
- Mel Spectrogram feature extraction with z-score normalization
- MobileNetV2 transfer learning with two-phase fine-tuning
- Custom 4-block CNN baseline (trained from scratch)
- Transformer (ViT-style) baseline on spectrograms
- YAMNet embeddings + classifier (pretrained audio model)
- Data augmentation (time-stretch, pitch-shift, Gaussian noise)
- Side-by-side model comparison metrics (accuracy, F1, training time)
- Animated web UI with waveform visualizer and genre probability chart
- Model selector to compare predictions from different architectures
- Fully modular pipeline — each stage independently runnable
- Detailed explanation docs for every module in `docs/`

---

## 🛠️ Technologies Used

- **Python 3.10+**
- **TensorFlow / Keras** — Model training and inference
- **Librosa** — Audio loading and Mel Spectrogram extraction
- **Flask** — Web server and REST API
- **NumPy, Pandas, Scikit-learn** — Data processing and splitting
- **Matplotlib, Seaborn** — Evaluation visualization
- **WaveSurfer.js** — Browser audio waveform rendering
- **Chart.js** — Animated genre probability bar chart

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download MTG-Jamendo Mel-Spectrograms (229 GB)
```bash
cd /path/to/mtg-repo
python scripts/download/download.py --dataset raw_30s --type melspecs --from mtg-fast /path/to/output
```

### 3. Train a Model
```bash
python scripts/train.py --model mobilenetv2   # MobileNetV2 transfer learning
python scripts/train.py --model custom        # Custom 4-block CNN
python scripts/train.py --model transformer   # Vision Transformer
python scripts/train.py --model yamnet        # YAMNet embeddings classifier
```

### 4. Evaluate
```bash
python scripts/evaluate.py --model mobilenetv2
python scripts/compare_models.py              # Generate comparison report
```

### 5. Launch Web UI
```bash
python app/app.py
```
Open `http://localhost:5000` in your browser.

---

## 📊 Pipeline Stages

| Stage | Script | Output |
|---|---|---|
| 1 | Download mel-spectrograms | `mtg_melspecs/data/` (229 GB) |
| 2 | `train.py` | `outputs/model_*.keras` |
| 3 | `evaluate.py` | `outputs/confusion_matrix_*.png` + metrics |
| 4 | `compare_models.py` | `outputs/comparison.csv` + `outputs/comparison.md` |
| 5 | `app.py` | Web UI at `http://localhost:5000` |

---

## 📚 Documentation

Every module has a dedicated explanation file in `docs/` covering:
1. **Code Walkthrough** — what each function does and why
2. **Theory** — the ML/DSP concepts that motivated the design

Start with [`docs/train.md`](docs/train.md) for transfer learning theory.

---

## 👨‍💻 Author

**Vishal Prajapati and Kumar Aditya**

Data Science | Artificial Intelligence | Machine Learning
