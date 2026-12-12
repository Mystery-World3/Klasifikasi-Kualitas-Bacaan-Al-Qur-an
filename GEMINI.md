# GEMINI.md — Project Documentation & Instructions

## Project Overview

**Tahsin AI (Klasifikasi Kualitas Bacaan Al-Qur'an)** is an automated audio classification system designed to assess the quality of Quranic recitation (Tahsin) into five canonical evaluation categories. The project serves as an undergraduate thesis (*Skripsi*) in Computer Science (*Teknik Informatika*) at Universitas Darussalam Gontor by **Muhammad Mishbahul Muflihin**.

The core methodology employs a **Two-Stage Semi-Supervised Contrastive Learning (SSCL)** framework with a **ResNet-18** convolutional backbone trained on **Log Mel Spectrograms** derived from audio recordings of Surah Maryam (ayat 1–10).

### Recitation Quality Classes

| Class Index | Label | Indonesian Description | English Translation |
|:---:|:---|:---|:---|
| `0` | **MUMTAZ** | Kualitas bacaan sangat baik | Excellent / Outstanding |
| `1` | **JAYYID_JIDDAN** | Kualitas bacaan sangat baik dengan kesalahan relatif minim | Very Good |
| `2` | **JAYYID** | Kualitas bacaan baik namun masih memerlukan perhatian pada detail tajwid | Good |
| `3` | **MAQBUL** | Kualitas bacaan cukup dan masih memerlukan latihan | Acceptable / Fair |
| `4` | **RASIB** | Kualitas bacaan memerlukan peningkatan dan bimbingan lebih lanjut | Needs Improvement |

### Core Tech Stack

- **Language:** Python 3.8+
- **Deep Learning Framework:** PyTorch, Torchvision, Torchaudio
- **Audio Processing:** Librosa, SoundFile, Audiomentations, NumPy, SciPy
- **Data & Evaluation:** Scikit-learn, Pandas, OpenPyXL
- **Visualization:** Matplotlib, Seaborn
- **Application & Serving:** Streamlit, Hugging Face Hub (`huggingface_hub`)
- **Remote Model Repository:** `Mysteryworld3/quran-recitation-classifier` (checkpoint: `classifier_seed_82.pth`)

---

## Architectural & Methodological Design

### 1. Audio Processing Pipeline

1. **Audio Resampling:** Audio is loaded or converted to mono at a fixed sample rate of **22,050 Hz**.
2. **Chunking / Duration Normalization:** Audio is processed in **3-second windows** (`Config.N_SAMPLES = 66,150`). Shorter audio is zero-padded; longer audio is split into contiguous 3-second chunks.
3. **Log Mel Spectrogram:**
   - FFT window size (`n_fft`): `2048`
   - Hop length (`hop_length`): `512`
   - Mel filter banks (`n_mels`): `64`
   - Frequency range: `f_min = 20 Hz`, `f_max = 8000 Hz`
   - Decibel scale: Log-mel conversion via `librosa.power_to_db(ref=np.max)`
   - Normalization: Min-max scaled to `[0.0, 1.0]`
4. **Input Tensor Resize:** Bilinear interpolation to fixed dimensions: `(1, 64, 64)` tensor representing `[channels, mel_bins, time_frames]`.

### 2. Two-Stage Semi-Supervised Contrastive Learning

```
[ Unlabeled Audio ] ──────> [ Augmentations ] ──────> [ ResNet-18 (1-ch) ] ──────> [ Projection Head ] ──> NT-Xent Loss
 (Stage 1 Pretrain)           (Shift + Noise)            (Identity FC)                (256 -> 128)

[ Labeled Audio ]   ────────────────────────────────> [ Pretrained ResNet ] ─────> [ Classifier Head ] ──> Weighted CE Loss
 (Stage 2 Finetune)                                       (1-ch Backbone)            (Dropout + 5 FC)
```

- **Stage 1 (Self-Supervised Contrastive Pre-training):**
  - Unlabeled audio chunks are augmented using temporal shifting (`torch.roll`) and Gaussian noise.
  - Generates two views ($x_i, x_j$) passed through the ResNet-18 backbone and an MLP projection head (`Linear(512, 256) -> ReLU -> Linear(256, 128)`).
  - Optimized via **NT-Xent Loss** (Normalized Temperature-scaled Cross Entropy Loss, $\tau = 0.5$).
- **Stage 2 (Supervised Fine-Tuning):**
  - ResNet-18 backbone loaded from the Stage 1 pre-trained encoder.
  - Projection head replaced with a classification head: `nn.Sequential(nn.Dropout(p=0.5), nn.Linear(512, 5))`.
  - Trained on labeled splits using **Weighted Cross-Entropy Loss** (`class_weights = [2.5, 2.0, 1.5, 1.0, 1.0]`) to counteract class imbalance.
  - Learning rate scheduled via `ReduceLROnPlateau` monitoring validation accuracy.

### 3. Inference & Aggregation Pipeline

For full recitation audio evaluation:
1. Audio is loaded at 22,050 Hz and segmented into non-overlapping 3-second chunks.
2. For each chunk, a Log Mel Spectrogram `(1, 64, 64)` is generated and passed to `ContrastiveModel(mode='finetune')`.
3. Softmax probabilities across all 5 classes are computed per chunk.
4. Final classification is determined by **averaging class probabilities across all chunks** (mean pooling), outputting the top class and confidence score.

---

## Directory Structure

```text
project_skripsi sscl/
│
├── src/                               # Core library modules
│   ├── __init__.py
│   ├── config.py                      # Global configuration, hyperparameters, seed definitions
│   ├── model.py                       # ContrastiveModel definition (ResNet-18 backbone + heads)
│   ├── dataset.py                     # PyTorch Datasets (Pretrain, FineTune, SplitFineTune)
│   ├── loss.py                        # Vectorized NT-Xent Loss implementation
│   └── utils.py                       # AudioUtil (loading, chunking, mel-spectrogram, resizing)
│
├── ssl_baseline/                      # Baseline semi-supervised comparative experiments
│   ├── __init__.py
│   ├── train_ssl.py                   # SSL baseline training
│   ├── train_semi_supervised.py       # Semi-supervised fine-tuning baseline
│   └── evaluate_ssl.py                # Evaluation script for baseline models
│
├── prepare_dataset.py                 # Precomputes raw WAV files into cached .pt tensors
├── split_dataset.py                   # Stratified dataset split generator across 5 seeds
├── train_stage1_contrasive.py         # Stage 1: Contrastive pre-training across seeds
├── train.py                           # Stage 2: Supervised fine-tuning across seeds
├── evaluate_model.py                  # Multi-seed test evaluation & confusion matrix exporter
│
├── predict.py                         # CLI tool for single-file audio inference (auto-downloads model)
├── app_demo.py                        # Streamlit web interface with interactive visualizations
│
├── plot_history.py                    # Plots loss/accuracy training curves from CSV logs
├── plot_embeddings.py                 # Extracts embeddings & visualizes via t-SNE
├── generate_assets.py                 # Generates publication figures & tables for thesis Chapter 4
├── spectrogram.py                     # Generates privacy-safe sample Log-Mel Spectrogram plot
│
├── requirements.txt                   # Project dependencies
├── readme.md                          # Repository documentation (Indonesian)
├── .gitignore                         # Git ignore configurations
└── GEMINI.md                          # AI agent instructional context
```

### Generated / Dynamic Directories (Ignored in Git)

- `data/`: Raw audio files structured as `data/Label/<CLASS>/*.wav` and `data/unlabeled/*.wav`.
- `precomputed_labeled/` & `precomputed_unlabeled/`: Generated `.pt` spectrogram tensors.
- `splits/`: JSON split files per seed (`splits/seed_42.json`, etc.).
- `models/`: Saved model checkpoints (`encoder_seed_<seed>.pth`, `classifier_seed_<seed>.pth`).
- `history/`: Training history CSV files (`history_stage1.csv`, `history_stage2.csv`).
- `results/`: Test evaluation summaries (`summary_result.csv`).
- `figures/`: Generated confusion matrices, learning curves, and t-SNE diagrams.

---

## Key Files & Modules

### `src/config.py`
Centralized settings class `Config` and seed setter `set_seed(seed)`:
- Seeds: `SEEDS = [42, 52, 62, 72, 82]` (Default: `42`, Deployment: `82`).
- Audio: `SAMPLE_RATE = 22050`, `DURATION = 3`, `N_MELS = 64`, `N_FFT = 2048`, `HOP_LENGTH = 512`.
- Training: `BATCH_SIZE = 16`, `LEARNING_RATE = 1e-4`, `EPOCHS_PRETRAIN = 30`, `EPOCHS_FINETUNE = 30`, `EARLY_STOPPING_PATIENCE = 3`.
- Auto-detects Kaggle environments (`/kaggle/input` vs local `data/`).

### `src/model.py`
Defines `ContrastiveModel(num_classes=5, mode="finetune", pretrained=True)`:
- Replaces `backbone.conv1` with `nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)` to process single-channel spectrograms.
- `mode="pretrain"` outputs from `projection_head` (128-dimensional embedding).
- `mode="finetune"` outputs from `classifier_head` (5 logits with `Dropout(0.5)`).

### `src/dataset.py`
- `ContrastivePretrainDataset`: Loads unlabeled precomputed `.pt` tensors and returns two stochastic views with time-shift and noise augmentations.
- `SplitFineTuneDataset`: Loads labeled `.pt` tensors based on split JSON files (`splits/seed_{seed}.json`) for train, validation, or test modes.

### `src/loss.py`
Vectorized `NTXentLoss` calculating cosine similarity across positive and negative pairs scaled by temperature $\tau = 0.5$.

### `src/utils.py`
`AudioUtil` static helpers for audio loading, time shifting, noise augmentation, mel-spectrogram calculation, and bilinear interpolation to `64x64`.

---

## Setup & Execution Workflows

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (cmd/PowerShell):
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 2. Running Inference

#### Streamlit Web Application
```bash
streamlit run app_demo.py
```
- Automatically downloads `classifier_seed_82.pth` from Hugging Face Hub if not present locally.
- Allows WAV upload, audio playback, chunk-by-chunk inspection, confidence metrics, and spectrogram display.

#### CLI Single Audio Prediction
```bash
python predict.py --audio "path/to/sample.wav"
```

### 3. Full Training & Evaluation Pipeline

To reproduce the research experiments from raw data:

1. **Precompute Features:**
   ```bash
   python prepare_dataset.py
   ```
   *Converts raw audio in `data/` into normalized `(1, 64, 64)` `.pt` tensors in `precomputed_labeled/` and `precomputed_unlabeled/`.*

2. **Generate Stratified Splits (70% train / 15% val / 15% test across 5 seeds):**
   ```bash
   python split_dataset.py
   ```

3. **Stage 1 — Contrastive Pre-Training:**
   ```bash
   python train_stage1_contrasive.py
   ```
   *Outputs `models/encoder_seed_{seed}.pth` and `history/history_stage1.csv`.*

4. **Stage 2 — Fine-Tuning Classifier:**
   ```bash
   python train.py
   ```
   *Loads pre-trained encoders and outputs `models/classifier_seed_{seed}.pth` and `history/history_stage2.csv`.*

5. **Model Evaluation on Test Sets:**
   ```bash
   python evaluate_model.py
   ```
   *Evaluates each seed model on its corresponding test split, outputs metrics to `results/summary_result.csv` and confusion matrices to `figures/`.*

6. **Generate Research Figures & Visualizations:**
   ```bash
   python plot_history.py       # Loss & accuracy curves
   python plot_embeddings.py    # t-SNE latent representations
   python generate_assets.py    # Bab 4 publication assets & summary tables
   python spectrogram.py        # Privacy-safe sample spectrogram
   ```

---

## Development Conventions & Guidelines

### Audio Preprocessing Constraints
- **Strictly Preserve Preprocessing Parameters:** Never alter `SAMPLE_RATE = 22050`, `N_MELS = 64`, `N_FFT = 2048`, `HOP_LENGTH = 512`, or `DURATION = 3` when modifying inference or evaluation code. Changing these invalidates pre-trained ResNet weights.
- **Grayscale 1-Channel Input:** The ResNet-18 `conv1` expects a single channel `[B, 1, 64, 64]`. Do not convert spectrograms to 3-channel RGB.
- **Bilinear Resizing:** Mel spectrograms must be interpolated to `(64, 64)` using `align_corners=False`.

### Experimental Consistency & Reproducibility
- **5-Seed Canonical Standard:** Any benchmark or retraining should execute across all 5 seeds (`[42, 52, 62, 72, 82]`) using `src.config.set_seed()`.
- **Deployment Seed Selection:** The production/demo checkpoint is `classifier_seed_82.pth`, selected purely based on validation performance to prevent test data leakage.
- **Kaggle vs. Local Paths:** Be aware that training scripts like `train.py` and `train_stage1_contrasive.py` may reference `/kaggle/working/precomputed_*`. When running locally, ensure paths resolve to `Config.PRECOMPUTED_LABELED` and `Config.PRECOMPUTED_UNLABELED` or create symbolic links.

### Data Privacy & Git Hygiene
- **Subject Privacy in Audio Files:** Dataset filenames contain participant and reciter identifiers. **Never print, plot, log, or expose individual participant names** in generated figures, documentation, or public repositories (see note in `spectrogram.py`).
- **Git Tracking:** Audio files (`data/`), precomputed tensors (`*.pt`), model checkpoints (`models/`, `*.pth`), and experimental metrics (`results/`, `history/`, `figures/`) are ignored by `.gitignore` and must never be staged or committed to git.
