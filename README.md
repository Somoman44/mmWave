# mmWave Human Activity Recognition (HAR) using LD2410

This repository contains a lightweight, end-to-end pipeline to classify human activities in real-time using the HLK-LD2410 24GHz mmWave radar sensor. By extracting macro- and micro-movement signatures from distance and energy gates, the system differentiates between standing, walking, panting, punching, and completely static environments.

### 💡 Why I Built This
The goal of this project was to explore non-invasive ambient sensing for smart homes and medical emergency detection. While traditional computer vision (cameras) can track human activity, they introduce severe privacy concerns in a household setting. I wanted to see if a cheap, highly accessible sensor like the HLK-LD2410 could serve as a viable, privacy-preserving proof of concept for classifying human states using edge machine learning.

### 🛠️ Technical Challenges & Lessons Learned

1. **UART Hardware Interface:** Setting up stable serial communication with the sensor using USB-to-TTL hardware was an initial hurdle, requiring careful debugging of baud rates and pin configurations.
2. **Binary Data Parsing:** Decoding the sensor's raw binary engineering-mode packets stream was highly complex. I resolved this by leveraging Python-based serial streams to smoothly parse frame headers and extract accurate energy gate arrays.
3. **Feature Selection & Engineering:** Identifying which features would actually give the model high separability required extensive research. Standard distance data wasn't enough, which led me to dive into frequency-domain feature engineering (Spectral Centroids) to successfully isolate micro-movements like heavy breathing/panting.
4. **Model Architecture & Overfitting:** With a small session-based dataset (3 training takes per class), picking a neural architecture with enough capacity to learn subtle radar signatures for several epochs before overfitting was tricky. Moving from `Tiny2DCNN` (14,517 params) to the more compact `CNN1DGRU` (8,325 params) alongside `Dropout(0.25)`, class-weighted cross-entropy, and early stopping on validation macro-F1 helped achieve steady learning (val loss bottoming around epochs 7–8) and better generalization on unseen takes.
5. **Real-Time Pipeline Latency:** Migrating from offline notebook training to live inference introduced strict timing constraints. While the live script successfully runs predictions on a rolling buffer, optimizing latency and handling edge-case signal noise remains an ongoing, iterative challenge.

---

## 📡 Hardware & Sensor Dynamics

The HLK-LD2410 is a Frequency-Modulated Continuous-Wave (FMCW) radar operating at 24GHz. Instead of relying on raw distance alone, it tracks objects across distinct **distance gates (bins)**.

![LD2410 sensor](./classical_ml/images/sensor.png)

* **Distance:** Calculated via the beat frequency (the difference between the transmitted and received swept-frequency signals).
* **Micro vs. Macro Movements:** The sensor isolates moving energy (large physical displacements like walking) from static energy (micro-movements like breathing or chest walls moving while panting) by measuring phase shifts via the Doppler effect.

### Supported Activity Classes
1. **Standing:** Upright but stationary human presence.
2. **Static:** Completely empty room or zero human motion.
3. **Panting:** Heavy breathing, isolating micro-motion signatures.
4. **Walking:** Continuous physical displacement across distance gates.
5. **Punching:** High-acceleration, rapid, sudden movements.

---

## ⚙️ Architecture & Pipeline

The deep learning pipeline in `deepL/` moves directly from raw per-gate radar energy tensors to end-to-end neural sequence classification, with a leak-free session-based split (`take_01..03` train, `take_04` val, `take_05` test).

> **Shared Deep Learning Input / Output Contract**
> - **Input:** `(B, 2, 20, 9) float32` — `C=2` channels (`m0..m8` moving, `s0..s8` static), `T=20` time steps (~2 s at 10 Hz), `G=9` range gates, normalized to `[0.0, 1.0]` (`/ 100.0`).
> - **Output:** `(B, 5) float32` — raw class logits (`standing=0`, `static=1`, `panting=2`, `walking=3`, `punching=4`).

### 1. Data Windowing & Leak-Free Split (`deepL/src/data_pipeline.py`, `deepL/src/dataset.py`)
Each recorded CSV session (~25 s, 5 takes per class) is sliced independently with a sliding window of **20 time steps** (stride `1`) into `(N, 2, 20, 9) float32` tensors without rolling-mean smoothing. Sessions are split strictly by file (`take_01..03` train, `take_04` val, `take_05` test) so zero windows leak across splits.

### 2. Model Architectures

#### Classical Baseline (`ExtraTreesClassifier` — 90 trees, depth 10)
For benchmarking on the exact same session split (`deepL/notebooks/baseline_extratrees.ipynb`), the classical baseline reduces a 1D `Detection_Distance` window of length `T=20` into 4 hand-crafted summary features (`velocity`, `std`, `acceleration`, and FFT spectral `centroid`) and aggregates votes across 90 randomized decision trees.

![ExtraTrees Baseline Architecture](./deepL/assets/extratrees_baseline_architecture.svg)

#### Tiny 2D-CNN (`Tiny2DCNN` — 14,517 params)
Treats each `(2, 20, 9)` radar window like a 2-channel 2D image (time × range gate). Three `3×3` convolutional blocks (`Conv2d → BatchNorm2d → ReLU`) extract joint spatio-temporal patterns, downsampling via `MaxPool2d(2)` in the first two blocks and collapsing spatially with `AdaptiveAvgPool2d((1, 1))` before `Dropout(0.25) → Linear(32, 5)`.

![Tiny 2D-CNN Architecture](./deepL/assets/tiny_2d_cnn_architecture.svg)

| Stage | Layer(s) | Output Shape | Params |
| --- | --- | --- | ---: |
| Input | Moving + static range–time window | `(B, 2, 20, 9)` | — |
| Conv Block 1 | `Conv2d(2→16, k=3, p=1)` → `BN` → `ReLU` → `MaxPool2d(2)` | `(B, 16, 10, 4)` | 336 |
| Conv Block 2 | `Conv2d(16→32, k=3, p=1)` → `BN` → `ReLU` → `MaxPool2d(2)` | `(B, 32, 5, 2)` | 4,704 |
| Conv Block 3 | `Conv2d(32→32, k=3, p=1)` → `BN` → `ReLU` → `AdaptiveAvgPool2d(1,1)` | `(B, 32, 1, 1)` | 9,312 |
| Head | `Flatten` → `Dropout(0.25)` → `Linear(32→5)` | `(B, 5)` | 165 |
| **Total** | | | **14,517** |

#### 1D-CNN + GRU (`CNN1DGRU` — 8,325 params)
Separates local feature extraction from temporal sequence modeling using nearly half the parameters of `Tiny2DCNN`. It flattens the 2×9 range gates into 18 channels `(B, 18, 20)`, encodes short-range transitions (~0.3 s) with `Conv1d(18→32, k=3, p=1) → BN1d → ReLU`, and feeds the resulting 20-step sequence into a 1-layer many-to-one `GRU(32→32)`. Only the final hidden state **`h₂₀` (`h_n[-1]`)** is passed to `Dropout(0.25) → Linear(32, 5)`.

![1D-CNN + GRU Many-to-One Architecture](./deepL/assets/cnn1d_gru_many_to_one_architecture.svg)

| Stage | Layer(s) | Output Shape | Params |
| --- | --- | --- | ---: |
| Input | Moving + static range–time window | `(B, 2, 20, 9)` | — |
| Flatten Gates | `permute(0,1,3,2)` → `reshape(B, 18, 20)` | `(B, 18, 20)` | — |
| 1D-CNN Encoder | `Conv1d(18→32, k=3, p=1)` → `BN1d` → `ReLU` | `(B, 32, 20)` | 1,824 |
| To Sequence | `permute(0, 2, 1)` | `(B, 20, 32)` | — |
| GRU (Many-to-One) | `GRU(32→32, num_layers=1)` → take `h_n[-1]` | `(B, 32)` | 6,336 |
| Head | `Dropout(0.25)` → `Linear(32→5)` | `(B, 5)` | 165 |
| **Total** | | | **8,325** |

### 3. Training & Experiment Tracking (`deepL/notebooks/cnn1d_gru_mlflow.ipynb`)
Both PyTorch architectures are trained with class-weighted cross-entropy, AdamW, and early stopping on validation macro-F1, with runs, parameters, and artifacts tracked in MLflow (`ld2410_har`).

### 4. Real-Time Inference (`deepL/src/live_dl.py`)
The live script loads the exported `deepL/models/cnn1d_gru.pt2` model via `torch.export.load`, buffers incoming `(2, 9)` moving/static frames inside a `collections.deque(maxlen=20)` at ~10 Hz, normalizes each window by `100.0`, and prints the predicted activity, softmax confidence, and inference latency in real time.

---

## 📊 Evaluation & Metrics

Evaluated on the same leak-free session split (`take_01..03` train, `take_04` val, `take_05` test):

| Model | Input | Params / Size | Best Epoch | Val Macro-F1 | Test Accuracy | Test Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ExtraTreesClassifier` (Baseline) | `(B, 4)` distance features | 90 trees (depth 10) | — | 0.301 | 0.457 | 0.415 |
| `Tiny2DCNN` | `(B, 2, 20, 9)` raw gates | 14,517 params | 7 | 0.564 | 0.756 | 0.755 |
| **`CNN1DGRU`** | `(B, 2, 20, 9)` raw gates | **8,325 params** | 8 | **0.572** | **0.786** | **0.782** |

`CNN1DGRU` outperforms both `Tiny2DCNN` (+3.0% accuracy, +2.7% macro-F1) and the `ExtraTreesClassifier` baseline (+32.9% accuracy, +36.7% macro-F1) while using 43% fewer trainable parameters than `Tiny2DCNN`.

### Range–Time Heatmaps
Sample normalized moving (`m0..m8`) and static (`s0..s8`) energy windows across all 5 classes (`deepL/debug_out/heatmaps.png`). Notice how dynamic classes (`walking`, `punching`) spread moving energy across gates over time, while `standing` and `panting` remain localized with distinct pulsing patterns.

![Per-Class Range-Time Heatmaps](./deepL/debug_out/heatmaps.png)

### Confusion Matrices

While the `ExtraTreesClassifier` baseline handles `static` perfectly (231/231), it struggles to separate subtle in-place motions (`standing`, `panting`, `punching`). Both deep learning models improve dramatically while keeping perfect `static` accuracy, with `CNN1DGRU` reducing `panting` and `walking` misclassifications further compared to `Tiny2DCNN`.

| ExtraTrees Baseline  | Tiny 2D-CNN  | 1D-CNN + GRU  |
| :---: | :---: | :---: |
| ![ExtraTrees Baseline Confusion Matrix](./deepL/debug_out/baseline_cm.png) | ![Tiny 2D-CNN Confusion Matrix](./deepL/debug_out/tiny_2d_cnn_cm.png) | ![CNN1D-GRU Confusion Matrix](./deepL/debug_out/cnn1d_gru_cm.png) |

### Training Curves (`CNN1DGRU`)
Loss and macro-F1 progression over 16 epochs on train vs. validation splits. Validation loss bottoms around epochs 7–8 and validation macro-F1 peaks near epoch 6 before mild overfitting sets in as training loss continues to fall.

![CNN1D-GRU Training Curves](./deepL/debug_out/cnn1d_gru_curves.png)

---

## 🚀 Getting Started

### Prerequisites
* Python 3.10+ (tested with 3.13)
* An HLK-LD2410 sensor connected via a USB-to-TTL serial adapter (e.g., CP2102) — required only for data collection and live inference

### Setup & Run Steps

```bash
# 1. Create and activate a virtual environment (optional, recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate

# 2. Install base dependencies and deep learning tooling
pip install -r requirements.txt
pip install torch mlflow pytest

# 3. Verify data pipeline, tensor shapes, zero session leakage, and live helpers
pytest deepL/tests/

# 4. (Optional) Regenerate per-class range–time heatmaps into deepL/debug_out/
python deepL/src/visualize.py

# 5. Train & compare models (outputs plots to deepL/debug_out/ and exports cnn1d_gru.pt2)
# Open and run deepL/notebooks/cnn1d_gru_mlflow.ipynb
# Optionally run baseline_extratrees.ipynb and tiny_cnn.ipynb

# 6. (Optional) Inspect MLflow experiment runs
mlflow ui --backend-store-uri sqlite:///deepL/mlflow.db

# 7. Run real-time inference (update PORT in deepL/src/live_dl.py if not COM3)
python deepL/src/live_dl.py
```

### Repository Layout
* `deepL/src/` — `data_pipeline.py`, `dataset.py`, `visualize.py`, and `live_dl.py`
* `deepL/notebooks/` — `baseline_extratrees.ipynb`, `tiny_cnn.ipynb`, and `cnn1d_gru_mlflow.ipynb`
* `deepL/models/` — exported `cnn1d_gru.pt2` model loaded via `torch.export.load`
* `deepL/tests/` — `test_data_pipeline.py` and `test_live_dl.py`
* `classical_ml/` — original classical ML pipeline (`data_extraction.py`, `notebooks/processing.ipynb`, `notebooks/training.ipynb`, and `live.py`)