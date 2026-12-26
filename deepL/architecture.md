# LD2410 HAR — Model Architecture Guide & Diagram Spec

This document specifies and illustrates the three models trained for 5-class human activity recognition (`standing`, `static`, `panting`, `walking`, `punching`) from HLK-LD2410 mmWave radar data: two PyTorch deep learning architectures (`Tiny2DCNN`, `CNN1DGRU`) and the classical baseline (`ExtraTreesClassifier`).

> **Shared Input / Output Contract (Deep Learning Models)**
> - **Input:** `(B, 2, 20, 9) float32` — `C=2` channels (`m0..m8` moving, `s0..s8` static), `T=20` time steps (~2 s at 10 Hz), `G=9` range gates.
> - **Output:** `(B, 5) float32` — raw class logits (`standing=0`, `static=1`, `panting=2`, `walking=3`, `punching=4`).

---

## 1. Tiny 2D-CNN (`Tiny2DCNN`)

**Source:** `notebooks/tiny_cnn.ipynb` · `notebooks/cnn1d_gru_mlflow.ipynb`  
**Trainable Parameters:** `14,517`

### Description
`Tiny2DCNN` treats each radar window `(2, 20, 9)` like a small **2-channel 2D image**, where height is time (`T=20`) and width is range gate (`G=9`). Three convolutional blocks with `3×3` kernels (`padding=1`), `BatchNorm2d`, and `ReLU` extract joint **spatio-temporal patterns** (e.g., energy moving across range gates over time for `walking`, or localized bursts for `punching`).

- The first two blocks apply `MaxPool2d(2)` to progressively downsample the time and range dimensions (`20×9 → 10×4 → 5×2`).
- The third block replaces max pooling with `AdaptiveAvgPool2d((1, 1))`, collapsing the entire spatial map into a single 32-element feature vector per sample.
- A lightweight classification head (`Flatten → Dropout(0.25) → Linear(32, 5)`) maps the pooled representation to raw class logits.

### Layer-by-Layer Shape Progression

| Stage | Layer(s) | Output Shape | Params |
| --- | --- | --- | ---: |
| Input | Moving + static range–time window | `(B, 2, 20, 9)` | — |
| Conv Block 1 | `Conv2d(2→16, k=3, p=1)` → `BN` → `ReLU` → `MaxPool2d(2)` | `(B, 16, 10, 4)` | 336 |
| Conv Block 2 | `Conv2d(16→32, k=3, p=1)` → `BN` → `ReLU` → `MaxPool2d(2)` | `(B, 32, 5, 2)` | 4,704 |
| Conv Block 3 | `Conv2d(32→32, k=3, p=1)` → `BN` → `ReLU` → `AdaptiveAvgPool2d(1,1)` | `(B, 32, 1, 1)` | 9,312 |
| Head | `Flatten` → `Dropout(0.25)` → `Linear(32→5)` | `(B, 5)` | 165 |
| **Total** | | | **14,517** |

### Diagram (Easy-to-Read Flow)

```mermaid
flowchart LR
    IN["Input\n(B, 2, 20, 9)\n2 ch × 20 t × 9 gates"]
    B1["Block 1\nConv2d 2→16 (3×3, p=1)\nBN + ReLU + MaxPool(2)\n(B, 16, 10, 4)"]
    B2["Block 2\nConv2d 16→32 (3×3, p=1)\nBN + ReLU + MaxPool(2)\n(B, 32, 5, 2)"]
    B3["Block 3\nConv2d 32→32 (3×3, p=1)\nBN + ReLU + AvgPool(1×1)\n(B, 32, 1, 1)"]
    HEAD["Head\nFlatten\nDropout(0.25)\nLinear 32→5"]
    OUT["Logits\n(B, 5)\n5 classes"]

    IN --> B1 --> B2 --> B3 --> HEAD --> OUT
```

---

## 2. 1D-CNN + GRU (`CNN1DGRU`)

**Source:** `notebooks/cnn1d_gru_mlflow.ipynb`  
**Trainable Parameters:** `8,325`

### Description
`CNN1DGRU` separates **local feature extraction** from **temporal sequence modeling**, using nearly half as many parameters as `Tiny2DCNN` (`8,325` vs `14,517`).

1. **Spatial Flattening (`Permute + Reshape`):** Each time step's moving (`m0..m8`) and static (`s0..s8`) gate readings are combined into a single 18-channel vector (`2 × 9 = 18`), turning the window into a multivariate time series `(B, 18, 20)`.
2. **1D-CNN Encoder:** A single `Conv1d(18 → 32, k=3, padding=1) → BatchNorm1d(32) → ReLU` slides across the time axis while preserving sequence length (`T=20`). This captures short-range motion transitions (3 consecutive samples ≈ 0.3 s) across all 9 gates at once.
3. **Unwrapped GRU (Many-to-One):** After permuting to `(B, 20, 32)` (`batch_first=True`), a 1-layer `GRU(input_size=32, hidden_size=32)` processes the 20 encoded time steps sequentially (`e_1 … e_20`). Each cell updates the hidden state `h_t` using the current step's feature vector `e_t` and the previous state `h_{t-1}` (starting from `h_0 = 0`). Intermediate states `h_1 … h_19` are **discarded** — only the final hidden state **`h_20` (`h_n[-1]`)** is passed forward (**many-to-one**).
4. **Classification Head:** `Dropout(0.25) → Linear(32, 5)` converts the final summary state `h_20` into the 5 class logits.

### Layer-by-Layer Shape Progression

| Stage | Layer(s) | Output Shape | Params |
| --- | --- | --- | ---: |
| Input | Moving + static range–time window | `(B, 2, 20, 9)` | — |
| Flatten Gates | `permute(0,1,3,2)` → `reshape(B, 18, 20)` | `(B, 18, 20)` | — |
| 1D-CNN Encoder | `Conv1d(18→32, k=3, p=1)` → `BN1d` → `ReLU` | `(B, 32, 20)` | 1,824 |
| To Sequence | `permute(0, 2, 1)` | `(B, 20, 32)` | — |
| GRU (Many-to-One) | `GRU(32→32, num_layers=1)` → take `h_n[-1]` | `(B, 32)` | 6,336 |
| Head | `Dropout(0.25)` → `Linear(32→5)` | `(B, 5)` | 165 |
| **Total** | | | **8,325** |

### Diagram (1D-CNN + Unwrapped Many-to-One GRU)

```mermaid
flowchart LR
    subgraph CNN["1D Convolutional Encoder"]
        direction LR
        IN["Input\n(B, 2, 20, 9)"]
        FLAT["Permute + Reshape\n(B, 18, 20)\n2×9 gates = 18 ch"]
        CONV["Conv1d 18→32 (k=3, p=1)\nBN1d + ReLU\n(B, 32, 20)"]
        PERM["Permute\n(B, 20, 32)\n20 steps × 32 feats"]
        IN --> FLAT --> CONV --> PERM
    end

    subgraph GRU["Unwrapped GRU (Many-to-One, T = 20)"]
        direction LR
        H0(("h₀ = 0"))
        G1["GRU\nt = 1\n(e₁)"]
        G2["GRU\nt = 2\n(e₂)"]
        DOTS["…\nt = 3..19\n…"]
        G20["GRU\nt = 20\n(e₂₀)"]
        H0 --> G1 -->|"h₁ (unused)"| G2 -->|"h₂ (unused)"| DOTS -->|"h₁₉ (unused)"| G20
    end

    subgraph HEAD["Classification Head"]
        direction LR
        HN["Last State h₂₀\n(B, 32)"]
        CLS["Dropout(0.25)\nLinear 32→5"]
        OUT["Logits\n(B, 5)\n5 classes"]
        HN --> CLS --> OUT
    end

    PERM --> G1
    PERM --> G2
    PERM --> G20
    G20 -->|"h₂₀ = h_n[-1]"| HN
```

---

## 3. Extra Trees Classifier (`ExtraTreesClassifier`) — Classical Baseline

**Source:** `notebooks/baseline_extratrees.ipynb`  
**Hyperparameters:** `n_estimators=90`, `max_depth=10`, `random_state=42`

### Description
`ExtraTreesClassifier` (Extremely Randomized Trees) is the classical ML baseline. Unlike the deep learning models, it does **not** consume the raw 18-channel moving/static gate tensors `(2, 20, 9)`. Instead, it takes a 1D `Detection_Distance` window of length `T=20` (~2 s at 10 Hz) and reduces it to **4 hand-crafted summary features**:

| Feature | Definition | What It Captures |
| --- | --- | --- |
| `velocity` | `mean(np.diff(w))` | Average rate of distance change (1st difference) |
| `std` | `np.std(w)` | Overall distance spread / jitter within the window |
| `acceleration` | `mean(np.diff(w, n=2))` | Average curvature / sudden motion change (2nd difference) |
| `centroid` | Spectral centroid of `abs(fft(w))[:N//2]` | Dominant frequency region of periodic motion |

The classifier trains an ensemble of **90 randomized decision trees** (each capped at `max_depth=10`). Each tree independently evaluates random split thresholds on subsets of the 4 features and outputs a class vote; the ensemble aggregates the 90 votes into a final class prediction.

Because `Detection_Distance` discards per-gate energy profiles (`m0..m8`, `s0..s8`), the baseline handles coarse distance classes reasonably well (`walking`, `static`) but struggles to separate subtle in-place motions (`standing` vs `panting` vs `punching`).

### Diagram (Feature Extraction + Ensemble Voting)

```mermaid
flowchart LR
    IN["Detection_Distance\nWindow w\n(B, 20)"]
    subgraph FEAT["Hand-Crafted Features (N, 4)"]
        direction TB
        F1["velocity\nmean(diff(w))"]
        F2["std\nstd(w)"]
        F3["acceleration\nmean(diff²(w))"]
        F4["centroid\nFFT spectral centroid"]
    end
    subgraph ENS["ExtraTrees Ensemble (90 Trees, max_depth=10)"]
        direction TB
        T1["Tree 1\n(random splits)"]
        T2["Tree 2\n(random splits)"]
        TD["⋮"]
        T90["Tree 90\n(random splits)"]
    end
    VOTE["Majority Vote /\nMean Probabilities\n(B, 5)"]
    OUT["Predicted Class\n0..4"]

    IN --> F1 & F2 & F3 & F4
    F1 & F2 & F3 & F4 --> T1 & T2 & T90
    T1 & T2 & T90 --> VOTE --> OUT
```

---

## 4. Side-by-Side Comparison

Results on the same leak-free session split (`take_01..03` train, `take_04` val, `take_05` test). Deep learning metrics are from MLflow experiment `ld2410_har` (`notebooks/cnn1d_gru_mlflow.ipynb`); baseline metrics are from `notebooks/baseline_extratrees.ipynb`:

| Model | Input | Params / Size | Best Epoch | Val Macro-F1 | Test Accuracy | Test Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ExtraTreesClassifier` | `(B, 4)` distance features | 90 trees (depth 10) | — | 0.301 | 0.457 | 0.415 |
| `Tiny2DCNN` | `(B, 2, 20, 9)` raw gates | 14,517 params | 7 | 0.564 | 0.756 | 0.755 |
| `CNN1DGRU` | `(B, 2, 20, 9)` raw gates | **8,325 params** | 8 | **0.572** | **0.786** | **0.782** |

> *Note:* In 5-fold leave-one-take-out cross-validation (`GroupKFold`), `ExtraTreesClassifier` achieves **0.420 ± 0.052** mean accuracy and **0.358 ± 0.049** mean macro-F1 across all 5 takes.

---

## 5. Diagram Design Goals

When rendering these architectures for slides or documentation:
1. Keep **tensor shapes visible** at every arrow/block transition (especially the `18×20` gate flattening and `32×20 → 20×32` permute).
2. In the `CNN1DGRU` diagram, clearly visually distinguish **discarded intermediate hidden states** (`h₁..h₁₉`, e.g., dashed/muted arrows) from the **kept final state** (`h₂₀`, solid/highlighted) to emphasize the **many-to-one** design.
3. Group layers cleanly into logical stages (**Input → Feature Extractor → Temporal Summary → Head → Logits**) for readability.
