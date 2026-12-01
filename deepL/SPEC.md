# LD2410 HAR — Deep Learning Spec

- **Classes (5):** `standing` (0), `static` (1), `panting` (2), `walking` (3), `punching` (4)
- **Window Tensor:** `(B, 2, 20, 9) float32` — Channel 0: `m0..m8` (moving), Channel 1: `s0..s8` (static), `T=20` (~2 s at 10 Hz), `G=9` gates. No rolling-mean smoothing.

## Milestone 1 — Data Collection, Windowing & Leak-Free Split
- Record ≥5 separate sessions per class (3 train / 1 val / 1 test), ~25 s each (250 rows), varying distance, angle, and action intensity.
- Slice each recording independently into `(N, 2, 20, 9) float32` windows and normalize (`/ 100.0` or train-split z-score).
- Split strictly by recording file (zero session overlap across train/val/test).
- **Verify:** Per-class range–time heatmaps in `debug_out/` + `pytest` for tensor shapes, dtypes, and zero session leakage.

## Milestone 2 — Classical Baseline (Optional)
- Evaluate `ExtraTreesClassifier` (4 `Detection_Distance` features from `notebooks/processing.ipynb`) on the exact same session split.
- **Verify:** Test accuracy / macro-F1 and confusion matrix saved to `debug_out/`.

## Milestone 3 — Tiny 2D-CNN (PyTorch)
- Train a lightweight 2D-CNN (~5k–30k params) over `(B, 2, 20, 9)` with class-weighted cross-entropy, AdamW, and early stopping on val macro-F1.
- **Verify:** Train/val loss & F1 curves + test confusion matrix in `debug_out/`, plus `pytest` forward-pass shape check.

## Milestone 4 — 1D-CNN + GRU Comparison & MLflow (Optional)
- Train a `1D-CNN + GRU` on the same split and compare against the 2D-CNN in MLflow.
- **Verify:** Logged MLflow run comparison + challenger confusion matrix in `debug_out/`.

## Milestone 5 — Model Export & Latency Check
- Export the best model to ONNX (or TorchScript) for `live.py` (`deque(maxlen=20)`).
- **Verify:** `pytest` numerical parity check against PyTorch (`allclose`) + single-window inference latency benchmark (<10 ms).
