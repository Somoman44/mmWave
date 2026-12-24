from collections import deque
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_pipeline import CLASSES
from live_dl import MODEL_PATH, WINDOW_SIZE, build_window_tensor, predict_window


def test_build_window_tensor_contract() -> None:
    buf: deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
    for t in range(WINDOW_SIZE):
        moving = np.full(9, t, dtype=np.float32)
        static = np.full(9, 100.0 - t, dtype=np.float32)
        buf.append(np.stack((moving, static), axis=0))

    x = build_window_tensor(buf)
    assert x.shape == (1, 2, WINDOW_SIZE, 9)
    assert x.dtype == torch.float32
    assert torch.isclose(x[0, 0, 5, 0], torch.tensor(0.05))
    assert torch.isclose(x[0, 1, 5, 0], torch.tensor(0.95))


def test_exported_model_latency_and_output() -> None:
    assert MODEL_PATH.is_file(), f"Missing exported model: {MODEL_PATH}"
    model = torch.export.load(MODEL_PATH).module()
    x = torch.rand(1, 2, WINDOW_SIZE, 9, dtype=torch.float32)

    # Warm-up
    label, conf, _ = predict_window(model, x)
    assert label in CLASSES
    assert 0.0 <= conf <= 1.0

    # Latency benchmark (<10 ms average single-window CPU inference)
    runs = 100
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(x)
    avg_ms = (time.perf_counter() - t0) / runs * 1000.0
    assert avg_ms < 10.0, f"Average latency {avg_ms:.2f} ms exceeded 10 ms budget"
