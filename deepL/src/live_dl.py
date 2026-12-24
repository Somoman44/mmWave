import logging
import time
from collections import deque
from pathlib import Path

from LD2410 import LD2410
import numpy as np
import torch

from data_pipeline import CLASSES

logging.disable(logging.CRITICAL)

PORT = "COM3"
WINDOW_SIZE = 20
SAMPLE_INTERVAL = 0.1
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "cnn1d_gru.pt2"


def build_window_tensor(buffer: deque[np.ndarray]) -> torch.Tensor:
    """Convert a full deque of (2, 9) frames into a normalized model input.

    Args:
        buffer: length-20 deque of (2, 9) float32 arrays (row 0: moving, row 1: static).
    Returns:
        tensor: (1, 2, 20, 9) float32 in [0.0, 1.0]
    """
    # frames: (20, 2, 9) float32
    frames = np.stack(list(buffer), axis=0)
    # window: (2, 20, 9) float32 normalized to [0.0, 1.0]
    window = np.transpose(frames, (1, 0, 2)) / 100.0
    # batched: (1, 2, 20, 9) float32
    return torch.from_numpy(window).unsqueeze(0)


@torch.no_grad()
def predict_window(model: torch.nn.Module, x: torch.Tensor) -> tuple[str, float, float]:
    """Run single-window inference and return (label, confidence, latency_ms)."""
    t0 = time.perf_counter()
    # x: (1, 2, 20, 9) float32 -> logits: (1, 5) float32
    logits = model(x)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # probs: (5,) float32
    probs = torch.softmax(logits[0], dim=0)
    pred_idx = int(probs.argmax().item())
    confidence = float(probs[pred_idx].item())
    return CLASSES[pred_idx], confidence, latency_ms


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Exported model not found at {MODEL_PATH}. Export CNN1DGRU to TorchScript first."
        )

    model = torch.export.load(MODEL_PATH).module()

    # Warm up once so first displayed latency reflects steady-state inference
    _ = model(torch.zeros(1, 2, WINDOW_SIZE, 9, dtype=torch.float32))

    radar = LD2410(port=PORT)
    radar.enable_engineering_mode()
    radar.start()

    buffer: deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
    print(f"Loaded {MODEL_PATH.name} | Listening on {PORT} (Ctrl+C to stop)...")

    try:
        while True:
            info, moving_gates, static_gates = radar.get_data()
            if info and moving_gates and static_gates:
                # frame: (2, 9) float32 — channel 0: m0..m8, channel 1: s0..s8
                frame = np.stack(
                    (
                        np.asarray(moving_gates[:9], dtype=np.float32),
                        np.asarray(static_gates[:9], dtype=np.float32),
                    ),
                    axis=0,
                )
                buffer.append(frame)

                if len(buffer) == WINDOW_SIZE:
                    x_live = build_window_tensor(buffer)
                    label, conf, latency_ms = predict_window(model, x_live)
                    print(
                        f"Activity: {label:9s} | Conf: {conf:.2f} | Latency: {latency_ms:.2f} ms",
                        end="\r",
                        flush=True,
                    )
                else:
                    print(
                        f"Buffering window: {len(buffer):2d}/{WINDOW_SIZE}",
                        end="\r",
                        flush=True,
                    )

            time.sleep(SAMPLE_INTERVAL)
    except KeyboardInterrupt:
        print("\nStopping radar.")
    finally:
        radar.stop()


if __name__ == "__main__":
    main()
