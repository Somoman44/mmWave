from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_pipeline import CLASSES, build_split_arrays, split_sessions


def plot_class_heatmaps(
    X: np.ndarray, y: np.ndarray, out_path: Path, window_idx: int = 0
) -> None:
    """Save a 5x2 grid of (20, 9) range-time heatmaps (Moving vs Static) per class.

    Args:
        X: (N, 2, 20, 9) float32 in [0.0, 1.0]
        y: (N,) int64
        out_path: destination image path (e.g. deepL/debug_out/heatmaps.png)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(CLASSES), 2, figsize=(8, 12), constrained_layout=True)
    channel_names = ("Moving (m0..m8)", "Static (s0..s8)")
    im = None

    for cls_idx, cls_name in enumerate(CLASSES):
        # sample: (2, 20, 9) float32
        sample = X[y == cls_idx][window_idx]
        for ch_idx, ch_name in enumerate(channel_names):
            ax = axes[cls_idx, ch_idx]
            im = ax.imshow(
                sample[ch_idx],
                aspect="auto",
                vmin=0.0,
                vmax=1.0,
                cmap="viridis",
            )
            ax.set_title(f"{cls_name} — {ch_name}", fontsize=10)
            ax.set_xticks(range(9))
            if cls_idx == len(CLASSES) - 1:
                ax.set_xlabel("Range Gate (0..8)")
            if ch_idx == 0:
                ax.set_ylabel("Time Step (0..19)")

    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6, label="Normalized Energy")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    splits = split_sessions(root / "dataset")
    X_train, y_train, _ = build_split_arrays(splits["train"])
    plot_class_heatmaps(X_train, y_train, root / "debug_out" / "heatmaps.png")
