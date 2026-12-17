from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_pipeline import (
    CLASSES,
    M_COLS,
    S_COLS,
    build_split_arrays,
    load_recording_windows,
    split_sessions,
)


def _make_synthetic_csv(path: Path, rows: int = 250, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    data = {col: rng.integers(0, 101, size=rows) for col in M_COLS + S_COLS}
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)


def test_load_recording_windows_contract(tmp_path: Path) -> None:
    csv_path = tmp_path / "take_01.csv"
    _make_synthetic_csv(csv_path, rows=250, seed=42)

    w1 = load_recording_windows(csv_path, window_size=20, stride=1)
    assert w1.shape == (231, 2, 20, 9)
    assert w1.dtype == np.float32
    assert 0.0 <= w1.min() and w1.max() <= 1.0

    w2 = load_recording_windows(csv_path, window_size=20, stride=2)
    assert w2.shape == (116, 2, 20, 9)
    assert np.array_equal(w2[1], w1[2])


def test_split_sessions_disjoint_and_missing(tmp_path: Path) -> None:
    for cls_idx, cls in enumerate(CLASSES):
        for take in range(1, 6):
            _make_synthetic_csv(tmp_path / cls / f"take_{take:02d}.csv", seed=cls_idx * 10 + take)

    splits = split_sessions(tmp_path)
    assert len(splits["train"]) == 15
    assert len(splits["val"]) == 5
    assert len(splits["test"]) == 5

    with pytest.raises(ValueError):
        split_sessions(tmp_path, train_takes=(1, 2, 3), val_takes=(3,), test_takes=(5,))

    (tmp_path / CLASSES[0] / "take_05.csv").unlink()
    with pytest.raises(FileNotFoundError):
        split_sessions(tmp_path)


def test_build_split_arrays_zero_leakage(tmp_path: Path) -> None:
    for cls_idx, cls in enumerate(CLASSES):
        for take in range(1, 6):
            _make_synthetic_csv(tmp_path / cls / f"take_{take:02d}.csv", seed=cls_idx * 10 + take)

    splits = split_sessions(tmp_path)
    seen_sessions: dict[str, set[str]] = {}

    for split_name, items in splits.items():
        X, y, sids = build_split_arrays(items, window_size=20, stride=1)
        expected_n = len(items) * 231
        assert X.shape == (expected_n, 2, 20, 9)
        assert X.dtype == np.float32
        assert y.shape == (expected_n,)
        assert y.dtype == np.int64
        assert len(sids) == expected_n
        assert set(y.tolist()) == {0, 1, 2, 3, 4}
        seen_sessions[split_name] = set(sids)

    assert seen_sessions["train"].isdisjoint(seen_sessions["val"])
    assert seen_sessions["train"].isdisjoint(seen_sessions["test"])
    assert seen_sessions["val"].isdisjoint(seen_sessions["test"])
