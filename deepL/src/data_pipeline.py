from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("standing", "static", "panting", "walking", "punching")
LABEL_MAP = {name: idx for idx, name in enumerate(CLASSES)}
M_COLS = [f"m{i}" for i in range(9)]
S_COLS = [f"s{i}" for i in range(9)]


def load_recording_windows(
    csv_path: Path, window_size: int = 20, stride: int = 1
) -> np.ndarray:
    """Load one CSV and slice into normalized range-time windows.

    Returns:
        windows: (N, 2, 20, 9) float32 in [0.0, 1.0]
    """
    df = pd.read_csv(csv_path)
    n = len(df)
    # TODO: extract M_COLS -> (R, 9) float32 and S_COLS -> (R, 9) float32
    channel1 = df[M_COLS].to_numpy(dtype='float32')
    channel2 = df[S_COLS].to_numpy(dtype='float32')
    # TODO: stack along channel axis -> (2, R, 9) float32 and divide by 100.0
    stacked_chl = np.stack((channel1,channel2))
    stacked_chl = stacked_chl/100.0
    # TODO: slice sliding windows over R with window_size & stride -> (N, 2, 20, 9) float32
    n_win = (n-window_size)//stride + 1
    windows = []
    for i in range(n_win):
        start = i*stride
        window = stacked_chl[:,start:start+window_size,:]
        windows.append(window)
    images = np.stack(windows)
    return images
    




def split_sessions(
    dataset_dir: Path,
    train_takes: tuple[int, ...] = (1, 2, 3),
    val_takes: tuple[int, ...] = (4,),
    test_takes: tuple[int, ...] = (5,),
) -> dict[str, list[tuple[Path, int]]]:
    """Map split name ('train', 'val', 'test') to list of (csv_path, label_id)."""
    # TODO: verify train/val/test take indices are disjoint
    st1 = set(train_takes)
    st2 = set(val_takes)
    st3 = set(test_takes)
    if (st1 & st2) or (st2 & st3) or (st1 & st3):
        raise ValueError
    # TODO: for each class in CLASSES, build (dataset_dir / cls / f"take_{idx:02d}.csv", LABEL_MAP[cls])
    splits = {
        'train':[],
        'val':[],
        'test':[]
    }
    for cls in CLASSES:
        for idx in train_takes:
            take_path = dataset_dir / cls / f"take_{idx:02d}.csv"
            if not take_path.is_file():
                raise FileNotFoundError
            splits['train'].append((take_path,LABEL_MAP[cls]))
        for idx in val_takes:
            take_path = dataset_dir / cls / f"take_{idx:02d}.csv"
            if not take_path.is_file():
                raise FileNotFoundError
            splits['val'].append((take_path,LABEL_MAP[cls]))
        for idx in test_takes:
            take_path = dataset_dir / cls / f"take_{idx:02d}.csv"
            if not take_path.is_file():
                raise FileNotFoundError
            splits['test'].append((take_path,LABEL_MAP[cls]))
    # TODO: verify each path exists before returning
    return splits


def build_split_arrays(
    items: list[tuple[Path, int]], window_size: int = 20, stride: int = 1
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (X, y, session_ids) for one split.

    Returns:
        X: (N_total, 2, 20, 9) float32
        y: (N_total,) int64
        session_ids: length N_total list of '<class>/<take>' strings
    """
    window_list = []
    label_list = []
    session_ids = []
    # TODO: loop over (csv_path, label) in items
    for csv_path,label in items:
        session_id = f"{csv_path.parent.name}/{csv_path.stem}"
    # TODO: get windows (N_i, 2, 20, 9) float32 and labels (N_i,) int64
        windows = load_recording_windows(csv_path,window_size,stride)
        n = len(windows)
        labels = np.full((n,),label,dtype='int64')
        ids = [session_id]*n
        session_ids.extend(ids)
        window_list.append(windows)
        label_list.append(labels)
    # TODO: concatenate into X: (N_total, 2, 20, 9) float32 and y: (N_total,) int64
    X = np.concatenate(window_list)
    y = np.concatenate(label_list)
    return X,y,session_ids