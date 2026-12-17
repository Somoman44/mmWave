import logging
import time
from pathlib import Path

from LD2410 import LD2410
import pandas as pd

logging.disable(logging.CRITICAL)

ACTIONS = ("standing", "static", "panting", "walking", "punching")
TAKES_PER_ACTION = 5
FRAMES_PER_TAKE = 250
WARMUP_SECONDS = 8
SAMPLE_INTERVAL = 0.1
PORT = "COM3"

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def record_take(radar: LD2410, num_frames: int = FRAMES_PER_TAKE) -> pd.DataFrame:
    """Collect exactly `num_frames` valid engineering-mode frames from the LD2410."""
    rows: list[dict[str, int]] = []
    max_attempts = num_frames * 3
    attempts = 0

    while len(rows) < num_frames and attempts < max_attempts:
        attempts += 1
        info, moving_gates, static_gates = radar.get_data()
        if info and moving_gates and static_gates:
            rows.append(
                {
                    "Status": info[0],
                    "Moving_Distance": info[1],
                    "Moving_Energy": info[2],
                    "Static_Distance": info[3],
                    "Static_Energy": info[4],
                    "Detection_Distance": info[5],
                    **{f"m{i}": moving_gates[i] for i in range(9)},
                    **{f"s{i}": static_gates[i] for i in range(9)},
                }
            )
        time.sleep(SAMPLE_INTERVAL)

    return pd.DataFrame(rows)


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    radar = LD2410(port=PORT)
    radar.enable_engineering_mode()
    radar.start()

    try:
        for action in ACTIONS:
            action_dir = DATASET_DIR / action
            action_dir.mkdir(parents=True, exist_ok=True)

            for take_idx in range(1, TAKES_PER_ACTION + 1):
                out_path = action_dir / f"take_{take_idx:02d}.csv"
                if out_path.exists():
                    choice = input(
                        f"[{action} {take_idx}/{TAKES_PER_ACTION}] {out_path.name} exists. "
                        "Overwrite? (y/N): "
                    ).strip().lower()
                    if choice != "y":
                        continue

                cmd = input(
                    f"\n[{action} {take_idx}/{TAKES_PER_ACTION}] "
                    "Press Enter to start (or 's' to skip take, 'q' to quit): "
                ).strip().lower()
                if cmd == "q":
                    return
                if cmd == "s":
                    continue

                print(f"Get ready ({WARMUP_SECONDS}s)...")
                time.sleep(WARMUP_SECONDS)

                print(f"Recording {FRAMES_PER_TAKE} frames (~{FRAMES_PER_TAKE * SAMPLE_INTERVAL:.0f}s)...")
                df = record_take(radar, FRAMES_PER_TAKE)
                df.to_csv(out_path, index=False)
                print(f"Saved {len(df)} rows -> {out_path}")
    finally:
        radar.stop()


if __name__ == "__main__":
    main()
