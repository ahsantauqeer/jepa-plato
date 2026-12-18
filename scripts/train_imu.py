"""Train the small IMU encoder (JEPA-style or SimCLR) on unlabelled IMU windows.

    python scripts/train_imu.py --data data/prepared/epic --objective jepa   --out checkpoints/imu_jepa.pt
    python scripts/train_imu.py --data data/prepared/epic --objective simclr --out checkpoints/imu_simclr.pt

Only the anchor-pool rows are used for training when --exclude-test is set (default), with
the same split seed and test size as the sweep, so the encoder never sees test windows.
Smoke-test on CPU with --epochs 2 before a paid GPU run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bridge.sweep import split  # noqa: E402
from encoders.imu import train  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="prepared dataset with an imu slot")
    ap.add_argument("--objective", choices=["jepa", "simclr"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--test-size", type=int, default=1000)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--block-seconds", type=float, default=None,
                    help="match a config that uses split: block (e.g. 30)")
    ap.add_argument("--include-test", action="store_true",
                    help="train on all windows (only acceptable for self-supervised pretraining "
                         "if you state it; default excludes the sweep's test rows)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    w = np.load(Path(a.data) / "imu.npy")
    if not a.include_test:  # same split rule as the sweep, so test windows stay unseen
        groups = None
        if a.block_seconds:
            import pandas as pd

            from bridge.sweep import time_blocks

            groups = time_blocks(pd.read_csv(Path(a.data) / "meta.csv"), a.block_seconds)
        pool, _ = split(len(w), min(a.test_size, len(w) // 3), a.split_seed, groups)
        w = w[pool]
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training {a.objective} on {w.shape} windows, device {device}")
    ck = train(w, a.objective, epochs=a.epochs, batch=a.batch, lr=a.lr, dim=a.dim, depth=a.depth,
               device=device)
    ck["train_rows"] = len(w)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
