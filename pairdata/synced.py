"""Synchronised recordings (video + IMU CSVs + the video's own audio) -> windowed pairs.

Covers EPIC-KITCHENS-100 (GoPro accelerometer / gyroscope) and your own phone recordings.
Each pair is one time window: a video clip, the IMU samples in the same window, and the
audio in the same window. All three slots share rows, so any two form a modality pair.

    python -m pairdata.synced \
        --video data/raw/epic/P01/videos/P01_01.MP4 \
        --imu data/raw/epic/P01/meta_data/P01_01-accl.csv data/raw/epic/P01/meta_data/P01_01-gyro.csv \
        --time-col Milliseconds --time-unit ms --window 2.0 --stride 2.0 \
        --out data/prepared/epic_P01_01

Verify the CSV header of your download first (``head -1 file.csv``): the time column name
and the data columns differ between releases and logging apps. ``--imu-cols`` picks data
columns explicitly; by default every numeric column other than the time column is used.
``--imu-offset`` (seconds) is added to IMU time to align it with video time.
Run once per video, then ``python -m pairdata.merge`` to combine videos.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .io import write_info, write_meta
from .media import audio_track, clips_at, resample_series, video_info

UNIT = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def load_imu(paths, time_col: str, unit: str, cols, offset: float, hz: float):
    """Read one or more IMU CSVs, interpolate each onto one uniform grid, stack channels."""
    series = []
    for p in paths:
        df = pd.read_csv(p)
        if time_col not in df:
            raise KeyError(f"{p}: no column {time_col!r}; columns are {list(df.columns)}")
        t = df[time_col].to_numpy(float) * UNIT[unit] + offset
        use = cols or [c for c in df.columns if c != time_col and pd.api.types.is_numeric_dtype(df[c])]
        use = [c for c in use if c in df]
        series.append((t, df[use].to_numpy(float), [f"{Path(p).stem}:{c}" for c in use]))
    t0 = max(s[0].min() for s in series)
    t1 = min(s[0].max() for s in series)
    grid = np.arange(t0, t1, 1.0 / hz)
    data = np.concatenate([resample_series(t, v, grid) for t, v, _ in series], axis=1)
    names = [n for *_, ns in series for n in ns]
    return grid, data.astype(np.float32), names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--imu", nargs="*", default=[], help="IMU CSV file(s); omit for video-audio only")
    ap.add_argument("--time-col", default="Milliseconds")
    ap.add_argument("--time-unit", default="ms", choices=list(UNIT))
    ap.add_argument("--imu-cols", nargs="*", default=None)
    ap.add_argument("--imu-offset", type=float, default=0.0)
    ap.add_argument("--imu-hz", type=float, default=50.0)
    ap.add_argument("--window", type=float, default=2.0, help="seconds per pair")
    ap.add_argument("--stride", type=float, default=2.0, help="seconds between window starts")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--audio-rate", type=int, default=16000)
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = video_info(a.video)
    lo, hi = 0.0, info["duration"]
    imu = None
    if a.imu:
        grid, data, names = load_imu(a.imu, a.time_col, a.time_unit, a.imu_cols, a.imu_offset, a.imu_hz)
        lo, hi = max(lo, grid[0]), min(hi, grid[-1])
        imu = (grid, data, names)
    starts = np.arange(lo, hi - a.window, a.stride)
    if a.max_windows:
        starts = starts[: a.max_windows]
    if len(starts) == 0:
        raise SystemExit("no overlapping windows between video and IMU; check --imu-offset/--time-unit")
    print(f"{len(starts)} windows of {a.window}s from {Path(a.video).name}")

    slots = {}
    np.save(out / "video.npy", clips_at(a.video, starts, a.window, a.frames, a.size))
    slots["video"] = {"modality": "video", "format": "npy", "file": "video.npy"}
    if imu is not None:
        grid, data, names = imu
        L = int(round(a.window * a.imu_hz))
        idx = np.searchsorted(grid, starts)
        np.save(out / "imu.npy", np.stack([data[i: i + L] for i in idx]))
        slots["imu"] = {"modality": "imu", "format": "npy", "file": "imu.npy",
                        "channels": names, "hz": a.imu_hz}
    if not a.no_audio and info["has_audio"]:
        wav = audio_track(a.video, a.audio_rate)
        L = int(round(a.window * a.audio_rate))
        segs = []
        for s in starts:
            seg = wav[int(s * a.audio_rate):][:L]
            segs.append(np.pad(seg, (0, L - len(seg))))
        np.save(out / "audio.npy", np.stack(segs).astype(np.float32))
        slots["audio"] = {"modality": "audio", "format": "npy", "file": "audio.npy",
                          "sampling_rate": a.audio_rate}
    write_meta(out, pd.DataFrame({"seq": Path(a.video).stem, "t": starts}))
    write_info(out, f"synced:{Path(a.video).stem}", slots, window=a.window, stride=a.stride)
    print(f"wrote {len(starts)} pairs ({', '.join(slots)}) to {out}")


if __name__ == "__main__":
    main()
