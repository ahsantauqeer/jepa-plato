"""UTD-MHAD (27 actions, 861 sequences) -> video / IMU pairs with action labels.

Download (about 1.1 GB + 5 MB) and unzip:
    https://personal.utdallas.edu/~kehtar/UTD-MAD/RGB.zip
    https://personal.utdallas.edu/~kehtar/UTD-MAD/Inertial.zip
Files are named ``a{action}_s{subject}_t{trial}_color.avi`` and ``..._inertial.mat`` (variable
``d_iner``: accel xyz + gyro xyz at 50 Hz). One pair = one whole sequence, resampled to a
fixed length so every sample has the same shape.

    python -m pairdata.utd_mhad --rgb data/raw/utd/RGB --inertial data/raw/utd/Inertial \
        --out data/prepared/utd_mhad
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .io import write_info, write_meta
from .media import clips_at, resample_series, video_info

PAT = re.compile(r"a(\d+)_s(\d+)_t(\d+)_inertial\.mat$")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--inertial", required=True)
    ap.add_argument("--imu-len", type=int, default=128, help="IMU samples per sequence after resampling")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", default="data/prepared/utd_mhad")
    a = ap.parse_args(argv)

    from scipy.io import loadmat

    rows, clips, imus = [], [], []
    # Search recursively: archive layouts differ between mirrors.
    avis = {p.name: p for p in Path(a.rgb).rglob("*_color.avi")}
    for mat in sorted(Path(a.inertial).rglob("*_inertial.mat")):
        m = PAT.search(mat.name)
        if not m:
            continue
        act, sub, tri = map(int, m.groups())
        avi = avis.get(mat.name.replace("_inertial.mat", "_color.avi"))
        if avi is None:
            print(f"skip {mat.name}: no matching _color.avi")
            continue
        x = loadmat(mat)["d_iner"].astype(np.float32)  # (L, 6)
        t = np.linspace(0, 1, len(x))
        imus.append(resample_series(t, x, np.linspace(0, 1, a.imu_len)))
        dur = video_info(str(avi))["duration"]
        clips.append(clips_at(str(avi), np.array([0.0]), dur, a.frames, a.size)[0])
        rows.append({"label": act - 1, "subject": sub, "trial": tri, "seq": f"s{sub}"})
        if len(rows) % 100 == 0:
            print(f"  {len(rows)} sequences")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "video.npy", np.stack(clips))
    np.save(out / "imu.npy", np.stack(imus).astype(np.float32))
    write_meta(out, pd.DataFrame(rows))
    write_info(out, "utd_mhad", {
        "video": {"modality": "video", "format": "npy", "file": "video.npy"},
        "imu": {"modality": "imu", "format": "npy", "file": "imu.npy",
                "channels": ["ax", "ay", "az", "gx", "gy", "gz"], "hz": None},
    }, n_classes=27)
    print(f"wrote {len(rows)} pairs to {out}")


if __name__ == "__main__":
    main()
