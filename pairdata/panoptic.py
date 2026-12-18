"""CMU Panoptic Studio multi-view HD video -> prepared camera-A / camera-B frame pairs.

The HD cameras are hardware-synchronised, so frame i of every HD video in a sequence
shows the same instant: the cleanest "two observations of the same world state".

Get a sequence with the panoptic-toolbox scripts (github.com/CMU-Perceptual-Computing-Lab/panoptic-toolbox):
    ./scripts/getData.sh 171204_pose1 0 29      # 0 VGA, first 29 HD videos (pick fewer)
then
    python -m pairdata.panoptic --seq data/raw/panoptic/171204_pose1 --cams 00_00 00_15 --fps 1 \
        --out data/prepared/panoptic_pose1

Several --seq values can be given; ``seq`` and ``t`` go into meta.csv for the time kernel.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .io import write_info, write_meta
from .media import iter_frames, video_info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="+", required=True, help="sequence folder(s) with hdVideos/")
    ap.add_argument("--cams", nargs=2, default=["00_00", "00_15"], help="two HD camera ids")
    ap.add_argument("--fps", type=float, default=1.0, help="frames sampled per second")
    ap.add_argument("--short", type=int, default=256, help="resize short side before saving")
    ap.add_argument("--max-per-seq", type=int, default=None)
    ap.add_argument("--out", default="data/prepared/panoptic")
    a = ap.parse_args(argv)

    out = Path(a.out)
    slots = {f"cam{c}": [] for c in a.cams}
    rows = []
    for seq in map(Path, a.seq):
        vids = {c: seq / "hdVideos" / f"hd_{c}.mp4" for c in a.cams}
        frames = {}
        for c, v in vids.items():
            info = video_info(str(v))
            d = out / "frames" / seq.name / c
            d.mkdir(parents=True, exist_ok=True)
            frames[c] = {}
            for idx, t, img in iter_frames(str(v), every_s=1.0 / a.fps, short=a.short):
                p = d / f"{idx:06d}.jpg"
                img.save(p, quality=92)
                frames[c][idx] = (t, p)
            print(f"{seq.name} cam {c}: {len(frames[c])} frames ({info['fps']:.2f} fps source)")
        common = sorted(set.intersection(*(set(f) for f in frames.values())))
        if a.max_per_seq:
            common = common[: a.max_per_seq]
        for idx in common:
            for c in a.cams:
                slots[f"cam{c}"].append(str(frames[c][idx][1].relative_to(out)))
            rows.append({"seq": seq.name, "frame": idx, "t": frames[a.cams[0]][idx][0]})

    for name, paths in slots.items():
        (out / f"{name}.txt").write_text("\n".join(paths), encoding="utf-8")
    write_meta(out, pd.DataFrame(rows))
    write_info(out, "panoptic", {name: {"modality": "image", "format": "paths", "file": f"{name}.txt"}
                                 for name in slots}, fps=a.fps, cams=a.cams)
    print(f"wrote {len(rows)} synchronised pairs to {out}")


if __name__ == "__main__":
    main()
