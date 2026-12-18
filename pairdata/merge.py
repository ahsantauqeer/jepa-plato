"""Concatenate several prepared datasets with the same slots (e.g. one per EPIC video).

    python -m pairdata.merge data/prepared/epic_P01_* --out data/prepared/epic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io import Prepared, write_info, write_jsonl, write_meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--move", action="store_true",
                    help="delete each part's .npy payloads once copied (halves peak disk use)")
    a = ap.parse_args(argv)

    parts = [Prepared(p) for p in a.parts]
    slots = parts[0].slots()
    for p in parts[1:]:
        if set(p.slots()) != set(slots):
            raise SystemExit(f"{p.root} has slots {set(p.slots())}, expected {set(slots)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, s in slots.items():
        if s["format"] == "npy":
            files = [p.root / p.slots()[name]["file"] for p in parts]
            shapes, dtype = [], None
            for f in files:
                arr = np.load(f, mmap_mode="r")
                shapes.append(arr.shape)
                dtype = arr.dtype
                del arr
            # Stream into a memory-mapped .npy: video arrays can exceed RAM.
            dst = np.lib.format.open_memmap(out / s["file"], mode="w+", dtype=dtype,
                                            shape=(sum(sh[0] for sh in shapes), *shapes[0][1:]))
            i = 0
            for f in files:
                arr = np.load(f, mmap_mode="r")
                for j in range(0, len(arr), 256):
                    blk = np.asarray(arr[j: j + 256])
                    dst[i: i + len(blk)] = blk
                    i += len(blk)
                del arr, blk
                if a.move:  # free the part's disk space before copying the next one
                    f.unlink()
            dst.flush()
            del dst
        elif s["format"] == "jsonl":
            items = []
            for p in parts:
                with open(p.root / p.slots()[name]["file"], encoding="utf-8") as f:
                    items += [json.loads(line) for line in f]
            write_jsonl(out / s["file"], items)
        else:  # paths: rewrite to absolute so they survive the move
            lines = []
            for p in parts:
                for line in (p.root / p.slots()[name]["file"]).read_text(encoding="utf-8").splitlines():
                    lines.append(line if Path(line).is_absolute() else str((p.root / line).resolve()))
            (out / s["file"]).write_text("\n".join(lines), encoding="utf-8")
    meta = pd.concat([p.meta.drop(columns="pair_id") for p in parts], ignore_index=True)
    write_meta(out, meta)
    write_info(out, out.name, slots, merged_from=[str(p.root) for p in parts])
    print(f"merged {len(parts)} parts -> {len(meta)} pairs in {out}")


if __name__ == "__main__":
    main()
