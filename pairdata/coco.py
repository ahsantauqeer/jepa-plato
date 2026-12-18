"""COCO captions (val2017, 5K images) -> prepared pairs. One caption per image keeps pairs 1:1.

Download (about 1 GB, free):
    http://images.cocodataset.org/zips/val2017.zip
    http://images.cocodataset.org/annotations/annotations_trainval2017.zip
or run scripts/download_coco.sh.

    python -m pairdata.coco --images data/raw/coco/val2017 \
        --annotations data/raw/coco/annotations/captions_val2017.json --out data/prepared/coco
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .io import write_info, write_jsonl, write_meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", default="data/prepared/coco")
    ap.add_argument("--caption-index", type=int, default=0,
                    help="which of the ~5 captions to pair (sorted by annotation id)")
    ap.add_argument("--n", type=int, default=None, help="cap the number of images")
    a = ap.parse_args(argv)

    ann = json.loads(Path(a.annotations).read_text(encoding="utf-8"))
    caps = defaultdict(list)
    for c in sorted(ann["annotations"], key=lambda c: c["id"]):
        caps[c["image_id"]].append(c["caption"].strip())
    images = sorted(ann["images"], key=lambda im: im["id"])
    if a.n:
        images = images[: a.n]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.images).resolve()
    paths, texts, rows = [], [], []
    for im in images:
        cs = caps[im["id"]]
        if not cs:
            continue
        paths.append(str(root / im["file_name"]))
        texts.append(cs[min(a.caption_index, len(cs) - 1)])
        rows.append({"image_id": im["id"]})

    (out / "image.txt").write_text("\n".join(paths), encoding="utf-8")
    write_jsonl(out / "text.jsonl", texts)
    write_meta(out, pd.DataFrame(rows))
    write_info(out, "coco", {
        "image": {"modality": "image", "format": "paths", "file": "image.txt"},
        "text": {"modality": "text", "format": "jsonl", "file": "text.jsonl"},
    }, caption_index=a.caption_index)
    print(f"wrote {len(paths)} pairs to {out}")


if __name__ == "__main__":
    main()
