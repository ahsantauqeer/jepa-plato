"""Flickr30k (Parquet mirror on the Hugging Face hub) -> prepared pairs.

    python -m pairdata.flickr30k --out data/prepared/flickr30k --n 8000

Reads ``lmms-lab/flickr30k`` (all 31K images, 5 captions each, Parquet shards) with
huggingface_hub + pyarrow only. The ``datasets`` library is deliberately not used:
``nlphuji/flickr30k`` is script-based (no longer loadable), and installing ``datasets``
on Kaggle downgraded huggingface-hub below what transformers needs.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .io import write_info, write_jsonl, write_meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/prepared/flickr30k")
    ap.add_argument("--hf-id", default="lmms-lab/flickr30k")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--caption-index", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    shards = sorted(f for f in HfApi().list_repo_files(a.hf_id, repo_type="dataset") if f.endswith(".parquet"))
    rng = np.random.default_rng(a.seed)
    rng.shuffle(shards)  # random shards, then a random subset within them
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    paths, texts, rows = [], [], []
    for shard in shards:
        t = pq.read_table(hf_hub_download(a.hf_id, shard, repo_type="dataset"))
        cols = t.column_names
        cap_col = next(c for c in ("caption", "captions", "sentences", "text") if c in cols)
        for i in rng.permutation(t.num_rows):
            if len(paths) >= a.n:
                break
            r = t.slice(int(i), 1).to_pylist()[0]
            img = r["image"]
            img = Image.open(io.BytesIO(img["bytes"] if isinstance(img, dict) else img)).convert("RGB")
            p = out / "images" / f"{len(paths):06d}.jpg"
            img.save(p, quality=95)
            caps = r[cap_col]
            caps = list(caps) if isinstance(caps, (list, tuple, np.ndarray)) else [caps]
            paths.append(f"images/{p.name}")
            texts.append(str(caps[min(a.caption_index, len(caps) - 1)]).strip())
            rows.append({"filename": r.get("filename", ""), "img_id": r.get("img_id", "")})
        print(f"  {shard}: {len(paths)} pairs so far", flush=True)
        if len(paths) >= a.n:
            break
    (out / "image.txt").write_text("\n".join(paths), encoding="utf-8")
    write_jsonl(out / "text.jsonl", texts)
    write_meta(out, pd.DataFrame(rows))
    write_info(out, "flickr30k", {
        "image": {"modality": "image", "format": "paths", "file": "image.txt"},
        "text": {"modality": "text", "format": "jsonl", "file": "text.jsonl"},
    }, hf_id=a.hf_id, caption_index=a.caption_index)
    print(f"wrote {len(paths)} pairs to {out}")


if __name__ == "__main__":
    main()
