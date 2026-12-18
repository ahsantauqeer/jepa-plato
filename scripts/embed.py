"""Step 2: embed one slot of a prepared dataset with one frozen encoder, once.

    python scripts/embed.py --data data/prepared/coco --slot image --encoder dinov2_b14
    python scripts/embed.py --data data/prepared/coco --slot text --encoder minilm_l6 --smoke

Writes  embeddings/<dataset>/<slot>__<encoder>[__L<layer>].npy  plus a .json sidecar with
everything needed for the appendix table (checkpoint, layer, pooling, versions, timing).
Existing outputs are skipped, so a pre-empted free-tier session can simply be re-run.

An image encoder can embed a video slot: it embeds ``--frames`` frames per clip and
averages them (the per-frame baseline for video encoders).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from encoders import registry  # noqa: E402
from pairdata import Prepared  # noqa: E402


def out_path(out_dir: Path, dataset: str, slot: str, enc: str, layer: int) -> Path:
    tag = f"{slot}__{enc}" + (f"__L{layer}" if layer != -1 else "")
    return out_dir / dataset / f"{tag}.npy"


def adapt_batch(items, data_mod: str, spec, slot_info: dict, frames: int):
    """Convert items of the data modality into what the encoder expects."""
    if spec.modality == "audio" and data_mod == "audio":
        src = slot_info.get("sampling_rate", spec.extra["sampling_rate"])
        dst = spec.extra["sampling_rate"]
        if src != dst:
            from math import gcd

            from scipy.signal import resample_poly

            g = gcd(src, dst)
            items = [resample_poly(np.asarray(w, np.float64), dst // g, src // g).astype(np.float32)
                     for w in items]
        return items, None
    if spec.modality == "image" and data_mod == "video":
        from PIL import Image

        idx = np.linspace(0, len(items[0]) - 1, frames).round().astype(int)
        flat = [Image.fromarray(np.asarray(c[i])) for c in items for i in idx]
        return flat, frames  # embed all frames, then average per clip
    if spec.modality != data_mod:
        raise SystemExit(f"encoder {spec.name} ({spec.modality}) cannot embed a {data_mod} slot")
    return items, None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--slot", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--layer", type=int, default=None, help="override the registry layer")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--frames", type=int, default=8, help="frames per clip for image-on-video")
    ap.add_argument("--out-dir", default=str(ROOT / "embeddings"))
    ap.add_argument("--smoke", action="store_true", help="8 samples, print shape, write nothing")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = Prepared(a.data)
    spec = registry.get(a.encoder)
    if a.layer is not None:
        spec = replace(spec, layer=a.layer)
    data_mod = ds.modality(a.slot)
    out = out_path(Path(a.out_dir), ds.info["name"].replace(":", "_"), a.slot, spec.name, spec.layer)
    if out.exists() and not (a.force or a.smoke):
        print(f"exists, skipping: {out}")
        return

    from encoders.hf import build

    embed = build(spec, device)
    get = ds.loader(a.slot)
    n = 8 if a.smoke else len(ds)
    chunks, t0 = [], time.time()
    for i in range(0, n, a.batch):
        idx = list(range(i, min(n, i + a.batch)))
        items, per = adapt_batch(get(idx), data_mod, spec, ds.slots()[a.slot], a.frames)
        z = embed(items)
        if per:
            z = z.reshape(len(idx), per, -1).mean(1)
        chunks.append(z.astype(np.float32))
        if (i // a.batch) % 20 == 0:
            print(f"  {i + len(idx)}/{n}  ({time.time() - t0:.0f}s)", flush=True)
    Z = np.concatenate(chunks)
    if not np.isfinite(Z).all():
        raise SystemExit("non-finite embeddings: try --device cpu or a float32 run")
    print(f"{spec.name} on {a.slot}: {Z.shape} in {time.time() - t0:.1f}s on {device}")
    if a.smoke:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, Z)
    try:
        import transformers
        tf_version = transformers.__version__
    except ImportError:  # IMU encoders do not need it
        tf_version = None

    side = {**spec.as_row(), "dataset": ds.info["name"], "slot": a.slot, "data_modality": data_mod,
            "n": int(len(Z)), "dim": int(Z.shape[1]), "device": device, "seconds": time.time() - t0,
            "frames_per_clip": a.frames if spec.modality == "image" and data_mod == "video" else None,
            "torch": torch.__version__, "transformers": tf_version,
            "python": platform.python_version()}
    out.with_suffix(".json").write_text(json.dumps(side, indent=2), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
