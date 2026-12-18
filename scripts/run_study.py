"""Run the anchor sweep for every encoder pair in a study config, then build tables and figures.

    python scripts/run_study.py configs/pilot_coco.yaml
    python scripts/run_study.py configs/pilot_coco.yaml --quick     # 3 draws, 1 k: smoke run

CPU only: it reads the .npy embeddings written by scripts/embed.py. Each finished pair is
appended to results/<name>/raw.csv immediately; re-running skips pairs already there.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from bridge.sweep import SweepConfig, run_sweep  # noqa: E402


def emb_path(emb_dir: Path, dataset: str, slot: str, enc: str) -> Path:
    return emb_dir / dataset / f"{slot}__{enc}.npy"


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("emb_dir", "embeddings")
    cfg.setdefault("results_dir", "results")
    cfg.setdefault("sweep", {})
    return cfg


def load_times(cfg: dict):
    """(seq, t) per row when the config asks for a temporal match tolerance."""
    if cfg.get("sweep", {}).get("match_seconds") is None:
        return None
    from pairdata import Prepared

    m = Prepared(ROOT / cfg["data"]).meta
    return (m["seq"].astype(str).values if "seq" in m else np.zeros(len(m), str)), m["t"].values


def load_labels_groups(cfg: dict):
    """Labels (if ``labels: true``) and time-block groups (if ``sweep.split: block``)."""
    labels = groups = None
    sw = cfg.get("sweep", {})
    if cfg.get("labels") or sw.get("split") == "block":
        from bridge.sweep import time_blocks
        from pairdata import Prepared

        ds = Prepared(ROOT / cfg["data"])
        if cfg.get("labels"):
            labels = ds.labels()
        if sw.get("split") == "block":
            groups = time_blocks(ds.meta, sw.get("block_seconds", 30.0))
    return labels, groups


def pairs(cfg: dict):
    for xe in cfg["x"]["encoders"]:
        for ye in cfg["y"]["encoders"]:
            yield xe, ye


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--quick", action="store_true", help="3 draws, smallest k only")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    sw = dict(cfg["sweep"])
    if a.quick:
        sw["draws"] = 3
        sw["ks"] = [min(sw.get("ks", [64]))]
    for key in ("anchors", "ks", "methods"):
        if key in sw:
            sw[key] = tuple(sw[key])
    out_dir = ROOT / cfg["results_dir"] / (cfg["name"] + ("_quick" if a.quick else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.csv"
    done = set()
    if raw_path.exists():
        prev = pd.read_csv(raw_path, usecols=["x_enc", "y_enc"])
        done = set(map(tuple, prev.drop_duplicates().values))
    (out_dir / "config.json").write_text(json.dumps({**cfg, "sweep": sw}, indent=2, default=list), encoding="utf-8")

    labels, groups = load_labels_groups(cfg)
    times = load_times(cfg)

    emb_dir = ROOT / cfg["emb_dir"]
    for xe, ye in pairs(cfg):
        if (xe, ye) in done:
            print(f"[skip] {xe} -> {ye} (already in raw.csv)")
            continue
        px = emb_path(emb_dir, cfg["dataset"], cfg["x"]["slot"], xe)
        py = emb_path(emb_dir, cfg["dataset"], cfg["y"]["slot"], ye)
        missing = [str(p) for p in (px, py) if not p.exists()]
        if missing:
            print(f"[missing] {xe} -> {ye}: {', '.join(missing)}")
            continue
        X, Y = np.load(px), np.load(py)
        print(f"[run] {xe} {X.shape} -> {ye} {Y.shape}")
        tags = {"dataset": cfg["dataset"], "x_slot": cfg["x"]["slot"], "y_slot": cfg["y"]["slot"],
                "x_enc": xe, "y_enc": ye}
        df = run_sweep(X, Y, SweepConfig(**sw, tags=tags), labels=labels, groups=groups, times=times)
        df.to_csv(raw_path, mode="a", header=not raw_path.exists(), index=False)

    if not raw_path.exists():
        raise SystemExit("no results yet: embed the encoders listed in the config first")
    if not a.no_figures:
        from make_figures import build_all

        build_all(out_dir, cfg)


if __name__ == "__main__":
    main()
