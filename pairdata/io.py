"""The prepared-pairs format every dataset is converted into (Step 1).

    data/prepared/<name>/
        info.json   {"name", "slots": {slot: {"modality", "format", "file", ...}}, ...}
        meta.csv    one row per pair: pair_id, and optionally label, seq, t
        <payloads>  one per slot, row i of every slot = pair i

Slot formats:
    paths  - text file, one image path per line (relative to the dataset dir or absolute)
    jsonl  - one JSON string per line (captions)
    npy    - array with a leading pair axis (video clips, IMU windows, waveforms)

Preparing is done once, on the laptop or a free tier; the paid GPU only ever sees this.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_info(root: Path, name: str, slots: dict, **extra) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "info.json").write_text(json.dumps({"name": name, "slots": slots, **extra}, indent=2), encoding="utf-8")


def write_meta(root: Path, meta: pd.DataFrame) -> None:
    meta = meta.reset_index(drop=True)
    meta.insert(0, "pair_id", np.arange(len(meta)))
    meta.to_csv(root / "meta.csv", index=False)


def write_jsonl(path: Path, items) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for s in items:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


class Prepared:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.info = json.loads((self.root / "info.json").read_text(encoding="utf-8"))
        self.meta = pd.read_csv(self.root / "meta.csv")

    def __len__(self) -> int:
        return len(self.meta)

    def slots(self) -> dict:
        return self.info["slots"]

    def modality(self, slot: str) -> str:
        return self.info["slots"][slot]["modality"]

    def loader(self, slot: str):
        """Returns ``get(indices) -> list of items`` for one slot."""
        s = self.info["slots"][slot]
        path = self.root / s["file"]
        if s["format"] == "paths":
            from PIL import Image

            lines = path.read_text(encoding="utf-8").splitlines()
            paths = [Path(p) if Path(p).is_absolute() else self.root / p for p in lines]
            return lambda idx: [Image.open(paths[i]).convert("RGB") for i in idx]
        if s["format"] == "jsonl":
            with open(path, encoding="utf-8") as f:
                items = [json.loads(line) for line in f]
            return lambda idx: [items[i] for i in idx]
        if s["format"] == "npy":
            arr = np.load(path, mmap_mode="r")
            return lambda idx: [np.asarray(arr[i]) for i in idx]
        raise ValueError(s["format"])

    def labels(self):
        return self.meta["label"].values if "label" in self.meta else None
