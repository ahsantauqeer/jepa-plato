"""End-to-end check of the whole pipeline with no downloads and no GPU.

Builds a synthetic world (latent states rendered by different "sensors"), writes the
renders as if they were encoder embeddings, then runs the real study pipeline on them:

    python scripts/demo_synthetic.py && python scripts/run_study.py configs/synthetic.yaml

The x-side "encoders" are built to have known properties, so the figures have a known
right answer:
    rot_exact   y's signal up to an exact rotation            -> rotation ≈ ridge on every metric
    linear_mix  a strongly non-orthogonal linear map           -> R@1 barely notices, but
                                                                  pair_cos shows ridge > rotation
    nonlinear   tanh of a rotation                             -> rotation needs more anchors
    lossy       keeps only half the latent factors (a "caption") -> low plateau for every method
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bridge.maps import random_orthogonal  # noqa: E402


def main(n: int = 5000, latent: int = 32, d: int = 96, noise: float = 0.6, seed: int = 0):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((n, latent)) * np.linspace(2.0, 0.5, latent)  # decaying spectrum
    lift = np.linalg.qr(rng.standard_normal((d, latent)))[0]  # latent -> d, orthonormal columns
    base = s @ lift.T

    def eps():
        return noise * rng.standard_normal((n, d))

    y = base + eps()
    out = ROOT / "embeddings" / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "y__ref.npy", y.astype(np.float32))

    Q = random_orthogonal(d, rng)
    # Strongly non-orthogonal: singular values spread over 400x.
    M = random_orthogonal(d, rng) @ np.diag(np.geomspace(0.05, 20, d)) @ random_orthogonal(d, rng)
    xs = {
        "rot_exact": base @ Q + eps(),
        "linear_mix": base @ M + eps(),
        "nonlinear": np.tanh(base @ Q * 1.5) + eps(),
        "lossy": (s * (np.arange(latent) % 2 == 0)) @ lift.T @ Q + eps(),
    }
    for name, x in xs.items():
        np.save(out / f"x__{name}.npy", x.astype(np.float32))
    print(f"wrote {len(xs) + 1} synthetic embedding sets ({n} pairs) to {out}")


if __name__ == "__main__":
    main()
