"""Small self-supervised IMU encoders, trained here because no public IMU JEPA exists.

Two objectives on the *same* backbone, so the comparison isolates the objective:

* ``jepa``   - I-JEPA-style: a context encoder sees the window with random time spans
               hidden; a predictor must predict the EMA target encoder's latents for the
               hidden spans. Loss in latent space, no reconstruction, no negatives.
* ``simclr`` - contrastive baseline: two augmented views of a window, NT-Xent loss.

Input windows are float arrays (L, C), e.g. 6 channels = accel xyz + gyro xyz.
Meta's EB-JEPA library (github.com/facebookresearch/eb_jepa) is an alternative backbone;
this file keeps the dependency count at zero beyond PyTorch.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class IMUEncoder(nn.Module):
    """Conv stem (4x temporal downsampling) -> small Transformer over time tokens."""

    def __init__(self, in_ch: int = 6, dim: int = 128, depth: int = 3, heads: int = 4,
                 max_tokens: int = 512):
        super().__init__()
        self.hp = dict(in_ch=in_ch, dim=dim, depth=depth, heads=heads, max_tokens=max_tokens)
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, dim // 2, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(dim // 2, dim, 5, stride=2, padding=2), nn.GELU(),
        )
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, C) -> (B, T, D) stem tokens with positions."""
        t = self.stem(x.transpose(1, 2)).transpose(1, 2)
        return t + self.pos[:, : t.shape[1]]

    def forward(self, x: torch.Tensor, hide: torch.Tensor | None = None) -> torch.Tensor:
        """Token outputs (B, T, D). ``hide`` (B, T) bool: replace those tokens by the mask token
        before the blocks, so their content never reaches the context encoder."""
        t = self.tokens(x)
        if hide is not None:
            t = torch.where(hide.unsqueeze(-1), self.mask_token + self.pos[:, : t.shape[1]], t)
        return self.norm(self.blocks(t))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).mean(1)


class Predictor(nn.Module):
    def __init__(self, dim: int = 128, depth: int = 2, heads: int = 4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Linear(dim, dim)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.out(self.blocks(ctx))


# ------------------------------------------------------------------------- objectives


def span_mask(b: int, t: int, ratio: float, n_spans: int, gen: torch.Generator, device) -> torch.Tensor:
    """Hide ``n_spans`` contiguous spans covering about ``ratio`` of the T tokens."""
    hide = torch.zeros(b, t, dtype=torch.bool)
    span = max(1, int(round(ratio * t / n_spans)))
    for i in range(b):
        starts = torch.randint(0, max(1, t - span + 1), (n_spans,), generator=gen)
        for s in starts.tolist():
            hide[i, s: s + span] = True
    return hide.to(device)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Jitter, per-channel scaling and a random circular time shift."""
    b, l, c = x.shape
    dev = x.device
    scale = 1 + 0.1 * torch.randn(b, 1, c, generator=gen).to(dev)
    noise = 0.05 * torch.randn(b, l, c, generator=gen).to(dev)
    shift = int(torch.randint(-l // 8, l // 8 + 1, (1,), generator=gen))
    return torch.roll(x * scale + noise, shifts=shift, dims=1)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / temp
    sim.fill_diagonal_(-float("inf"))
    n = len(z1)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def train(windows: np.ndarray, objective: str = "jepa", epochs: int = 100, batch: int = 128,
          lr: float = 1e-3, dim: int = 128, depth: int = 3, mask_ratio: float = 0.5,
          ema: tuple = (0.996, 1.0), device: str = "cpu", seed: int = 0, log=print) -> dict:
    """Train an IMU encoder on unlabelled windows (N, L, C). Returns a checkpoint dict."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    w = np.asarray(windows, np.float32)
    mu, sd = w.mean((0, 1)), w.std((0, 1)) + 1e-6
    data = torch.from_numpy((w - mu) / sd)
    n, L, C = data.shape

    enc = IMUEncoder(C, dim, depth).to(device)
    params = list(enc.parameters())
    if objective == "jepa":
        target = copy.deepcopy(enc).requires_grad_(False)
        pred = Predictor(dim).to(device)
        params += list(pred.parameters())
    elif objective == "simclr":
        proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 64)).to(device)
        params += list(proj.parameters())
    else:
        raise ValueError(objective)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, batch):
            x = data[perm[i: i + batch]].to(device)
            if objective == "jepa":
                with torch.no_grad():
                    tgt = F.layer_norm(target(x), (dim,))
                T = tgt.shape[1]
                hide = span_mask(len(x), T, mask_ratio, 2, gen, device)
                p = pred(enc(x, hide=hide))
                loss = F.smooth_l1_loss(p[hide], tgt[hide])
            else:
                z1 = proj(enc.embed(augment(x, gen)))
                z2 = proj(enc.embed(augment(x, gen)))
                loss = nt_xent(z1, z2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if objective == "jepa":
                m = ema[0] + (ema[1] - ema[0]) * step / max(steps - 1, 1)
                with torch.no_grad():
                    for pt, pe in zip(target.parameters(), enc.parameters()):
                        pt.mul_(m).add_(pe.detach(), alpha=1 - m)
            step += 1
            tot += loss.item() * len(x)
        if ep % max(1, epochs // 10) == 0 or ep == epochs - 1:
            log(f"epoch {ep + 1:4d}/{epochs}  loss {tot / n:.4f}")

    # For JEPA the EMA target encoder is the one kept for downstream use (as in I-JEPA).
    keep = target if objective == "jepa" else enc
    return {"state_dict": keep.state_dict(), "hp": keep.hp, "mu": mu, "sd": sd,
            "objective": objective, "window_shape": (L, C)}


def load(path: str, device: str = "cpu") -> tuple[IMUEncoder, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    enc = IMUEncoder(**ck["hp"]).to(device).eval()
    enc.load_state_dict(ck["state_dict"])
    return enc, ck


def build_imu_local(spec, device: str = "cpu"):
    from pathlib import Path

    path = Path(spec.model_id)
    if not path.is_absolute():  # registry paths are relative to the repo root
        path = Path(__file__).resolve().parents[1] / path
    if not path.exists():
        raise FileNotFoundError(f"{path}: train it first with scripts/train_imu.py")
    enc, ck = load(str(path), device)
    mu, sd = ck["mu"], ck["sd"]

    @torch.no_grad()
    def embed(windows):
        x = torch.from_numpy(((np.asarray(windows, np.float32) - mu) / sd).astype(np.float32)).to(device)
        return enc.embed(x).cpu().numpy()

    return embed
