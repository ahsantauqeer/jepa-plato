"""Frozen-encoder wrappers. One function per loader ``kind`` in the registry.

Each ``build_<kind>(spec, device)`` returns ``embed(batch) -> np.ndarray (B, D)``.
Batches are: list of PIL images (image), list of str (text), list of uint8 arrays
(T, H, W, 3) (video), list of float32 mono waveforms at the spec's sampling rate (audio).
"""
from __future__ import annotations

import numpy as np
import torch

from .registry import EncoderSpec


def _dtype(device: str):
    return torch.float16 if device.startswith("cuda") else torch.float32


def _dtype_kw(device: str) -> dict:
    """transformers >= 4.56 takes ``dtype=``; older releases only ``torch_dtype=``."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    return {key: _dtype(device)}


def _tensor(out):
    """``get_*_features`` returns a tensor in transformers v4 and may return an output
    object in later versions; accept both."""
    if torch.is_tensor(out):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds", "audio_embeds"):
        v = getattr(out, attr, None)
        if v is not None:
            return v
    return out[0]


def _pool(h: torch.Tensor, spec: EncoderSpec, mask: torch.Tensor | None = None) -> torch.Tensor:
    if spec.pooling == "cls":
        return h[:, 0]
    if spec.has_cls:
        h = h[:, 1:]
        mask = mask[:, 1:] if mask is not None else None
    if mask is None:
        return h.mean(1)
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


def _hidden(out, layer: int):
    return out.last_hidden_state if layer == -1 else out.hidden_states[layer]


def _np(t: torch.Tensor) -> np.ndarray:
    return t.float().cpu().numpy()


# ----------------------------------------------------------------------------- image


def build_hf_image(spec: EncoderSpec, device: str):
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(spec.model_id)
    kw = {k: v for k, v in spec.extra.items() if k == "mask_ratio"}
    model = AutoModel.from_pretrained(spec.model_id, **_dtype_kw(device), **kw).to(device).eval()

    @torch.no_grad()
    def embed(images):
        px = proc(images=images, return_tensors="pt")["pixel_values"].to(device, _dtype(device))
        out = model(pixel_values=px, output_hidden_states=spec.layer != -1)
        return _np(_pool(_hidden(out, spec.layer), spec))

    return embed


def build_hf_clip_image(spec: EncoderSpec, device: str):
    """CLIP / SigLIP image tower. ``projected`` = the shared-space embedding the model was
    trained with; any other pooling reads the vision tower's hidden states instead."""
    from transformers import AutoModel, AutoProcessor

    proc = AutoProcessor.from_pretrained(spec.model_id)
    model = AutoModel.from_pretrained(spec.model_id, **_dtype_kw(device)).to(device).eval()

    @torch.no_grad()
    def embed(images):
        px = proc(images=images, return_tensors="pt")["pixel_values"].to(device, _dtype(device))
        if spec.pooling == "projected":
            return _np(_tensor(model.get_image_features(pixel_values=px)))
        out = model.vision_model(pixel_values=px, output_hidden_states=True)
        return _np(_pool(_hidden(out, spec.layer), spec))

    return embed


# ------------------------------------------------------------------------------ text


def build_hf_text(spec: EncoderSpec, device: str):
    """Encoder or decoder LM, mean-pooled over real (non-pad) tokens."""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(spec.model_id, **_dtype_kw(device)).to(device).eval()
    max_len = spec.extra.get("max_length", 128)

    @torch.no_grad()
    def embed(texts):
        enc = tok(list(texts), padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=spec.layer != -1)
        return _np(_pool(_hidden(out, spec.layer), spec, enc["attention_mask"]))

    return embed


def build_hf_clip_text(spec: EncoderSpec, device: str):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.model_id)
    model = AutoModel.from_pretrained(spec.model_id, **_dtype_kw(device)).to(device).eval()
    padding = spec.extra.get("padding", True)
    max_len = spec.extra.get("max_length", 77)

    @torch.no_grad()
    def embed(texts):
        enc = tok(list(texts), padding=padding, truncation=True, max_length=max_len,
                  return_tensors="pt").to(device)
        return _np(_tensor(model.get_text_features(**enc)))

    return embed


# ----------------------------------------------------------------------------- video


def _sample_frames(clip: np.ndarray, n: int) -> np.ndarray:
    idx = np.linspace(0, len(clip) - 1, n).round().astype(int)
    return clip[idx]


def build_hf_vjepa2(spec: EncoderSpec, device: str):
    from transformers import AutoModel, AutoVideoProcessor

    proc = AutoVideoProcessor.from_pretrained(spec.model_id)
    model = AutoModel.from_pretrained(spec.model_id, **_dtype_kw(device)).to(device).eval()
    nf = spec.extra.get("num_frames", 16)

    @torch.no_grad()
    def embed(clips):
        videos = [_sample_frames(c, nf) for c in clips]
        inp = proc(videos, return_tensors="pt").to(device)
        inp = {k: (v.to(_dtype(device)) if v.is_floating_point() else v) for k, v in inp.items()}
        feats = model.get_vision_features(**inp)  # (B, tokens, D)
        return _np(feats.mean(1))

    return embed


def build_hf_videomae(spec: EncoderSpec, device: str):
    from transformers import AutoImageProcessor, VideoMAEModel

    proc = AutoImageProcessor.from_pretrained(spec.model_id)
    model = VideoMAEModel.from_pretrained(spec.model_id, **_dtype_kw(device)).to(device).eval()
    nf = spec.extra.get("num_frames", 16)

    @torch.no_grad()
    def embed(clips):
        videos = [list(_sample_frames(c, nf)) for c in clips]
        px = proc(videos, return_tensors="pt")["pixel_values"].to(device, _dtype(device))
        out = model(pixel_values=px, output_hidden_states=spec.layer != -1)  # no mask -> full clip
        return _np(_pool(_hidden(out, spec.layer), spec))

    return embed


# ----------------------------------------------------------------------------- audio


def build_hf_clap(spec: EncoderSpec, device: str):
    from transformers import ClapModel, ClapProcessor

    proc = ClapProcessor.from_pretrained(spec.model_id)
    model = ClapModel.from_pretrained(spec.model_id, **_dtype_kw(device)).to(device).eval()
    sr = spec.extra["sampling_rate"]

    @torch.no_grad()
    def embed(waves):
        inp = proc.feature_extractor([np.asarray(w, np.float32) for w in waves], sampling_rate=sr,
                                     return_tensors="pt")
        inp = {k: (v.to(device, _dtype(device)) if v.is_floating_point() else v.to(device))
               for k, v in inp.items()}
        return _np(_tensor(model.get_audio_features(**inp)))

    return embed


def build_hf_ast(spec: EncoderSpec, device: str):
    from transformers import ASTFeatureExtractor, ASTModel

    fe = ASTFeatureExtractor.from_pretrained(spec.model_id)
    model = ASTModel.from_pretrained(spec.model_id, **_dtype_kw(device)).to(device).eval()
    sr = spec.extra["sampling_rate"]

    @torch.no_grad()
    def embed(waves):
        inp = fe([np.asarray(w, np.float32) for w in waves], sampling_rate=sr, return_tensors="pt")
        out = model(input_values=inp["input_values"].to(device, _dtype(device)))
        return _np(out.pooler_output)

    return embed


# ------------------------------------------------------------------------------ build


def build(spec: EncoderSpec, device: str = "cuda"):
    if spec.kind == "imu_local":
        from .imu import build_imu_local

        return build_imu_local(spec, device)
    fn = globals().get(f"build_{spec.kind}")
    if fn is None:
        raise ValueError(f"no loader for kind {spec.kind!r}")
    return fn(spec, device)
