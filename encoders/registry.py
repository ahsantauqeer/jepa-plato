"""Every encoder in the study, with the exact checkpoint, layer, pooling and family.

This table *is* the appendix preprocessing table the checklist asks for
(``python scripts/list_encoders.py --markdown`` prints it). Change an entry here,
never inline in a script, so the paper and the code cannot drift apart.

Checkpoint IDs were correct as of the plan date; verify each one loads before a paid run
(``python scripts/embed.py --smoke`` does this on 8 samples).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    modality: str          # image | text | video | audio | imu
    family: str            # jepa | contrastive | self-distillation | reconstruction | next-token | sentence | supervised
    kind: str              # loader path in encoders/hf.py or encoders/imu.py
    model_id: str          # HF hub id, or a local checkpoint path for IMU
    pooling: str = "mean"  # cls | mean | projected | pooler
    layer: int = -1        # hidden-state index; -1 = final (normalised) output
    has_cls: bool = True   # token 0 is a CLS token (excluded from mean pooling)
    params_m: float = 0.0  # approximate parameter count in millions (for the size column)
    extra: dict = field(default_factory=dict)
    notes: str = ""

    def as_row(self) -> dict:
        d = asdict(self)
        d["extra"] = ", ".join(f"{k}={v}" for k, v in self.extra.items())
        return d


SPECS = [
    # ------------------------------------------------------------------ image
    EncoderSpec("ijepa_h14", "image", "jepa", "hf_image", "facebook/ijepa_vith14_1k",
                pooling="mean", has_cls=False, params_m=632,
                notes="I-JEPA has no CLS token; mean of final patch tokens."),
    EncoderSpec("dinov2_b14", "image", "self-distillation", "hf_image", "facebook/dinov2-base",
                pooling="cls", params_m=86),
    EncoderSpec("clip_b16", "image", "contrastive", "hf_clip_image", "openai/clip-vit-base-patch16",
                pooling="projected", params_m=86),
    EncoderSpec("siglip_b16", "image", "contrastive", "hf_clip_image", "google/siglip-base-patch16-224",
                pooling="projected", has_cls=False, params_m=93),
    EncoderSpec("mae_b16", "image", "reconstruction", "hf_image", "facebook/vit-mae-base",
                pooling="mean", params_m=86, extra={"mask_ratio": 0.0},
                notes="mask_ratio forced to 0 so the full image is encoded; MAE still shuffles "
                      "patch order internally, which mean pooling ignores."),
    # ------------------------------------------------------------------- text
    EncoderSpec("clip_text_b16", "text", "contrastive", "hf_clip_text", "openai/clip-vit-base-patch16",
                pooling="projected", params_m=63,
                notes="Pairs with clip_b16 for the identity control (shared space)."),
    EncoderSpec("siglip_text_b16", "text", "contrastive", "hf_clip_text", "google/siglip-base-patch16-224",
                pooling="projected", params_m=110, extra={"padding": "max_length", "max_length": 64}),
    EncoderSpec("minilm_l6", "text", "sentence", "hf_text", "sentence-transformers/all-MiniLM-L6-v2",
                pooling="mean", has_cls=False, params_m=23),
    EncoderSpec("mpnet_base", "text", "sentence", "hf_text", "sentence-transformers/all-mpnet-base-v2",
                pooling="mean", has_cls=False, params_m=110),
    EncoderSpec("gpt2", "text", "next-token", "hf_text", "openai-community/gpt2",
                pooling="mean", has_cls=False, params_m=124,
                notes="Size-matched to the ~109M text JEPA of Balestriero & LeCun."),
    EncoderSpec("qwen25_05b", "text", "next-token", "hf_text", "Qwen/Qwen2.5-0.5B",
                pooling="mean", has_cls=False, params_m=494),
    EncoderSpec("qwen25_15b", "text", "next-token", "hf_text", "Qwen/Qwen2.5-1.5B",
                pooling="mean", has_cls=False, params_m=1540),
    # ------------------------------------------------------------------ video
    EncoderSpec("vjepa2_l", "video", "jepa", "hf_vjepa2", "facebook/vjepa2-vitl-fpc64-256",
                pooling="mean", has_cls=False, params_m=300, extra={"num_frames": 16},
                notes="16 frames per clip (budget); the checkpoint was trained with 64."),
    EncoderSpec("videomae_b", "video", "reconstruction", "hf_videomae", "MCG-NJU/videomae-base",
                pooling="mean", has_cls=False, params_m=86, extra={"num_frames": 16}),
    # ------------------------------------------------------------------ audio
    EncoderSpec("clap_htsat", "audio", "contrastive", "hf_clap", "laion/clap-htsat-unfused",
                pooling="projected", params_m=30, extra={"sampling_rate": 48000}),
    EncoderSpec("ast_audioset", "audio", "supervised", "hf_ast", "MIT/ast-finetuned-audioset-10-10-0.4593",
                pooling="pooler", params_m=86, extra={"sampling_rate": 16000},
                notes="Stand-in until an AudioMAE checkpoint loadable without custom code is chosen."),
    # -------------------------------------------------------------------- IMU
    EncoderSpec("imu_jepa", "imu", "jepa", "imu_local", "checkpoints/imu_jepa.pt",
                pooling="mean", has_cls=False, params_m=0.3,
                notes="Trained here with scripts/train_imu.py --objective jepa."),
    EncoderSpec("imu_simclr", "imu", "contrastive", "imu_local", "checkpoints/imu_simclr.pt",
                pooling="mean", has_cls=False, params_m=0.3,
                notes="Trained here with scripts/train_imu.py --objective simclr."),
]

REGISTRY = {s.name: s for s in SPECS}


def get(name: str) -> EncoderSpec:
    if name not in REGISTRY:
        raise KeyError(f"unknown encoder {name!r}; known: {', '.join(REGISTRY)}")
    return REGISTRY[name]


def families() -> dict:
    return {s.name: s.family for s in SPECS}
