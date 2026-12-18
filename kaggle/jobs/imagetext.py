# Weeks 3-4: full image-text embeddings (COCO + Flickr30k) and the layer ablation.
# Embeddings only: the sweeps run on the laptop CPU (configs coco_full, flickr30k, coco_layers).
IMAGE = ["dinov2_b14", "clip_b16", "siglip_b16", "mae_b16", "ijepa_h14"]
TEXT = ["clip_text_b16", "minilm_l6", "mpnet_base", "gpt2", "qwen25_05b", "qwen25_15b"]
LAYERS = {("image", "ijepa_h14"): [16, 24, 28], ("text", "gpt2"): [4, 6, 8],
          ("text", "qwen25_05b"): [12]}


def batch_for(e):
    return 32 if e in ("ijepa_h14", "qwen25_15b") else 64


run("download coco", "bash scripts/download_coco.sh /tmp/coco", check=True)
run("prepare coco", "python -m pairdata.coco --images /tmp/coco/val2017 "
    "--annotations /tmp/coco/annotations/captions_val2017.json --out /tmp/prepared/coco", check=True)
# No `datasets` install: it downgrades huggingface-hub below what transformers needs.
run("prepare flickr30k", "pip install -q pyarrow && python -m pairdata.flickr30k "
    "--out /tmp/prepared/flickr30k --n 8000")
run("check hub", "python -c \"import transformers, huggingface_hub; print(transformers.__version__, huggingface_hub.__version__)\"", check=True)

for ds in ["coco", "flickr30k"]:
    data = f"/tmp/prepared/{ds}"
    if not Path(data, "info.json").exists():
        continue
    for slot, encs in (("image", IMAGE), ("text", TEXT)):
        for e in encs:
            embed(data, slot, e, batch_for(e))
            if ds == "coco":
                for L in LAYERS.get((slot, e), []):
                    embed(data, slot, e, batch_for(e), extra=f"--layer {L}")
print(json.dumps(log, indent=2))
