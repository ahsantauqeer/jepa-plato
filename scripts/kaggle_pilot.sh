#!/usr/bin/env bash
# Week-0 pilot on a free Kaggle / Colab GPU: COCO val2017, 4 image encoders, 2 text encoders.
#
# In a Kaggle notebook (GPU T4, internet on):
#   !git clone <your repo> jepa-plato && cd jepa-plato && bash scripts/kaggle_pilot.sh
# Then download embeddings/coco/*.npy (+ .json) and run the sweep on the laptop:
#   python scripts/run_study.py configs/pilot_coco.yaml
#
# Every embed call skips outputs that exist, so re-run after a session timeout.
set -euo pipefail
pip install -q -r requirements.txt

bash scripts/download_coco.sh data/raw/coco
python -m pairdata.coco --images data/raw/coco/val2017 \
  --annotations data/raw/coco/annotations/captions_val2017.json --out data/prepared/coco

# Smoke-test every encoder on 8 samples first (plan §7: test before any long run).
for e in dinov2_b14 clip_b16 mae_b16 ijepa_h14; do
  python scripts/embed.py --data data/prepared/coco --slot image --encoder $e --smoke
done
for e in minilm_l6 gpt2; do
  python scripts/embed.py --data data/prepared/coco --slot text --encoder $e --smoke
done

# Full 5K embeddings. I-JEPA ViT-H is the slowest; lower --batch if it runs out of memory.
for e in dinov2_b14 clip_b16 mae_b16; do
  python scripts/embed.py --data data/prepared/coco --slot image --encoder $e --batch 64
done
python scripts/embed.py --data data/prepared/coco --slot image --encoder ijepa_h14 --batch 32
for e in minilm_l6 gpt2; do
  python scripts/embed.py --data data/prepared/coco --slot text --encoder $e --batch 128
done

# The sweep is CPU-only and fast enough to run here too, if you prefer.
python scripts/run_study.py configs/pilot_coco.yaml
tar czf pilot_outputs.tgz embeddings/coco results/pilot_coco
echo "Download pilot_outputs.tgz from the Kaggle output panel."
