# Week-0 COCO pilot (run on Kaggle, 18 Dec 2026).
run("download coco", "bash scripts/download_coco.sh /tmp/coco", check=True)
run("prepare coco", "python -m pairdata.coco --images /tmp/coco/val2017 "
    "--annotations /tmp/coco/annotations/captions_val2017.json --out /tmp/prepared/coco", check=True)
for e in ["dinov2_b14", "clip_b16", "mae_b16", "ijepa_h14"]:
    embed("/tmp/prepared/coco", "image", e, batch=32 if e == "ijepa_h14" else 64)
for e in ["minilm_l6", "gpt2"]:
    embed("/tmp/prepared/coco", "text", e, batch=128)
run("sweep", "python scripts/run_study.py configs/pilot_coco.yaml")
run("alignment scores", "python scripts/alignment_scores.py configs/pilot_coco.yaml --n 1000 --perms 100")
