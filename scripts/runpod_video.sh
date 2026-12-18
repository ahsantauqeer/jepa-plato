#!/usr/bin/env bash
# Paid RunPod job (plan §7): video embeddings for EPIC-KITCHENS and UTD-MHAD, plus IMU
# encoder training. Budget rules this script assumes you follow:
#   * data/prepared/* was built on the laptop (never download or decode on the pod);
#   * every command below was smoke-tested (--smoke / --epochs 2) on a free GPU first;
#   * stop the pod as soon as this exits, download embeddings/ and checkpoints/, keep no volume.
#
# Upload:  data/prepared/epic, data/prepared/utd_mhad, and this repo.
set -euo pipefail
pip install -q -r requirements.txt

for ds in epic utd_mhad; do
  [ -d data/prepared/$ds ] || continue
  for e in vjepa2_l videomae_b dinov2_b14; do
    python scripts/embed.py --data data/prepared/$ds --slot video --encoder $e --batch 16
  done
done
if [ -f data/prepared/epic/audio.npy ]; then
  for e in clap_htsat ast_audioset; do
    python scripts/embed.py --data data/prepared/epic --slot audio --encoder $e --batch 64
  done
fi

# IMU encoders: trained on the EPIC anchor pool only (test rows excluded by default).
python scripts/train_imu.py --data data/prepared/epic --objective jepa   --out checkpoints/imu_jepa.pt
python scripts/train_imu.py --data data/prepared/epic --objective simclr --out checkpoints/imu_simclr.pt
for ds in epic utd_mhad; do
  [ -d data/prepared/$ds ] || continue
  for e in imu_jepa imu_simclr; do
    python scripts/embed.py --data data/prepared/$ds --slot imu --encoder $e --batch 256
  done
done

tar czf runpod_outputs.tgz embeddings checkpoints
echo "Done. Download runpod_outputs.tgz, then STOP AND TERMINATE THE POD."
