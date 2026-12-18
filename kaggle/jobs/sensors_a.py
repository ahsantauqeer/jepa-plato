# Weeks 5-8 (part A): CMU Panoptic multi-view frames + UTD-MHAD video/IMU with labels.
# Raw videos are deleted as soon as they are prepared, to stay inside Kaggle's disk.
PANOPTIC = "http://domedb.perception.cs.cmu.edu/webdata/dataset"
SEQS = ["171204_pose3", "171026_pose3", "161029_sports1", "171026_pose2", "170407_haggling_a1"]
CAMS = ["00_00", "00_15"]

# ---- Panoptic: hardware-synced HD cameras, 2 frames per second
parts = []
for s in SEQS:
    raw = Path(f"/tmp/raw/panoptic/{s}/hdVideos")
    raw.mkdir(parents=True, exist_ok=True)
    ok = all(run(f"download {s} {c}",
                 f"curl -sSL --fail --retry 3 -o {raw}/hd_{c}.mp4 {PANOPTIC}/{s}/videos/hd_shared_crf20/hd_{c}.mp4")
             for c in CAMS)
    if ok and run(f"prepare panoptic {s}",
                  f"python -m pairdata.panoptic --seq {raw.parent} --cams {' '.join(CAMS)} --fps 2 "
                  f"--out /tmp/prepared/panoptic_{s}"):
        parts.append(f"/tmp/prepared/panoptic_{s}")
    run(f"cleanup {s}", f"rm -rf {raw}")
if parts:
    run("merge panoptic", f"python -m pairdata.merge {' '.join(parts)} --out /tmp/prepared/panoptic")
    for slot in [f"cam{c}" for c in CAMS]:
        for e in ["dinov2_b14", "clip_b16", "mae_b16", "ijepa_h14"]:
            embed("/tmp/prepared/panoptic", slot, e, batch=32 if e == "ijepa_h14" else 64)
    run("copy panoptic meta", "mkdir -p /kaggle/working/prepared_meta/panoptic && "
        "cp /tmp/prepared/panoptic/meta.csv /tmp/prepared/panoptic/info.json /kaggle/working/prepared_meta/panoptic/")

# ---- UTD-MHAD: 861 sequences, 27 actions, wrist IMU
UTD = "https://personal.utdallas.edu/~kehtar/UTD-MAD"
run("download utd", f"mkdir -p /tmp/raw/utd && cd /tmp/raw/utd && "
    f"curl -sSL --fail --retry 3 -O {UTD}/RGB.zip && curl -sSL --fail --retry 3 -O {UTD}/Inertial.zip && "
    f"unzip -q RGB.zip && unzip -q Inertial.zip && rm RGB.zip Inertial.zip && find . -maxdepth 2 | head -20")
if run("prepare utd", "python -m pairdata.utd_mhad --rgb /tmp/raw/utd --inertial /tmp/raw/utd "
       "--out /tmp/prepared/utd_mhad"):
    run("cleanup utd", "rm -rf /tmp/raw/utd")
    for e in ["vjepa2_l", "videomae_b", "dinov2_b14"]:
        embed("/tmp/prepared/utd_mhad", "video", e, batch=8 if e == "vjepa2_l" else 16)
    # IMU encoders trained on UTD's anchor pool (test rows excluded: same split as the sweep).
    for obj in ["jepa", "simclr"]:
        run(f"train imu {obj}", f"python scripts/train_imu.py --data /tmp/prepared/utd_mhad "
            f"--objective {obj} --test-size 250 --epochs 200 --batch 64 --out checkpoints/imu_{obj}.pt")
        embed("/tmp/prepared/utd_mhad", "imu", f"imu_{obj}", batch=256)
    run("copy utd meta", "mkdir -p /kaggle/working/prepared_meta/utd_mhad /kaggle/working/checkpoints_utd && "
        "cp /tmp/prepared/utd_mhad/meta.csv /tmp/prepared/utd_mhad/info.json /kaggle/working/prepared_meta/utd_mhad/ && "
        "cp checkpoints/*.pt /kaggle/working/checkpoints_utd/")
print(json.dumps(log, indent=2))
