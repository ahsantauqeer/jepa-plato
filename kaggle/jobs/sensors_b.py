# Weeks 6-8 (part B): EPIC-KITCHENS-100 egocentric video + GoPro IMU + audio.
# Short extension videos (each with accl/gyro CSVs), 4 participants, about 2 h in total.
# EPIC-KITCHENS is licensed for non-commercial research only.
EPIC = "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m"
VIDEOS = ["P01_102", "P01_103", "P01_104", "P01_107", "P01_108",
          "P02_101", "P02_102", "P02_103", "P02_106", "P02_107", "P02_110",
          "P03_102", "P03_105", "P03_106", "P03_107", "P03_108",
          "P04_102", "P04_103", "P04_106", "P04_108"]

parts = []
for v in VIDEOS:
    p = v.split("_")[0]
    raw = Path(f"/tmp/raw/epic/{v}")
    raw.mkdir(parents=True, exist_ok=True)
    got = all(run(f"download {v} {f}", f"curl -sSL --fail --retry 3 -o {raw}/{f} {EPIC}/{p}/{sub}/{f}")
              for sub, f in (("videos", f"{v}.MP4"), ("meta_data", f"{v}-accl.csv"),
                             ("meta_data", f"{v}-gyro.csv")))
    if got and run(f"prepare {v}",
                   f"python -m pairdata.synced --video {raw}/{v}.MP4 --imu {raw}/{v}-accl.csv {raw}/{v}-gyro.csv "
                   f"--time-col Milliseconds --time-unit ms --window 2.0 --stride 2.0 --out /tmp/prepared/epic_{v}"):
        parts.append(f"/tmp/prepared/epic_{v}")
    run(f"cleanup {v}", f"rm -rf {raw}")

if parts:
    run("merge epic", f"python -m pairdata.merge {' '.join(parts)} --out /tmp/prepared/epic --move && "
        f"rm -rf {' '.join(parts)}")
    for e in ["vjepa2_l", "videomae_b", "dinov2_b14"]:
        embed("/tmp/prepared/epic", "video", e, batch=8 if e == "vjepa2_l" else 16)
    for e in ["clap_htsat", "ast_audioset"]:
        embed("/tmp/prepared/epic", "audio", e, batch=32)
    # IMU encoders on the anchor pool only: same 30 s block split and test size as the sweep.
    for obj in ["jepa", "simclr"]:
        run(f"train imu {obj}", f"python scripts/train_imu.py --data /tmp/prepared/epic --objective {obj} "
            f"--test-size 1000 --block-seconds 30 --epochs 100 --out checkpoints/imu_{obj}.pt")
        embed("/tmp/prepared/epic", "imu", f"imu_{obj}", batch=256)
    run("copy epic meta", "mkdir -p /kaggle/working/prepared_meta/epic /kaggle/working/checkpoints_epic && "
        "cp /tmp/prepared/epic/meta.csv /tmp/prepared/epic/info.json /kaggle/working/prepared_meta/epic/ && "
        "cp checkpoints/*.pt /kaggle/working/checkpoints_epic/")
print(json.dumps(log, indent=2))
