# One Rotation Away

Code for the project plan *"One Rotation Away: Anchor-Efficient Cross-Modal Bridging of
JEPA Representations and the Limits of the Platonic Representation Theorem"*.

Embed paired data with frozen encoders, fit an orthogonal rotation (Procrustes) from m
paired anchors, and measure cross-modal retrieval as m grows. Compare against an
unconstrained linear map, CCA and chance controls, across encoder objectives (JEPA,
contrastive, self-distillation, reconstruction, next-token) and across modalities
(image–text, multi-view video, video–IMU, video–audio).

```
pairdata/   Step 1  datasets -> one "prepared pairs" format (COCO, Flickr30k, Panoptic,
                    synced video+IMU+audio for EPIC / phone recordings, UTD-MHAD)
encoders/   Step 2  frozen-encoder registry (checkpoint, layer, pooling) + HF wrappers,
                    small IMU JEPA / SimCLR encoders trained here
bridge/     Steps 3-6  preprocessing, bridges + controls, metrics, anchor sweep,
                    spectral gap (Angle A), figures
scripts/    CLIs: embed, run_study, make_figures, alignment_scores, spectral_gap,
                    train_imu, demo_synthetic, and Kaggle / RunPod job scripts
configs/    one YAML per study (pilot, COCO, Panoptic, EPIC, UTD-MHAD, synthetic)
tests/      known-answer tests (python -m pytest -q)
```

## Install

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
python -m pytest -q                                  # 13 tests, a few seconds
```

## Check the pipeline in 3 minutes (no downloads, CPU)

```bash
python scripts/demo_synthetic.py                     # synthetic "encoders" with known properties
python scripts/run_study.py configs/synthetic.yaml   # sweep -> results/synthetic/
python scripts/spectral_gap.py synthetic             # Angle A estimator validation
```

`results/synthetic/report.md` should show: random rotation and shuffled anchors at chance
(about 0.001 with a 1000-item gallery); `lossy` with a low ceiling for every method;
`linear_mix` close to a rotation on Recall@1 but clearly below the linear map on
`pair_cos` (that is the point of reporting both, see below).

## Week-0 pilot (plan §8)

On a free Kaggle/Colab GPU: `bash scripts/kaggle_pilot.sh` (downloads COCO val2017,
smoke-tests every encoder on 8 samples, embeds 5K pairs with 4 image + 2 text encoders,
runs the sweep). Or step by step:

```bash
bash scripts/download_coco.sh data/raw/coco
python -m pairdata.coco --images data/raw/coco/val2017 \
    --annotations data/raw/coco/annotations/captions_val2017.json --out data/prepared/coco
python scripts/embed.py --data data/prepared/coco --slot image --encoder dinov2_b14 --smoke
python scripts/embed.py --data data/prepared/coco --slot image --encoder dinov2_b14
# ... one call per encoder in configs/pilot_coco.yaml ...
python scripts/run_study.py configs/pilot_coco.yaml --quick   # 3 draws, smallest k
python scripts/run_study.py configs/pilot_coco.yaml           # full
```

`results/pilot_coco/report.md` ends with the **go / no-go** line: whether the rotation
curves of different image encoders have non-overlapping 95 % CIs at small anchor counts.

## Full studies

| Study | Prepare | Embed where | Config |
|---|---|---|---|
| Image–text (RQ1) | `pairdata.coco`, `pairdata.flickr30k` | Kaggle | `coco_full.yaml` |
| Multi-view (RQ2) | `pairdata.panoptic --seq ... --cams 00_00 00_15` | Kaggle | `panoptic.yaml` |
| Video–IMU / audio (RQ2) | `pairdata.synced` per video, then `pairdata.merge` | RunPod (`scripts/runpod_video.sh`) | `epic_video_imu.yaml` |
| Transfer (Table 2) | `pairdata.utd_mhad` | RunPod | `utd_mhad.yaml` (`labels: true`) |
| Spectral gap (RQ3) | needs `t` (and `seq`) in meta.csv | – | `spectral_gap.py real <config>` |
| Table 3 | – | – | `alignment_scores.py <config> --n 500 1000 4000` |

`python scripts/list_encoders.py --markdown` prints the encoder table for the appendix
(checkpoint, layer, pooling, size): every encoder setting lives in
`encoders/registry.py` and nowhere else. Every embedding also gets a `.json` sidecar with
the settings and library versions it was made with.

## Outputs of a study (`results/<name>/`)

| File | Content |
|---|---|
| `raw.csv` | one row per (pair, k, m, draw, method): R@1/5/10 both directions, median rank, `pair_cos`, ridge alpha, transfer accuracies |
| `summary.csv` | mean and 95 % t-interval over draws |
| `efficiency.csv` | Table 1: m50, m80 (anchors to reach 50 % / 80 % of the ridge plateau), AUC over log m |
| `transfer.csv` | Table 2 (labelled datasets) |
| `alignment_scores.csv` | Table 3: raw and permutation-calibrated mutual kNN and CKA |
| `figures/` | Fig. 2 anchor curves, Fig. 3 method comparison, Fig. 4 gap vs error (PNG + PDF) |
| `report.md` | all tables in Markdown, plus the go / no-go reading |

## Design decisions to know about (and to state in the paper)

**PCA is fitted on the unpaired pool, not on the anchors (default `pca_fit: pool`).**
The plan says "PCA fit on anchors only, to avoid leakage". The leakage that matters is
the test set, and the pool never contains test items. Fitting each modality's PCA on its
own unpaired pool uses no pairing information, and it keeps k fixed: with anchors-only
PCA the dimension is capped at m − 1, so at m = 10 every method works in 9 dimensions
and the curve mixes two effects. `pca_fit: anchors` is implemented for the strict variant;
run it as an ablation.

**Report `pair_cos` next to Recall.** Recall only checks neighbour order, and it forgives
a general linear distortion: in the synthetic demo a map with singular values spread over
400× still gets rotation R@1 within 2–4 % of the linear map, while the mean cosine to the
true partner shows a 15 % gap. For H2 ("only a rotation") the geometric metric is the
sharper test.

**k above the signal dimension penalises the rotation.** Ridge can down-weight noise
dimensions; a rotation cannot. In the demo, rotation/linear `pair_cos` drops from 0.99 to
0.92 for the exact-rotation encoder going from k = 32 to k = 64. Always show several k.

**Ties in retrieval are broken at random** (in expectation), so a collapsed embedding
scores chance, not zero and not perfect.

**Fixed test gallery.** The same 1000 test pairs (seeded) are used for every draw, m and
method of a study, so curves are comparable; anchors are drawn from the rest.

**Identity control** is evaluated in the raw space and only when both encoders share a
dimension (e.g. `clip_b16` ↔ `clip_text_b16`); after separate PCA the bases are unrelated.

**Calibrated scores** subtract a permutation null (shuffled pairing) and rescale so 0 =
chance, 1 = perfect. This follows the idea in Gröger et al. (ICML 2026); check their
exact definition before comparing numbers with theirs.

**Spectral gap (Angle A)** uses a self-tuning Gaussian kernel (bandwidth = distance to the
7th neighbour) on features, and a Gaussian time kernel within a sequence for real data,
so the kernel is never the identity (the rebuttal's vacuous case). A global
median-distance bandwidth was tried first and failed the synthetic check (it grows with
cluster separation and erases the block structure).

## Results so far (18 Dec 2026)

Reports with all tables: `results/<study>/report.md`. Rotation = orthogonal Procrustes.

### RQ1: image–text anchor efficiency (COCO 5K, Flickr30k 8K; 1,000-pair test galleries)

Rotation Recall@1 at m = 2,500, k = 128 (chance 0.001):

| image ↓ / text → | CLIP-text | MPNet | MiniLM | Qwen-1.5B | Qwen-0.5B | GPT-2 |
|---|---|---|---|---|---|---|
| SigLIP | 0.375 / 0.539 | 0.351 / 0.529 | 0.309 / 0.445 | 0.153 / 0.215 | 0.142 / 0.209 | 0.051 / 0.045 |
| CLIP | 0.326 / 0.444 | 0.302 / 0.442 | 0.265 / 0.368 | 0.144 / 0.186 | 0.133 / 0.175 | 0.052 / 0.045 |
| DINOv2 | 0.204 / 0.358 | 0.190 / 0.331 | 0.175 / 0.275 | 0.083 / 0.134 | 0.085 / 0.132 | 0.039 / 0.038 |
| I-JEPA | 0.126 / 0.141 | 0.118 / 0.112 | 0.105 / 0.099 | 0.061 / 0.051 | 0.057 / 0.050 | 0.028 / 0.015 |
| MAE | 0.025 / 0.020 | 0.028 / 0.021 | 0.029 / 0.019 | 0.016 / 0.012 | 0.014 / 0.011 | 0.008 / 0.004 |

(COCO / Flickr30k.)

* **The order is contrastive > self-distillation > JEPA > reconstruction in every column**
  of both datasets except GPT-2, where all encoders are near chance. **H1 is not supported on image–text**
  (plan scenario B).
* The difference is mostly the **ceiling**, not the speed: relative to its own plateau,
  each encoder except MAE reaches 50 % at m50 = 194–291 anchors on COCO (MPNet, k = 128);
  on Flickr30k 219–620.
* **Layer ablation:** I-JEPA's alignment rises with depth (L16 < L24 < L28 ≈ final), so its
  rank is not a layer artifact. Training data is the open confound (I-JEPA: ImageNet-1k).
* **Text side:** sentence encoders (MPNet, MiniLM) beat next-token LMs; Qwen-1.5B is only
  marginally better than Qwen-0.5B (≤ 0.011), so LM scale barely helps. GPT-2 middle layers help a little; Qwen's do not.
* **Identity control:** CLIP image ↔ CLIP text in the model's own shared space, with no
  fitting, scores 0.487 (COCO) / 0.696 (Flickr), above any fitted rotation (0.326 / 0.444).
  Separate PCA plus a rotation loses part of an alignment that exists.

### RQ2: is one rotation enough?

Rotation as a fraction of the linear map at the largest m. `pair_cos` = mean cosine to the
true partner; Recall forgives distortions that preserve neighbour order.

| Setting | pair_cos rotation / linear |
|---|---|
| Image–text (COCO, Flickr; excluding MAE and GPT-2) | 0.61–0.86, median ≈ 0.76 |
| Panoptic, **same encoder on both cameras** | 0.79–0.91 (CLIP 0.86, DINOv2 0.79, I-JEPA 0.85, MAE 0.91) |
| Panoptic, different encoders | 0.62–0.81 |
| UTD-MHAD video → wrist IMU | 0.43–0.63 |
| EPIC video → head IMU / → audio / audio → IMU | 0.40–0.66 / 0.70–0.75 / 0.44–0.65 |
| *Reference: exact rotation + noise (synthetic), k = 64 / 32* | *0.92 / 0.99* |

* **The ratio is not absolute:** even an exact rotation plus noise scores 0.92 at k = 64,
  because ridge regression denoises. Read it against that reference, at fixed k.
* **Closest to the theorem:** the same encoder viewing two synchronised cameras (the
  "two observations of one world state" premise) sits near the noisy-rotation reference:
  consistent with a rotation up to noise. Cross-modal pairs (video/audio → IMU) are far below it.
* Panoptic retrieval within ±1 s (`R@1_tol`, same encoder, k = 64, m = 2,500): MAE 0.34,
  I-JEPA 0.16, DINOv2 0.11, CLIP 0.11; random rotation ≈ 0.005. Exact-frame Recall is lower
  because neighbouring frames in a held-out 30 s block are near-duplicates.

### Sensors: UTD-MHAD video → wrist IMU (861 sequences, 27 actions)

* Video encoder order: **V-JEPA 2 > VideoMAE ≈ DINOv2 (per frame)**. On sensor data the JEPA
  encoder comes first, the reverse of image–text.
* **Zero-shot transfer** (Table 2, k = 64, m = 500): an action classifier trained only on IMU
  embeddings, applied to bridged V-JEPA 2 video, scores **0.80** through a linear map and
  0.46 through a rotation (IMU-only 0.93; majority-class rate 0.06, uniform chance 0.037;
  random split, 250 test sequences).

### RQ3: spectral gap

* Synthetic worlds: the estimator recovers the known gap (Spearman 0.77, p = 4e-5). A larger
  gap goes with **lower subspace error** (ρ = −0.55, p = 0.009) but **higher instance error**
  (ρ = +0.64). State H3 in terms of subspace recovery. The relation is carried by the
  well-separated worlds: without the 3 largest-gap worlds, subspace ρ = −0.36 (p = 0.15).
* **Real data: not supported.** With the validated feature-space pair kernel, gap vs.
  subspace error (r = 4 / 8): Panoptic −0.31 / −0.32 (n = 16), EPIC video→audio −0.03 / −0.31,
  video→IMU +0.20 / +0.77 (n = 6), audio→IMU +0.60 / +0.80 (n = 4). No consistent sign,
  nothing significant after correction. Real gaps (~1e-3 – 3e-2) are far smaller than synthetic
  ones (up to 0.7).
* An earlier real-data kernel (time × both feature kernels) was degenerate on long recordings
  (gaps 1e-16 – 1e-5); its correlations were noise and are withdrawn. Degenerate settings are
  now flagged in `spectral_correlations.csv`.

### Calibrated alignment scores (Table 3)

Agree with anchor efficiency on Panoptic (an encoder paired with itself scores highest for MAE
0.86, I-JEPA 0.77, CLIP 0.68 calibrated CKA, but not for DINOv2). On COCO mutual kNN ranks DINOv2 above CLIP while CKA and
anchor efficiency rank CLIP first: report both.

### Sensors: EPIC-KITCHENS-100 (20 videos, 54 min, 1,626 synchronised 2-s windows)

The 1,000-window test set (whole 30-s blocks) leaves about 600 anchors, so the curves stop at m = 500.
Retrieval within ±2 s (`R@1_tol`, k = 128, m = 500); the random-rotation and shuffled controls sit at 0.003.

| Pair | Rotation | Best linear | pair_cos rotation / linear |
|---|---|---|---|
| Video → IMU | V-JEPA 2 0.031–0.043, VideoMAE 0.019–0.029, DINOv2 0.021–0.028 | V-JEPA 2 0.071–0.079 | 0.40–0.66 |
| Video → audio | V-JEPA 2 0.044, DINOv2 0.042–0.048, VideoMAE 0.018–0.023 | ≈ rotation (V-JEPA 2: 0.043–0.047) | 0.70–0.75 |
| Audio → IMU | 0.008–0.011 | 0.009–0.013 | 0.44–0.67 |

* **Video → IMU:** V-JEPA 2 again leads, by both linear-map recall and calibrated CKA
  (0.39 vs. 0.27 for VideoMAE and 0.22 for DINOv2, IMU-JEPA). The rotation gets about half
  of the linear map's recall: the same picture as UTD-MHAD.
* **Video → audio:** the rotation matches the linear map in retrieval, and the pair_cos ratio
  is the highest among the sensor pairs, though still below the image–text median (0.76).
* **Audio → IMU:** barely above the controls (about 3×). It is the weakest pair.
* Absolute recall is low (1,000-item gallery of egocentric kitchen footage, much of it
  near-static). Every number is still ≥ 10× above the controls except audio → IMU.

### Checks added after review (`scripts/revision_checks.py`)

* **Panoptic identity control** (same encoder, two cameras, no fitting), R@1 within ±1 s:
  MAE 0.11, I-JEPA 0.04, DINOv2 0.03, CLIP 0.09, against 0.34, 0.16, 0.11, 0.11 for the fitted
  rotation (k = 64). The same-encoder rotation result is not trivial.
* **EPIC video → IMU**: V-JEPA 2 beats VideoMAE and DINOv2 in 20/20 paired anchor draws for
  both IMU encoders (Wilcoxon p < 1e-4).
* **H2 verdict**: supported only for one encoder viewing two cameras; contradicted for
  cross-modal sensor pairs (video–IMU 0.40–0.66 and video–audio 0.70–0.75 are not above the
  image–text median 0.76).

## Verification status

Run on real data (Kaggle T4): every image and text encoder in the registry except
`siglip_text_b16`; CLAP and AST on audio; V-JEPA 2, VideoMAE and DINOv2-per-frame on video; both IMU encoders;
`pairdata.coco`, `flickr30k` (Parquet mirror), `panoptic` (5 sequences) and `utd_mhad`.
The EPIC CSV header matches the `pairdata.synced` defaults (`Milliseconds`, ~195 Hz).

Still open:

* The text JEPA of Balestriero & LeCun is not in the registry: add it when their code is
  released (a new `EncoderSpec` and, if needed, a loader in `encoders/hf.py`).
* No AudioMAE checkpoint loadable without custom code was chosen; `ast_audioset`
  (supervised) stands in.
* IMU encoders are trained per dataset on its anchor pool only (UTD-MHAD: random split,
  test 250; EPIC: 30 s block split, test 1,000), with the sweep's split seed.
