# One Rotation Away: technical research report

Complete technical record of the JEPA Platonic bridging project: questions, data, methods,
every study run, results, the measurement errors found along the way and how they changed
the conclusions, and how to reproduce everything. The paper draft is `paper/main.tex`
(`paper/main.pdf`); this report is the longer engineering and evidence record behind it.

Status: all experiments complete (18 Dec 2026). Open items are listed in §12.

---

## 1. Summary of findings

| Question | Verdict | Key evidence |
|---|---|---|
| **RQ1 / H1**: Do JEPA encoders need fewer anchors for a rotation bridge? | **Not supported on image–text; weakly supported on sensors.** | Image–text order contrastive > self-distillation > JEPA > reconstruction in all 60 COCO/Flickr cells. On video→IMU, V-JEPA 2 ranks first (UTD-MHAD and EPIC). |
| **RQ2 / H2**: Is one rotation enough when pairs observe the same world state? | **Supported only for one encoder viewing two cameras; contradicted for cross-modal sensor pairs.** | Same encoder, two cameras: rotation/linear `pair_cos` 0.79–0.91, near the 0.92 of an exact rotation plus noise, and far above the unfitted identity map. Cross-modal synchronized pairs are not above the image–text median 0.76 (video→audio 0.70–0.75) or are below it (video→IMU 0.40–0.66). |
| **RQ3 / H3**: Does the spectral gap of the pair kernel predict alignment? | **Synthetic: yes, for subspace error, carried by well-separated worlds. Real data: not supported.** | Synthetic ρ(gap, subspace error) = −0.55, p = 0.009 (−0.36, p = 0.15 without the 3 largest-gap worlds). Real data (4 datasets): signs inconsistent (−0.31 to +0.60 at r = 4), none significant. |

Additional findings:

* The difference between encoders is mostly the **plateau**, not the speed: every encoder
  except MAE reaches 50 % of its own plateau within 194–291 anchors on COCO (MPNet, k = 128);
  on Flickr30k 219–620 (I-JEPA 620, never reaching 80 %).
* **Identity control**: CLIP image ↔ CLIP text in their shared space, unfitted, beats any
  fitted rotation (R@1 0.487 vs 0.326 on COCO; 0.696 vs 0.444 on Flickr30k).
* **Zero-shot transfer**: an IMU action classifier applied to bridged V-JEPA 2 video reaches
  0.80 accuracy through a linear map, 0.46 through a rotation (27 classes; majority-class
  rate 0.06, uniform chance 1/27 ≈ 0.037; random split, 250 test sequences).
* **Video→audio (EPIC)** is the one cross-modal pair where the rotation matches the linear map
  in retrieval.
* **EPIC significance**: V-JEPA 2 beats VideoMAE and DINOv2 for video→IMU in 20/20 paired
  anchor draws for both IMU encoders (Wilcoxon p < 1e-4; draws share one test set).

---

## 2. Research questions and hypotheses

Background: Balestriero & LeCun (arXiv:2610.39302) prove that JEPAs trained on different
modalities learn the same representation up to an orthogonal transform, *if* their positive
pairs are two observations of the same world state. Li (arXiv:2611.16182) argues that premise
makes the result vacuous for image–caption data.

* **H1 (anchor efficiency).** A Procrustes rotation reaches a given retrieval accuracy with
  fewer paired anchors for JEPA encoders than for contrastive, self-distillation,
  reconstruction or next-token encoders.
* **H2 (rotation sufficiency).** The gap between the rotation and an unconstrained linear map
  is smaller when the pairs observe the same world state (synchronized sensors) than when
  they do not (image–text).
* **H3 (spectral gap).** A larger spectral gap of the empirical pair kernel predicts lower
  alignment error. Synthetic experiments (§8.6) showed H3 must name the error: it holds for
  top-r subspace error and is reversed for instance retrieval error.

---

## 3. System overview

```
bridge/        core library (numpy / scikit-learn; CPU)
  preprocess.py  centre -> L2 -> PCA(k) -> L2; Reducer fitted on the unpaired pool
  maps.py        Procrustes, Ridge (RidgeCV, LOO alpha), CCA, RandomRotation, Shuffled, Identity
  metrics.py     retrieval (R@k, medr, pair_cos, R@1_tol), mutual kNN, CKA, calibration,
                 subspace error, anchor efficiency (m50/m80/AUC), CIs, Spearman
  sweep.py       anchor sweep: split -> PCA -> m anchors x draws -> every bridge -> metrics
  transfer.py    zero-shot classifier transfer through a bridge
  spectral.py    time kernel, self-tuning feature kernel, normalized spectrum, bootstrap gap,
                 synthetic worlds with a known gap
  plotting.py    figures (fixed colour per encoder family / method)
encoders/      registry (18 specs), Hugging Face loaders, IMU encoders (JEPA-style, SimCLR)
pairdata/      dataset preparers: COCO, Flickr30k, Panoptic, synced video+IMU+audio (EPIC),
               UTD-MHAD, merge; common "Prepared" on-disk format
scripts/       embed.py, run_study.py, make_figures.py, alignment_scores.py,
               spectral_gap.py, train_imu.py, paper_assets.py, demo_synthetic.py, ...
configs/       one YAML per study
kaggle/        kernel builder + job scripts (GPU embedding runs)
results/       one folder per study: raw.csv, summary.csv, efficiency.csv, report.md, figures/
paper/         main.tex, figs/, tables/ (generated by scripts/paper_assets.py)
tests/         16 unit tests (pytest), all passing
```

Data flow: **prepare** (pairdata) → **embed** on GPU (scripts/embed.py, Kaggle) →
**sweep** on CPU (scripts/run_study.py) → **report/figures** (make_figures.py,
paper_assets.py). Embeddings are stored as `embeddings/<dataset>/<slot>__<encoder>.npy` with a
JSON sidecar; every downstream step works from these files alone.

---

## 4. Data

| Dataset | Pairs | Modalities | Split | Test | Max anchors |
|---|---|---|---|---|---|
| COCO val2017 | 5,000 | image, first caption | random (seeded) | 1,000 | 2,500 |
| Flickr30k (`lmms-lab/flickr30k` Parquet) | 8,000 random | image, first caption | random | 1,000 | 2,500 |
| CMU Panoptic, 5 sequences (171204_pose3, 171026_pose3, 161029_sports1, 171026_pose2, 170407_haggling_a1) | 3,943 | HD cams 00_00 and 00_15 at 2 fps | 30-s time blocks | 500 | 2,500 |
| EPIC-KITCHENS-100, 20 extension videos (P01–P04), 54 min | 1,626 | 2-s windows: video, GoPro accel+gyro (50 Hz), audio (16 kHz) | 30-s time blocks | 1,000 | 500 (pool ≈ 600) |
| UTD-MHAD | 861 sequences, 27 actions | RGB video, wrist IMU | random | 250 | 500 |
| Synthetic (sanity) | 5,000 | known maps: exact rotation, linear mix, nonlinear, lossy (+ noise 0.6) | random | 1,000 | 2,500 |

Notes:

* **Time-blocked split** (`split: block`, `block_seconds: 30`): the test set consists of whole
  30-s blocks, so no test frame has a near-duplicate neighbour among the anchors.
* **EPIC sizing**: the extension videos are short, so 1,626 windows total. The 1,000-window
  test set was kept because the IMU encoders were trained on the complementary anchor pool
  with the same seed; a smaller test set would leak IMU training windows into the test set.
* EPIC-KITCHENS is licensed for non-commercial research only.

---

## 5. Encoders

All frozen, final layer unless stated (layer ablation in §8.1). Generated by
`scripts/list_encoders.py --markdown`; paper Table I.

| Encoder | Modality | Objective | Checkpoint | Pooling | Params (M) |
|---|---|---|---|---|---|
| I-JEPA | image | JEPA | facebook/ijepa_vith14_1k | mean (no CLS) | 632 |
| DINOv2 | image | self-distillation | facebook/dinov2-base | CLS | 86 |
| CLIP | image | contrastive | openai/clip-vit-base-patch16 | projected | 86 |
| SigLIP | image | contrastive | google/siglip-base-patch16-224 | projected | 93 |
| MAE | image | reconstruction | facebook/vit-mae-base (mask ratio 0) | mean | 86 |
| CLIP-text | text | contrastive | openai/clip-vit-base-patch16 | projected | 63 |
| MiniLM | text | sentence | all-MiniLM-L6-v2 | mean | 23 |
| MPNet | text | sentence | all-mpnet-base-v2 | mean | 110 |
| GPT-2 | text | next-token | openai-community/gpt2 | mean | 124 |
| Qwen-0.5B / 1.5B | text | next-token | Qwen/Qwen2.5-0.5B / 1.5B | mean | 494 / 1,540 |
| V-JEPA 2 | video | JEPA | facebook/vjepa2-vitl-fpc64-256 (16 frames) | mean | 300 |
| VideoMAE | video | reconstruction | MCG-NJU/videomae-base (16 frames) | mean | 86 |
| DINOv2 (per frame) | video | self-distillation | facebook/dinov2-base, 8 frames averaged | CLS | 86 |
| CLAP | audio | contrastive | laion/clap-htsat-unfused (48 kHz) | projected | 30 |
| AST | audio | supervised | MIT/ast-finetuned-audioset (16 kHz) | pooler | 86 |
| IMU-JEPA | IMU | JEPA-style (EMA target, span masking, predictor) | trained here | mean | 0.3 |
| IMU-SimCLR | IMU | contrastive (NT-Xent) | trained here | mean | 0.3 |

* `siglip_text_b16` is registered but not used in any reported study.
* AST stands in for an AudioMAE checkpoint (none loadable without custom code).
* IMU encoders: Conv + Transformer backbone; trained per dataset on its **anchor pool only**
  (UTD-MHAD: random split, test 250; EPIC: 30-s block split, test 1,000).
* MAE: masking was disabled and verified deterministic.

---

## 6. Methods

### 6.1 Preprocessing
Centre → L2-normalize → PCA to k → L2-normalize. Mean and PCA basis are fitted on each
modality's **unpaired pool** (never the test set, no pairing information), so k does not
depend on m (`pca_fit: pool`). Fitting PCA on the anchors only caps k at m−1 and is an
ablation (`pca_fit: anchors`). k ∈ {64, 128, 256} for image–text, {32, 64, 128} for sensors.

### 6.2 Bridges and controls
* **Rotation (Procrustes)**: R = UVᵀ from SVD(XₐᵀYₐ).
* **Linear map (ridge)**: RidgeCV, no intercept, α ∈ logspace(−3, 3, 13) by efficient LOO.
* **CCA**: regularized (ridge 0.1·tr(C)/d), min(k, m−1) components.
* **Controls**: Haar-random rotation (chance floor), rotation fitted on shuffled anchors,
  identity map in raw space when both encoders share an embedding space (CLIP↔CLIP-text).

### 6.3 Metrics
* **Retrieval**: cosine similarity in bridged space, both directions; Recall@1/5/10, median
  rank. Ties are broken at random in expectation (tolerance 1e-9).
* **pair_cos**: mean cosine between each bridged item and its true partner. A geometric
  measure that ranking metrics hide.
* **R@1_tol** (temporal data): a retrieval counts as correct if the retrieved item is from
  the same recording within ±`match_seconds` (Panoptic 1 s, EPIC 2 s).
* **Anchor efficiency**: m50 / m80 = anchors for the rotation to reach 50 % / 80 % of the
  plateau, where the plateau is the **best of rotation, ridge and CCA** at the largest m;
  plus AUC over log m.
* **Alignment scores**: mutual kNN and linear CKA, raw and calibrated against a permutation
  null, (s − μ₀)/(1 − μ₀).
* **Uncertainty**: means and 95 % t-intervals over 10–20 anchor draws.

### 6.4 Zero-shot transfer
A classifier (StandardScaler + logistic regression) trained on modality-2 pool embeddings is
applied to bridged modality-1 test items. Reported with within-modality accuracy and chance.

### 6.5 Spectral gap
* Normalized operator D^{-1/2} K D^{-1/2}; gap λ_r − λ_{r+1}; node-subsampling bootstrap
  (80 % of nodes) for intervals.
* Feature kernel: self-tuning Gaussian (Zelnik-Manor & Perona 2004, k-th neighbour bandwidth,
  knn = 7) on PCA-64 embeddings.
* **Real-data pair kernel (final)**: K = K_x ⊙ K_y (feature kernels of both encoders on the
  same items). This is the estimator validated on synthetic worlds.
* Subspace error = 1 − mean cos² of the principal angles between the top-r principal
  subspaces of XR and Y. Instance error = 1 − Recall@1 at m = 100.
* Settings with median gap < 1e-4 are flagged **degenerate** and get no correlation.

---

## 7. Compute and runs

| Run | Where | Duration | Steps | Failures |
|---|---|---|---|---|
| Week-0 pilot (COCO, 4 image + 2 text encoders) | Kaggle T4 | ~20 min | — | 0 |
| `imagetext` (COCO + Flickr30k, all image/text encoders, layer variants) | Kaggle T4 | 33 min | 65 | 0 |
| `sensors_a` (Panoptic + UTD-MHAD, IMU training) | Kaggle T4 | 40 min | 57 | 0 |
| `sensors_b` (EPIC: 20 videos download, prepare, embed, IMU training) | Kaggle T4 | 7.2 h (mostly ~25 min/video downloads) | 121 | 0 |
| All sweeps, alignment scores, spectral analysis | laptop CPU | ~1–2 h per large study | — | 0 |

RunPod budget (US$10) was not needed. Kaggle kernels were private. COCO embeddings from the
pilot and from `imagetext` are identical (min cosine 1.0), confirming deterministic encoding.

---

## 8. Results

All numbers from `results/<study>/` (raw.csv → summary.csv / efficiency.csv / report.md).

### 8.1 RQ1: image–text anchor efficiency

Rotation Recall@1 at m = 2,500, k = 128, COCO / Flickr30k (chance 0.001):

| image ↓ / text → | CLIP-text | MPNet | MiniLM | Qwen-1.5B | Qwen-0.5B | GPT-2 |
|---|---|---|---|---|---|---|
| SigLIP | 0.375 / 0.539 | 0.351 / 0.529 | 0.309 / 0.445 | 0.153 / 0.215 | 0.142 / 0.209 | 0.051 / 0.045 |
| CLIP | 0.326 / 0.444 | 0.302 / 0.442 | 0.265 / 0.368 | 0.144 / 0.186 | 0.133 / 0.175 | 0.052 / 0.045 |
| DINOv2 | 0.204 / 0.358 | 0.190 / 0.331 | 0.175 / 0.275 | 0.083 / 0.134 | 0.085 / 0.132 | 0.039 / 0.038 |
| I-JEPA | 0.126 / 0.141 | 0.118 / 0.112 | 0.105 / 0.099 | 0.061 / 0.051 | 0.057 / 0.050 | 0.028 / 0.015 |
| MAE | 0.025 / 0.020 | 0.028 / 0.021 | 0.029 / 0.019 | 0.016 / 0.012 | 0.014 / 0.011 | 0.008 / 0.004 |

Anchor efficiency, image → MPNet, k = 128 (plateau = best of rotation/ridge/CCA; ridge set it
in every row):

| Image | COCO final | plateau | m50 | m80 | Flickr final | m50 | m80 |
|---|---|---|---|---|---|---|---|
| SigLIP | 0.351 | 0.367 | 194 | 730 | 0.529 | 219 | 783 |
| CLIP | 0.302 | 0.347 | 226 | 1,286 | 0.442 | 290 | 1,464 |
| DINOv2 | 0.190 | 0.205 | 237 | 1,002 | 0.331 | 311 | 1,126 |
| I-JEPA | 0.118 | 0.131 | 291 | 1,312 | 0.112 | 620 | never |
| MAE | 0.028 | 0.101 | never | never | 0.021 | never | never |

* Order identical in every column except GPT-2, where all encoders are near chance
  (COCO: CLIP 0.052 > SigLIP 0.051; Flickr30k: tied at 0.045).
* I-JEPA is the largest image encoder (ViT-H, 632M) yet ranks below the 86M models, so its
  rank is not a size effect.
* **Text side**: sentence encoders > next-token LMs; Qwen-1.5B is only marginally better than
  Qwen-0.5B (−0.002 to +0.011; significant in 7 of 10 cells, paired t over draws).
* **Layer ablation** (`coco_layers`, k = 128): I-JEPA vs MiniLM rises with depth
  (L16 0.030, L24 0.081, L28 0.112, final 0.104), so its rank is not a layer artifact.
  GPT-2 L8 slightly beats its final layer (0.072 vs 0.052 with CLIP); Qwen-0.5B L12 is worse
  than final. Order unchanged.
* **Identity control**: CLIP↔CLIP-text unfitted R@1 0.487 (COCO), 0.696 (Flickr30k).

### 8.2 RQ2: rotation vs linear map

`pair_cos` ratio = rotation / max(ridge, CCA) at the largest m:

| Setting | k | min – max | median |
|---|---|---|---|
| Image–text, COCO (excl. MAE, GPT-2) | 128 | 0.64 – 0.84 | 0.77 |
| Image–text, Flickr30k (excl. MAE, GPT-2) | 128 | 0.61 – 0.86 | 0.75 |
| Panoptic, same encoder both cameras | 64 | 0.79 – 0.91 | 0.86 |
| Panoptic, different encoders | 64 | 0.62 – 0.81 | 0.72 |
| UTD-MHAD video → wrist IMU | 64 | 0.43 – 0.63 | 0.59 |
| EPIC video → head IMU | 128 | 0.40 – 0.66 | 0.57 |
| EPIC video → audio | 128 | 0.70 – 0.75 | 0.72 |
| EPIC audio → head IMU | 64 | 0.44 – 0.65 | 0.54 |
| **Reference: exact rotation + noise (synthetic)** | 64 / 32 | 0.92 / 0.99 | — |

**Interpretation caveat (important).** The ratio of a *true* rotation is below 1: ridge
predicts the conditional mean (higher cosine than a rotated noisy input) and suppresses
noise-only PCA dimensions. A lossy non-orthogonal synthetic map also scores 0.81–0.92. The
ratio is therefore read comparatively at fixed k, against the noisy-rotation reference — not
as "1 = sufficient". Conclusion: same-encoder two-camera pairs are consistent with a rotation
up to noise; cross-modal pairs are not.

### 8.3 Multi-view video (Panoptic)

R@1_tol (±1 s), same encoder on both cameras, k = 64, m = 2,500: MAE 0.34, I-JEPA 0.16,
DINOv2 0.11, CLIP 0.11 (rotation); linear 0.435 / 0.202 / 0.130 / 0.108. Random rotation ≈
0.005. Exact-frame Recall@1 is 0.02–0.17 because neighbouring frames within a held-out 30-s
block are near-duplicates.

### 8.4 Video ↔ IMU / audio

**UTD-MHAD** (test 250, chance R@1 0.004): video encoder order V-JEPA 2 > VideoMAE ≈ DINOv2.
Rotation reaches 16–61 % of the best plateau (set by CCA).

Zero-shot action transfer (k = 64, m = 500, chance 0.06):

| Video | IMU | Rotation | Linear | CCA | Random rot. | IMU-only |
|---|---|---|---|---|---|---|
| V-JEPA 2 | IMU-JEPA | 0.46 | 0.80 | 0.60 | 0.03 | 0.93 |
| V-JEPA 2 | IMU-SimCLR | 0.47 | 0.80 | 0.69 | 0.03 | 0.93 |
| VideoMAE | IMU-JEPA | 0.37 | 0.63 | 0.44 | 0.04 | 0.94 |
| VideoMAE | IMU-SimCLR | 0.40 | 0.62 | 0.55 | 0.04 | 0.93 |
| DINOv2 | IMU-JEPA | 0.32 | 0.63 | 0.37 | 0.04 | 0.95 |
| DINOv2 | IMU-SimCLR | 0.33 | 0.60 | 0.51 | 0.04 | 0.93 |

**EPIC-KITCHENS** (R@1_tol ±2 s, k = 128, m = 500; random-rotation and shuffled controls 0.003):

| Pair | Rotation | Best linear |
|---|---|---|
| V-JEPA 2 → IMU | 0.031 – 0.043 | 0.071 – 0.079 |
| VideoMAE → IMU | 0.019 – 0.029 | 0.058 – 0.068 |
| DINOv2 → IMU | 0.021 – 0.028 | 0.037 – 0.044 |
| V-JEPA 2 → audio | 0.044 | 0.043 – 0.047 |
| DINOv2 → audio | 0.042 – 0.048 | 0.048 – 0.049 |
| VideoMAE → audio | 0.018 – 0.023 | 0.036 |
| Audio → IMU (k = 64) | 0.009 – 0.011 | 0.010 – 0.013 |

(Ranges over the two partner encoders; best linear = max of ridge and CCA per pair.) Absolute recall is low: 1,000-item gallery of
egocentric kitchen footage, much of it near-static.

### 8.5 Calibrated alignment scores (k = smallest of each study, 1,000 test items)

| Data | Pair | mutual kNN | CKA |
|---|---|---|---|
| COCO | SigLIP–MiniLM | 0.34 | 0.57 |
| COCO | CLIP–MiniLM | 0.30 | 0.54 |
| COCO | DINOv2–MiniLM | 0.34 | 0.45 |
| COCO | I-JEPA–MiniLM | 0.20 | 0.33 |
| COCO | MAE–MiniLM | 0.03 | 0.07 |
| Panoptic | MAE–MAE | 0.65 | 0.86 |
| Panoptic | I-JEPA–I-JEPA | 0.53 | 0.77 |
| Panoptic | CLIP–CLIP | 0.31 | 0.68 |
| Panoptic | DINOv2–DINOv2 | 0.33 | 0.54 |
| EPIC | V-JEPA 2–IMU-JEPA | 0.15 | 0.39 |
| EPIC | VideoMAE–IMU-JEPA | 0.11 | 0.27 |
| EPIC | DINOv2–IMU-JEPA | 0.13 | 0.22 |

* CKA agrees with anchor efficiency on COCO (CLIP > DINOv2); mutual kNN does not
  (DINOv2 ≥ CLIP). Flickr30k: kNN ties CLIP and DINOv2 (0.15/0.16 with MiniLM/MPNet).
* Panoptic: self-pairs score highest for MAE, I-JEPA and CLIP, not for DINOv2 (0.54 < 0.64
  with I-JEPA).
* EPIC video→IMU: V-JEPA 2 first under both scores, matching retrieval.

### 8.6 RQ3: spectral gap

**Synthetic validation** (21 worlds, 7 separations × 3 seeds):

* Estimator recovery: Spearman(true gap, estimated gap) = 0.77, p = 4e-5.
* Gap vs **subspace** error: ρ = −0.55, p = 0.009 (larger gap → better subspace recovery).
* Gap vs **instance** error: ρ = +0.64 (larger gap → worse item retrieval: dominant cluster
  structure makes items within a cluster harder to tell apart).
* Most worlds sit at small gaps (median 0.035, max 0.71); the relations are carried by the
  well-separated worlds. Without the 3 largest-gap worlds: recovery ρ = 0.63 (p = 0.005),
  subspace ρ = −0.36 (p = 0.15); without the 6 largest: subspace ρ = −0.06 (n = 15). Real gaps
  lie in this small-gap range (`scripts/revision_checks.py`).

**Real data** (feature-space pair kernel K_x ⊙ K_y; r ∈ {4, 8}; m = 100):

| Dataset | median gap (r = 4) | ρ(gap, subspace error) r = 4 / 8 | ρ(gap, instance error) r = 4 / 8 | n |
|---|---|---|---|---|
| Panoptic | 0.0021 | −0.31 / −0.32 | +0.17 / +0.03 | 16 |
| EPIC video → IMU | 0.0061 | +0.20 / +0.77 | −0.94 (p = 0.005) / +0.09 | 6 |
| EPIC video → audio | 0.0146 | −0.03 / −0.31 | +0.61 / +0.23 | 6 |
| EPIC audio → IMU | 0.0329 | +0.60 / +0.80 | −0.20 / −0.20 | 4 |

* No consistent sign; nothing significant after correction (the p = 0.005 is one of 16 tests).
  **H3 is not supported on real data.**
* Real gaps (~1e-3 – 3e-2) are one to two orders of magnitude below the synthetic ones (up to
  0.7): real embeddings lack the separated cluster structure in which the estimator was validated.
* The time × feature kernels (12 of 16 settings per dataset) are degenerate (median gap < 1e-4)
  and are excluded; see §9, item 10.

---

## 9. Measurement problems found, and how they changed conclusions

Listed because several would have produced publishable-looking but wrong results.

| # | Problem | Symptom | Fix | Effect on conclusions |
|---|---|---|---|---|
| 1 | Ridge assumed to be the upper bound | Rotation beat ridge for GPT-2; CCA beat ridge elsewhere | Plateau = max(rotation, ridge, CCA) | m50/m80 now well-defined for all pairs |
| 2 | Go/no-go gate too lenient | Any above-chance result passed | Require ≥ 10× chance at m ∈ {50, 100, 250} | Pilot still GO |
| 3 | Ties in ranking | R@1 = 0 for constant input | Random tie-break in expectation | Correct chance floors |
| 4 | Synthetic demo too easy | Everything at 1.0 | Noise 0.6, strongly non-orthogonal map; added `pair_cos` | Exposed rotation–linear gap hidden by Recall |
| 5 | Unscaled transfer classifier | Within-modality accuracy varied by bridge (0.46–0.88) | StandardScaler in the pipeline | Within ≈ 0.93 for all; UTD rerun |
| 6 | Near-duplicate frames in temporal data | Low strict R@1 on Panoptic | 30-s block split + R@1_tol | Panoptic rerun; tolerant recall reported |
| 7 | Disconnected recordings in the time kernel | Gap 0 by construction for r < #recordings | Offset r by #recordings | Superseded by #10 |
| 8 | Median-bandwidth kernel | Spectral estimator failed synthetic validation | Self-tuning kernel; fixed tanh saturation | Estimator recovers known gaps (ρ = 0.77) |
| 9 | H3 sign | Synthetic: gap ↔ instance error positive | H3 restated for subspace error | Two error targets reported |
| 10 | **Degenerate real-data spectra** | Time × feature × feature kernel on long recordings gave gaps of 1e-16 – 1e-5; earlier Panoptic (ρ ≈ −0.01 to −0.35) and EPIC (ρ ≈ +0.88) correlations were numerical noise | Feature-space pair kernel (the validated estimator); degenerate settings flagged and excluded | Earlier real-data RQ3 claims **withdrawn**; replaced by §8.6 |
| 11 | **`pair_cos` ratio read as absolute** | Exact rotation + noise scores only 0.92 at k = 64 | Noisy-rotation reference added (Fig. 2) | "One rotation is never sufficient" → "same-encoder pairs are rotation-equivalent up to noise; cross-modal pairs are not" |
| 12 | Paper claim "same-encoder pairs score highest" (Panoptic CKA) | DINOv2 self-pair 0.54 < DINOv2–I-JEPA 0.64 | Claim narrowed to MAE, I-JEPA, CLIP | — |
| 13 | Environment | transformers v5 renamed `torch_dtype`; `datasets` install downgraded huggingface-hub; Flickr30k hub dataset was script-based; Windows cp1252 decoding; mmap file locks on Windows | Version-aware dtype kwarg; Parquet loader without `datasets`; explicit UTF-8; per-part merge | No effect on results |
| 14 | Review of the draft | GPT-2 column broke the "same order" claim; m50 range held only on COCO; "chance 0.06" was the majority-class rate; Qwen-1.5B called "no better"; H2 reported as "supported in direction"; synthetic H3 relation depended on a few worlds | Claims corrected; identity, paired-draw and trimmed-correlation checks added (`scripts/revision_checks.py`) | H2 now reported as contradicted for cross-modal pairs; H3 synthetic qualified |

---

## 10. Threats to validity and limitations

* **Confounds**: objective is confounded with architecture, size and pre-training data
  (I-JEPA: ImageNet-1k only; CLIP/SigLIP: hundreds of millions of image–text pairs; V-JEPA 2
  is larger than VideoMAE/DINOv2). H1 conclusions are about these checkpoints, not objectives
  in isolation.
* **Scale**: models up to ViT-H and 1.5B-parameter LMs; one layer per model outside the ablation.
* **Data subsets**: 5k COCO, 8k Flickr30k, 5 Panoptic sequences, 54 min of EPIC (anchors ≤ 500,
  low absolute recall), 861 UTD sequences.
* **IMU encoders** are small (0.3M), trained here; not foundation models.
* **No text JEPA**: the theorem could not be tested with JEPAs on both sides of an image–text pair.
* **RQ3 power**: 4–16 encoder pairs per dataset; correlations have little power, and many
  (kernel, r) settings were examined (reported in full in `spectral_correlations.csv`).
* **`pair_cos` ratio** depends on k and noise level (§8.2); comparisons are made at fixed k.
* **Literature descriptions** of the 2026 papers in the paper draft are based on their titles
  and the project plan; verify against the papers before submission.

---

## 11. Reproduction

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows paths
python -m pytest -q tests                                              # 16 tests
python scripts/demo_synthetic.py                                       # 3-min CPU sanity check

# GPU embedding (Kaggle; token in KAGGLE_API_TOKEN, never in files)
python kaggle/build_kernel.py <pilot|imagetext|sensors_a|sensors_b>
kaggle kernels push -p kaggle/build/<job>
kaggle kernels output <user>/jepa-plato-<job> -p kaggle/output/<job>
# copy kaggle/output/<job>/embeddings/* -> embeddings/, prepared_meta -> data/prepared/,
# checkpoints_* -> checkpoints/

# CPU analysis (each study)
python scripts/run_study.py configs/<study>.yaml          # resumable via raw.csv
python scripts/alignment_scores.py configs/<study>.yaml
python scripts/spectral_gap.py synthetic
python scripts/spectral_gap.py real configs/<temporal study>.yaml

# Paper
python scripts/paper_assets.py          # paper/figs + paper/tables from results/
cd paper && pdflatex main.tex && pdflatex main.tex
```

Studies: `synthetic`, `pilot_coco`, `coco_full`, `flickr30k`, `coco_layers`, `panoptic`,
`utd_mhad`, `epic_video_imu`, `epic_video_audio`, `epic_audio_imu`.

---

## 12. Open items

1. Verify the descriptions of the 2026 papers [2]–[6] and the "first test on synchronized
   sensors" novelty claim against the literature.
2. Cross-subject UTD-MHAD split (the current split is random over sequences).
3. Size-matched video encoders (VideoMAE-large, DINOv2-large) to separate V-JEPA 2's lead
   from model size.
4. Optional strengthening: more EPIC footage (anchors to 2,500), a text JEPA when available,
   a noise-matched rotation reference per real pair (instead of one synthetic reference).

---

## 13. Artifact index

| Path | Contents |
|---|---|
| `results/<study>/raw.csv` | every (pair, k, m, draw, method) row with all metrics |
| `results/<study>/summary.csv`, `summary_tol.csv` | means and 95 % CIs |
| `results/<study>/efficiency.csv` | m50, m80, AUC, plateau, set-by |
| `results/<study>/report.md` | human-readable tables per study |
| `results/<study>/alignment_scores.csv` | raw and calibrated mutual kNN / CKA |
| `results/<study>/spectral_gaps.csv`, `spectral_correlations.csv` | RQ3 per setting (degenerate flagged) |
| `results/spectral_synthetic/` | synthetic validation of the estimator |
| `results/utd_mhad/transfer.csv` | zero-shot transfer |
| `paper/figs/rotation_linear_ratio.csv` | per-pair data behind Fig. 2 |
| `kaggle/output/<job>/run_log.json` | per-step timings and return codes of GPU runs |
| `logs/` | console logs of the CPU runs |
