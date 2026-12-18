# One Rotation Away

This repository holds the code, results and paper for my study *"One Rotation Away:
Anchor-Efficient Cross-Modal Bridging of JEPA Representations and the Limits of the Platonic
Representation Theorem"* (paper: [`paper/main.pdf`](paper/main.pdf); full technical report:
[`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)).

A recent theorem says that JEPAs trained on different modalities learn the same
representation up to a rotation, as long as their positive pairs are two observations of the
same world state. I wanted to see what that means in practice. So I took frozen, publicly
available encoders, fitted an orthogonal rotation (Procrustes) between them from m paired
*anchors*, and measured cross-modal retrieval as m grows. I compared the rotation with an
unconstrained linear map, CCA and chance controls. I did this across training objectives
(JEPA, contrastive, self-distillation, reconstruction, next-token) and across modalities:
image–text, multi-view video, video–IMU and video–audio.

## What I found

* **Bridging is cheap; the objective sets the ceiling, not the rate.** On COCO every image
  encoder except MAE reaches half of its plateau within 194–291 anchors (219–620 on
  Flickr30k).
* **Bridged sensors support zero-shot transfer.** An action classifier trained only on IMU
  embeddings labels bridged V-JEPA 2 video with 0.80 accuracy on 27 UTD-MHAD actions, through
  a linear map fitted on 500 pairs (IMU-only 0.93; rotation 0.46).
* **A JEPA video encoder bridges best to IMU.** V-JEPA 2 ranks first for video → IMU on both
  UTD-MHAD (wrist) and EPIC-KITCHENS (head-mounted).
* **A rotation recovers 40–91 % of what a linear map achieves** in partner cosine.

My three pre-stated hypotheses held only in part:

| Hypothesis | Verdict |
|---|---|
| H1: JEPA encoders need fewer anchors | Not supported on image–text (contrastive > self-distillation > JEPA > reconstruction). Weakly supported on sensors, where V-JEPA 2 leads but is also the largest video encoder. |
| H2: one rotation is close to sufficient when pairs observe the same world state | Supported only when one encoder views two synchronized cameras. Contradicted for cross-modal sensor pairs, which are no closer to a rotation than image–text. |
| H3: a larger spectral gap of the pair kernel predicts lower alignment error | Holds for subspace error in synthetic worlds (driven by well-separated worlds); not supported on real data. |

## How the code is organised

```
pairdata/   datasets -> one "prepared pairs" format (COCO, Flickr30k, Panoptic,
            synced video+IMU+audio for EPIC, UTD-MHAD)
encoders/   frozen-encoder registry (checkpoint, layer, pooling) + Hugging Face wrappers,
            and the small IMU JEPA / SimCLR encoders I trained
bridge/     preprocessing, bridges + controls, metrics, anchor sweep, transfer,
            spectral gap, plotting
scripts/    command-line entry points: embed, run_study, alignment_scores, spectral_gap,
            train_imu, paper_assets, revision_checks, demo_synthetic, Kaggle / RunPod jobs
configs/    one YAML per study
results/    per-draw results, summaries, reports and figures for every study
paper/      LaTeX source, figures and tables of the paper
tests/      known-answer tests
```

The pipeline has four stages. I **prepare** each dataset into a common format, **embed** it
on a GPU (I used free Kaggle T4s), **sweep** anchor counts, PCA dimensions, bridges and
random anchor draws on CPU, and finally build the **report and figures**. Embeddings are stored
as `.npy` files with a JSON sidecar recording the encoder settings and library versions, so
each later stage runs on its own.

## Reproducing the results

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
python -m pytest -q                                  # 16 tests, a few seconds
```

The quickest check needs no downloads and runs on CPU in about three minutes. It uses
synthetic "encoders" whose relation is known (an exact rotation, a non-orthogonal linear mix,
and a lossy map):

```bash
python scripts/demo_synthetic.py
python scripts/run_study.py configs/synthetic.yaml   # -> results/synthetic/
python scripts/spectral_gap.py synthetic             # validates the spectral-gap estimator
```

In `results/synthetic/report.md`, the random rotation and shuffled anchors sit at chance,
the lossy map has a low ceiling for every method, and the linear mix comes close to a
rotation on Recall@1 but falls clearly below the linear map on `pair_cos`. That last case
is why I report both metrics.

For the real studies, I prepared each dataset with the matching `pairdata` module, embedded
it with `scripts/embed.py` (one call per encoder), and ran:

```bash
python scripts/run_study.py configs/<study>.yaml          # anchor sweep, resumable
python scripts/alignment_scores.py configs/<study>.yaml   # calibrated mutual kNN / CKA
python scripts/spectral_gap.py real configs/<study>.yaml  # temporal studies only
python scripts/paper_assets.py                            # paper figures and tables
python scripts/revision_checks.py                         # extra checks reported in the paper
```

| Study | Data | Config |
|---|---|---|
| Image–text | COCO val2017 (5,000 pairs), Flickr30k (8,000) | `coco_full.yaml`, `flickr30k.yaml`, `coco_layers.yaml` |
| Multi-view video | CMU Panoptic, 5 sequences, cameras 00_00 and 00_15 | `panoptic.yaml` |
| Video–IMU–audio | EPIC-KITCHENS-100, 20 extension videos (54 min) | `epic_video_imu.yaml`, `epic_video_audio.yaml`, `epic_audio_imu.yaml` |
| Video–IMU + transfer | UTD-MHAD, 861 sequences, 27 actions | `utd_mhad.yaml` |

The datasets, embeddings and trained IMU checkpoints are not in this repository because of
their size and, for EPIC-KITCHENS, its non-commercial licence. Everything downstream of the
embeddings (per-draw `raw.csv`, summaries, figures) is included.

Each study writes the following files to `results/<study>/`:

| File | Content |
|---|---|
| `raw.csv` | one row per (pair, k, m, draw, method): Recall@1/5/10 in both directions, median rank, `pair_cos`, ridge alpha, transfer accuracy |
| `summary.csv` | mean and 95 % t-interval over draws |
| `efficiency.csv` | m50, m80 (anchors to reach 50 % / 80 % of the plateau) and AUC over log m |
| `alignment_scores.csv` | raw and permutation-calibrated mutual kNN and CKA |
| `spectral_gaps.csv`, `spectral_correlations.csv` | spectral gap per pair and its correlation with alignment error |
| `report.md`, `figures/` | all tables in Markdown, anchor curves and method comparisons |

## Design decisions

**PCA is fitted on each modality's unpaired pool, not on the anchors.** The leakage that
matters is the test set, and the pool never contains test items. Fitting on the pool uses
no pairing information and keeps the dimension k fixed. Fitting on the anchors alone would
cap the dimension at m − 1, so at m = 10 every method would work in 9 dimensions and the curve
would mix two effects. I ran anchors-only PCA (`pca_fit: anchors`) as an ablation.

**I report `pair_cos` next to Recall.** Recall only checks neighbour order, so it forgives a
general linear distortion. In the synthetic demo, a map whose singular values are spread
over 400× still gets rotation Recall@1 within 2–4 % of the linear map. The mean cosine to the
true partner, by contrast, shows a 15 % gap. For the question "is a rotation enough?" the
geometric metric is the sharper test.

**The rotation/linear ratio is read against a reference.** Ridge regression denoises and a
rotation cannot, so even an exact rotation plus noise scores only 0.92 of the linear map at
k = 64 (0.99 at k = 32, the latent dimension). I therefore compare ratios at fixed k and
against this reference, not against 1.

**The plateau is the best of rotation, ridge and CCA.** Ridge is not an upper bound: the
rotation beat it for GPT-2, and CCA beat it elsewhere.

**Temporal data uses time-blocked splits.** The test set consists of whole 30-s blocks, so
no test frame has a near-duplicate neighbour among the anchors. Retrieval also counts a hit
within ±1 s (Panoptic) or ±2 s (EPIC).

**Ties in retrieval are broken at random** (in expectation), so a collapsed embedding scores
chance rather than zero or perfect. **The test gallery is fixed** per study (seeded), and
anchors are drawn from the rest, so all curves are comparable.

**Controls.** A Haar-random rotation gives the chance floor, a rotation fitted on shuffled
anchors is a sanity check, and the identity map is evaluated in the raw space whenever both
encoders share one (CLIP image ↔ CLIP text, or one encoder on two cameras).

**Calibrated alignment scores** subtract a permutation null and rescale, so 0 means chance
and 1 means perfect, following the idea in Gröger et al. (ICML 2026).

**Spectral gap.** I use self-tuning Gaussian kernels (bandwidth = distance to the 7th
neighbour) and, on real data, the feature-space pair kernel K_x ⊙ K_y. A global
median-distance bandwidth failed the synthetic check. A kernel that also multiplied in a
Gaussian time kernel turned out to be degenerate on long recordings (gaps of 1e-16 to 1e-5),
so I dropped it. Any setting with a median gap below 1e-4 is flagged and excluded.

## Detailed results

### Image–text

Rotation Recall@1 at m = 2,500, k = 128, COCO / Flickr30k (1,000-pair test galleries;
chance 0.001):

| image ↓ / text → | CLIP-text | MPNet | MiniLM | Qwen-1.5B | Qwen-0.5B | GPT-2 |
|---|---|---|---|---|---|---|
| SigLIP | 0.375 / 0.539 | 0.351 / 0.529 | 0.309 / 0.445 | 0.153 / 0.215 | 0.142 / 0.209 | 0.051 / 0.045 |
| CLIP | 0.326 / 0.444 | 0.302 / 0.442 | 0.265 / 0.368 | 0.144 / 0.186 | 0.133 / 0.175 | 0.052 / 0.045 |
| DINOv2 | 0.204 / 0.358 | 0.190 / 0.331 | 0.175 / 0.275 | 0.083 / 0.134 | 0.085 / 0.132 | 0.039 / 0.038 |
| I-JEPA | 0.126 / 0.141 | 0.118 / 0.112 | 0.105 / 0.099 | 0.061 / 0.051 | 0.057 / 0.050 | 0.028 / 0.015 |
| MAE | 0.025 / 0.020 | 0.028 / 0.021 | 0.029 / 0.019 | 0.016 / 0.012 | 0.014 / 0.011 | 0.008 / 0.004 |

* The order contrastive > self-distillation > JEPA > reconstruction holds in every column of
  both datasets except GPT-2, where all encoders are near chance.
* I-JEPA is the largest image encoder (ViT-H, 632M parameters) yet ranks below the 86M
  models, so its rank is not a size effect. A layer ablation shows its alignment rising with
  depth (L16 < L24 < L28 ≈ final), so it is not a layer artifact either. Its smaller
  pre-training corpus (ImageNet-1k) remains a confound.
* Sentence encoders (MPNet, MiniLM) beat next-token LMs, and Qwen-1.5B is only marginally
  better than Qwen-0.5B (at most +0.011).
* Without any fitting, CLIP image and CLIP text in their own shared space score 0.487 (COCO)
  and 0.696 (Flickr30k), above any fitted rotation (0.326 / 0.444). Separate PCA plus a
  rotation loses part of an alignment that already exists.

### Is one rotation enough?

The table gives the rotation as a fraction of the linear map at the largest m, measured by
`pair_cos` (mean cosine to the true partner):

| Setting | pair_cos rotation / linear |
|---|---|
| Image–text (COCO, Flickr30k; excluding MAE and GPT-2) | 0.61–0.86, median ≈ 0.76 |
| Panoptic, same encoder on both cameras | 0.79–0.91 (CLIP 0.86, DINOv2 0.79, I-JEPA 0.85, MAE 0.91) |
| Panoptic, different encoders | 0.62–0.81 |
| UTD-MHAD video → wrist IMU | 0.43–0.63 |
| EPIC video → head IMU / → audio / audio → IMU | 0.40–0.66 / 0.70–0.75 / 0.44–0.65 |
| *Reference: exact rotation + noise (synthetic), k = 64 / 32* | *0.92 / 0.99* |

Only one encoder viewing two synchronized cameras sits near the noisy-rotation reference,
which is consistent with a rotation up to noise. This result is not trivial. Without fitting,
the identity map between the two cameras gives Recall@1 within ±1 s of 0.11 (MAE), 0.04
(I-JEPA), 0.03 (DINOv2) and 0.09 (CLIP), compared with 0.34, 0.16, 0.11 and 0.11 for the
fitted rotation. Cross-modal sensor pairs, even synchronized ones, are not closer to a
rotation than image–text, and video–IMU is further from it.

On Panoptic the pixel-reconstruction encoder (MAE) leads, plausibly because two cameras
filming one scene share low-level appearance. So JEPA does not lead in every same-state
setting.

### Sensors

**UTD-MHAD** (random split, 250 test sequences): V-JEPA 2 > VideoMAE ≈ DINOv2 (per frame).
Zero-shot transfer at k = 64 and m = 500 gives 0.80 accuracy through a linear map and 0.46
through a rotation. For comparison, IMU-only accuracy is 0.93, the majority-class rate 0.06
and uniform chance 0.037.

**EPIC-KITCHENS-100** (1,626 synchronized 2-s windows; the 1,000-window block test set leaves
about 600 anchors, so the curves stop at m = 500). Retrieval within ±2 s at k = 128 and
m = 500; the random-rotation and shuffled controls sit at 0.003.

| Pair | Rotation | Best linear | pair_cos rotation / linear |
|---|---|---|---|
| Video → IMU | V-JEPA 2 0.031–0.043, VideoMAE 0.019–0.029, DINOv2 0.021–0.028 | V-JEPA 2 0.071–0.079 | 0.40–0.66 |
| Video → audio | V-JEPA 2 0.044, DINOv2 0.042–0.048, VideoMAE 0.018–0.023 | ≈ rotation (V-JEPA 2: 0.043–0.047) | 0.70–0.75 |
| Audio → IMU | 0.008–0.011 | 0.009–0.013 | 0.44–0.67 |

* **Video → IMU:** V-JEPA 2 leads again. It beats VideoMAE and DINOv2 in 20 out of 20 paired
  anchor draws for both IMU encoders (Wilcoxon p < 1e-4), and also leads under calibrated
  CKA (0.39 vs. 0.27 and 0.22). The linear map retrieves about twice as often as the
  rotation, as on UTD-MHAD.
* **Video → audio:** the rotation matches the linear map in retrieval. Its pair_cos ratio is
  the highest among the sensor pairs but still below the image–text median.
* **Audio → IMU:** barely above the controls; it is the weakest pair.
* Absolute recall is low because the 1,000-item gallery is egocentric kitchen footage, much
  of it near-static.

### Calibrated alignment scores

Calibrated CKA and mutual kNN mostly agree with anchor efficiency, but not always.
- **Panoptic:** an encoder paired with itself scores highest for MAE (0.86), I-JEPA (0.77) and CLIP (0.68), but not for DINOv2.
- **COCO:** mutual kNN ranks DINOv2 above CLIP, while CKA and anchor efficiency rank CLIP first.
- **EPIC video–audio:** DINOv2 scores above V-JEPA 2 on both metrics.

I take this as a reason not to rely on a single alignment score.

### Spectral gap

In 21 synthetic worlds the estimator recovers the known gap (Spearman 0.77, p = 4e-5). A
larger gap goes with lower subspace error (ρ = −0.55, p = 0.009) but higher instance error
(ρ = +0.64), so a hypothesis about the gap has to say which error it means. The relation is
carried by the well-separated worlds: without the three largest-gap worlds, the subspace
correlation drops to ρ = −0.36 (p = 0.15).

On real data, gap and subspace error show no consistent sign, and nothing is significant
after correction:

| Dataset | ρ at r = 4 | ρ at r = 8 | Pairs |
|---|---|---|---|
| Panoptic | −0.31 | −0.32 | 16 |
| EPIC video → audio | −0.03 | −0.31 | 6 |
| EPIC video → IMU | +0.20 | +0.77 | 6 |
| EPIC audio → IMU | +0.60 | +0.80 | 4 |

Real gaps (about 1e-3 to 3e-2) fall in the small-gap range where the synthetic relation
also disappears.

## Limitations

* All encoders are frozen and public, so the training objective is confounded with
  architecture, model size and pre-training data. In particular, V-JEPA 2 (300M) is larger
  than VideoMAE and DINOv2 (86M each).
* The UTD-MHAD split is random over sequences rather than cross-subject.
* The datasets are subsets: 54 minutes of EPIC footage, for example, limit that study to
  500 anchors.
* The IMU encoders are small models I trained on each dataset's anchor pool.
* The text JEPA of Balestriero & LeCun was not available, so I could not test the theorem
  with JEPAs on both sides of an image–text pair.
* No AudioMAE checkpoint was loadable without custom code, so the supervised AST model
  stands in.
