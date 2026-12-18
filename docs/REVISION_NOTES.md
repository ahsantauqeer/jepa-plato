# Revision notes: reframing and accuracy pass

This revision reframes the paper to lead with what the experiments found. It does not change
any hypothesis, and it changes no result except where a number in the text disagreed with
the tables. Every number below comes from `results/` and can be regenerated with
`scripts/paper_assets.py` and `scripts/revision_checks.py`. The new numbers come from
existing per-draw results; no new runs were made.

## Title options

1. *A Few Hundred Pairs: Anchor-Efficient Bridging of Frozen Encoders Across Images, Text and
   Wearable Sensors*
2. *Cheap to Bridge, Hard to Rotate: Anchor Efficiency and the Practical Limits of the Platonic
   Representation Theorem*
3. *Bridging Frozen Encoders with Few Paired Anchors: From Image–Text to Synchronized Video,
   IMU and Audio*
4. (current) *One Rotation Away: Anchor-Efficient Cross-Modal Bridging of JEPA Representations
   and the Limits of the Platonic Representation Theorem*

The paper keeps title 4 until you choose.

## Revised abstract (198 words)

We measure how cheaply frozen encoders from different modalities can be bridged with paired
anchors, and use the measurement to test a recent theorem: that joint-embedding predictive
architectures (JEPAs) trained on different modalities learn the same representation up to a
rotation when their positive pairs observe the same world state. On COCO, an orthogonal
Procrustes rotation reaches half of its plateau within 194–291 anchors for every image encoder
except MAE (219–620 on Flickr30k); the training objective sets the plateau, not the rate.
Bridges transfer: an IMU action classifier applied to V-JEPA 2 video through a linear map
fitted on 500 pairs reaches 0.80 accuracy on 27 UTD-MHAD actions (IMU-only 0.93; rotation
0.46). V-JEPA 2 is the best video encoder for bridging to IMU on both UTD-MHAD and
EPIC-KITCHENS. In partner cosine, a rotation recovers 40–91% of what a linear map achieves.
Our pre-stated hypotheses fare less well. The JEPA image encoder is not more anchor-efficient
on image–text (H1). Synchronized pairs are closer to rotation equivalence than image–text
only when one encoder views two cameras; video–IMU is further from it (H2). A spectral-gap
estimator predicts subspace recovery only in synthetic worlds with well-separated clusters,
not on real data (H3).

## Where this revision departs from the review prompt, and why

| Review instruction | What was done | Reason |
|---|---|---|
| "A rotation alone is never sufficient" (central story) | Not used. The text says a rotation is not sufficient for cross-modal pairs, while one encoder viewing two cameras is consistent with a rotation up to noise | An exact rotation plus noise scores 0.92 at k = 64 in synthetic data; same-encoder pairs reach 0.79–0.91. "Never" contradicts that reference. |
| (c) chance 1/27 ≈ 0.037, not 0.06 | Both reported: 0.06 is the majority-class rate (`bridge/transfer.py`), uniform chance is 0.037 | 0.06 was not wrong; it was unlabelled. |
| (d) "1.5B marginally better in every row" | "Only marginally better: −0.002 to +0.011, significant in 7 of 10 cells" | Not every row: DINOv2 on COCO is 0.083 (1.5B) vs 0.085 (0.5B). The CI check was run, not left as a TODO. |
| Remove Fig. 3(b) and the real-data correlations; "real-data test left to future work" | Fig. 3(b) kept; the RQ3 section was reframed to lead with the estimator and the two lessons | The prompt keeps this unless the re-analysis is done, and it is done. Fig. 3(b) already shows the corrected feature-space kernel (a null result), not the withdrawn correlations. |
| (e) TODO for EPIC pair_cos ratios | Filled: video→head IMU 0.40–0.66, audio→IMU 0.44–0.65, video→audio 0.70–0.75 | From `paper/figs/rotation_linear_ratio.csv`. |
| TODO: identity control for same-encoder Panoptic | Filled from existing runs | Identity is far below the rotation, so the 0.91 ratio is informative (see changelog). |
| TODO: paired test V-JEPA 2 vs VideoMAE/DINOv2 on EPIC | Filled | 20/20 draws, Wilcoxon p < 1e-4. |
| TODO: Fig. 3(a) correlation without the largest-gap worlds | Filled, and it weakens the synthetic H3 claim | Without the 3 largest: subspace ρ = −0.36, p = 0.15; without 6: −0.06. Abstract, intro, RQ3, discussion and conclusion now say the effect is carried by well-separated worlds. |

## Changelog

| Section | Original (short) | Revised (short) | Reason |
|---|---|---|---|
| Author | `[TODO: authors]` | Mohammed Ahsan Tauqeer | Sole author |
| Abstract | Led with the theorem; H2 "comes closest … at the level a true rotation reaches" | Leads with anchor efficiency, zero-shot transfer, V-JEPA 2 rank and the 40–91 % gap, then H1–H3 verdicts | Reframing; H2 reported by its own criterion |
| I. Contributions | Protocol, benchmark, "first test on sensors", spectral estimator | Five findings in the requested order; "to our knowledge" for the first-test claim | Reframing; no overclaim |
| I. Verdict paragraph | "H2 is supported in direction"; H3 "holds for subspace error in synthetic worlds" | H2 supported only for same-encoder multi-view, contradicted for cross-modal pairs; H3 synthetic effect carried by well-separated worlds; V-JEPA 2 size caveat | Accuracy |
| V.A + Table II caption | "identical in every text column"; "the order is the same in every column" | "every column except GPT-2 (COCO: CLIP 0.052 > SigLIP 0.051; Flickr30k tied)" | (a) factual correction |
| V.A | m50 ≈ 190–290 for all non-MAE encoders | COCO 194–291; Flickr30k SigLIP 219, CLIP 290, DINOv2 311, I-JEPA 620 (m80 never) | (b) true only on COCO |
| V.A | Qwen-1.5B "no better than" 0.5B | "only marginally better (−0.002 to +0.011; significant in 7 of 10 cells)" | (d) |
| V.A | — | I-JEPA is the largest image encoder (632M) yet ranks below 86M models | (f) |
| V.B (RQ2) | Ratios for image–text, Panoptic and UTD only; "highest when the same encoder…" | All settings listed, including EPIC; explicit H2 verdict; identity-control paragraph; "limit on the theorem's practical reach" | H2 correction, (e) |
| V.C Panoptic | Recall values only | MAE lead explained (shared low-level appearance favours reconstruction); JEPA does not lead in every same-state setting | Review request |
| V.C UTD-MHAD + Table IV caption | "chance 0.06"; split unstated | Majority-class rate 0.06, uniform 0.037; random split, 250 test sequences; TODO cross-subject | (c); split disclosure |
| V.C EPIC | Recall ranges; video→audio ratio "highest of the cross-modal settings" | Paired-draw test added; "highest among the cross-modal sensor pairs, though still below the image–text median" | Significance; qualifier |
| V.D | — | EPIC video–audio: DINOv2 above V-JEPA 2 on both calibrated scores (0.14/0.30 vs 0.12/0.27) | Review request |
| V.E (RQ3) | Synthetic results, then real-data correlations | Leads with validated estimator + Lesson 1 (sign depends on error) + Lesson 2 (degenerate kernels); trimmed-world caveat; short real-data null | Reframing; Fig. 3(a) caveat |
| Fig. 3 caption | — | Caveat: correlation depends on the few well-separated worlds | Accuracy |
| VI Discussion | "Synchronized sensors come closer…, the picture changes" | Bridging works on sensors, but H2 contradicted for cross-modal pairs; identity control; MAE and DINOv2 exceptions; size confound | H2 correction |
| VI Discussion, spectral gap | — | Real gaps lie in the small-gap range where the synthetic relation also vanishes | Links synthetic caveat to real null |
| VI Limitations | Objective/size/data confounds in general | V-JEPA 2 300M vs 86M; TODO size-matched encoders; random UTD split | Review request |
| VII Conclusion | Rotation cheap; image–text follows language supervision; "picture moves toward the theorem" | Positive findings first, then hypothesis verdicts; H2 contradicted for cross-modal pairs | Reframing |
| README, technical report | Same claims as the old draft | Synced; report adds measurement-problem row 14 | Consistency |

## TODOs left in the paper

Both need new experiments; neither can be filled from existing results.

| TODO | Location | What resolves it |
|---|---|---|
| Cross-subject UTD-MHAD split | V.C | Re-run `configs/utd_mhad.yaml` with a subject-grouped split (e.g. subjects 1, 3, 5, 7 for anchors, 2, 4, 6, 8 for test), then report transfer and recall again |
| Size-matched video encoders | VI Limitations | Embed EPIC and UTD-MHAD with VideoMAE-large and DINOv2-large (about 300M), re-run the video→IMU sweeps, check whether V-JEPA 2 still leads |

## Other text–table checks

* Audio→IMU recall is 0.0085–0.0108 at k = 64. The paper's "0.008–0.011" and the report's
  "0.009–0.011" differ only in rounding.
* No other inconsistencies were found in Tables I–V against `results/`.
