# synthetic

Dataset `synthetic`, x → y, test gallery n = 1000 (chance R@1 = 0.0010), PCA fitted on `pool`, 10 anchor draws per point.

## Anchor efficiency (Table 1)

Rotation (Procrustes) R@1 relative to the ridge plateau at the largest m.

| x encoder | y encoder | k | ridge plateau R@1 | rotation final R@1 | final/upper | m50 | m80 | AUC |
|---|---|---|---|---|---|---|---|---|
| rot_exact | ref | 32 | 0.993 | 0.993 | 1.00 | 25 | 41 | 0.837 |
| linear_mix | ref | 32 | 0.999 | 0.975 | 0.98 | 24 | 43 | 0.815 |
| nonlinear | ref | 32 | 0.989 | 0.992 | 1.00 | 32 | 48 | 0.798 |
| lossy | ref | 32 | 0.625 | 0.467 | 0.75 | 109 | never | 0.481 |
| linear_mix | ref | 64 | 0.998 | 0.965 | 0.97 | 27 | 50 | 0.786 |
| rot_exact | ref | 64 | 0.990 | 0.982 | 0.99 | 34 | 64 | 0.766 |
| nonlinear | ref | 64 | 0.983 | 0.970 | 0.99 | 44 | 91 | 0.710 |
| lossy | ref | 64 | 0.596 | 0.405 | 0.68 | 177 | never | 0.419 |

## Methods and controls at m = 100 (mean R@1, 95 % CI)

| x encoder | y encoder | k | Rotation (Procrustes) | Linear map (ridge) | CCA | Random rotation | Shuffled anchors | Identity |
|---|---|---|---|---|---|---|---|---|
| linear_mix | ref | 32 | 0.944 [0.939, 0.949] | 0.996 [0.995, 0.997] | 0.989 [0.988, 0.991] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.002] | 0.002 [0.002, 0.003] |
| linear_mix | ref | 64 | 0.911 [0.908, 0.914] | 0.988 [0.986, 0.990] | 0.754 [0.737, 0.771] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | 0.002 [0.002, 0.003] |
| lossy | ref | 32 | 0.304 [0.296, 0.313] | 0.342 [0.329, 0.355] | 0.103 [0.097, 0.110] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.002] | 0.001 [0.001, 0.001] |
| lossy | ref | 64 | 0.242 [0.230, 0.253] | 0.315 [0.299, 0.330] | 0.015 [0.013, 0.017] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | 0.001 [0.001, 0.001] |
| nonlinear | ref | 32 | 0.970 [0.968, 0.971] | 0.940 [0.936, 0.944] | 0.768 [0.753, 0.782] | 0.001 [0.000, 0.002] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.001] |
| nonlinear | ref | 64 | 0.822 [0.813, 0.831] | 0.884 [0.878, 0.891] | 0.077 [0.070, 0.085] | 0.001 [0.000, 0.002] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.001] |
| rot_exact | ref | 32 | 0.984 [0.981, 0.987] | 0.971 [0.968, 0.975] | 0.870 [0.850, 0.889] | 0.001 [0.000, 0.002] | 0.001 [0.001, 0.002] | 0.000 [0.000, 0.000] |
| rot_exact | ref | 64 | 0.912 [0.908, 0.917] | 0.940 [0.935, 0.944] | 0.124 [0.116, 0.131] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.002] | 0.000 [0.000, 0.000] |

## Is a rotation enough? (H2, m = 2500)

Ratio = rotation / linear map. Recall is forgiving of distortions that keep neighbour order; pair_cos (mean cosine to the true partner) is not.

| x encoder | y encoder | k | R@1 rot | R@1 linear | ratio | pair_cos rot | pair_cos linear | ratio |
|---|---|---|---|---|---|---|---|---|
| linear_mix | ref | 32 | 0.975 | 0.999 | 0.98 | 0.753 | 0.884 | 0.85 |
| linear_mix | ref | 64 | 0.965 | 0.998 | 0.97 | 0.691 | 0.812 | 0.85 |
| lossy | ref | 32 | 0.467 | 0.625 | 0.75 | 0.543 | 0.592 | 0.92 |
| lossy | ref | 64 | 0.405 | 0.596 | 0.68 | 0.438 | 0.540 | 0.81 |
| nonlinear | ref | 32 | 0.992 | 0.989 | 1.00 | 0.788 | 0.799 | 0.99 |
| nonlinear | ref | 64 | 0.970 | 0.983 | 0.99 | 0.646 | 0.733 | 0.88 |
| rot_exact | ref | 32 | 0.993 | 0.993 | 1.00 | 0.824 | 0.829 | 0.99 |
| rot_exact | ref | 64 | 0.982 | 0.990 | 0.99 | 0.698 | 0.760 | 0.92 |

## Go / no-go reading

- y = ref, m = 10: best rot_exact 0.059 vs worst lossy 0.018 → CIs do not overlap (separated)
- y = ref, m = 25: best linear_mix 0.516 vs worst lossy 0.083 → CIs do not overlap (separated)
- y = ref, m = 50: best rot_exact 0.919 vs worst lossy 0.212 → CIs do not overlap (separated)

**GO: curves separate by encoder at small anchor counts.**
