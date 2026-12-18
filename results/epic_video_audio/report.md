# epic_video_audio

Dataset `epic`, video → audio, test gallery n = 1010 (chance R@1 = 0.0010), PCA fitted on `pool`, 20 anchor draws per point.

## Anchor efficiency (Table 1)

Rotation (Procrustes) R@1 relative to the best linear-bridge plateau (max of rotation, ridge, CCA at the largest m; `set by` names it).

| x encoder | y encoder | k | plateau R@1 | set by | rotation final R@1 | final/plateau | m50 | m80 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| dinov2_b14 | ast_audioset | 32 | 0.013 | procrustes | 0.013 | 1.00 | 42 | 186 | 0.599 |
| vjepa2_l | ast_audioset | 32 | 0.013 | procrustes | 0.013 | 1.00 | 58 | 166 | 0.590 |
| videomae_b | ast_audioset | 32 | 0.009 | procrustes | 0.009 | 1.00 | 62 | 234 | 0.573 |
| dinov2_b14 | ast_audioset | 64 | 0.017 | ridge | 0.015 | 0.89 | 50 | 281 | 0.558 |
| vjepa2_l | ast_audioset | 64 | 0.018 | ridge | 0.016 | 0.90 | 56 | 338 | 0.521 |
| videomae_b | ast_audioset | 64 | 0.013 | cca | 0.009 | 0.71 | 100 | never | 0.442 |
| dinov2_b14 | ast_audioset | 128 | 0.020 | ridge | 0.019 | 0.91 | 65 | 283 | 0.522 |
| vjepa2_l | ast_audioset | 128 | 0.023 | ridge | 0.021 | 0.91 | 101 | 344 | 0.454 |
| videomae_b | ast_audioset | 128 | 0.020 | cca | 0.010 | 0.49 | never | never | 0.296 |
| dinov2_b14 | clap_htsat | 32 | 0.013 | cca | 0.010 | 0.80 | 45 | 445 | 0.548 |
| vjepa2_l | clap_htsat | 32 | 0.014 | procrustes | 0.014 | 1.00 | 63 | 290 | 0.529 |
| videomae_b | clap_htsat | 32 | 0.008 | cca | 0.006 | 0.76 | 54 | never | 0.524 |
| vjepa2_l | clap_htsat | 64 | 0.015 | procrustes | 0.015 | 1.00 | 46 | 172 | 0.598 |
| dinov2_b14 | clap_htsat | 64 | 0.015 | procrustes | 0.015 | 1.00 | 42 | 267 | 0.593 |
| videomae_b | clap_htsat | 64 | 0.014 | cca | 0.006 | 0.46 | never | never | 0.357 |
| vjepa2_l | clap_htsat | 128 | 0.019 | cca | 0.017 | 0.90 | 82 | 344 | 0.484 |
| dinov2_b14 | clap_htsat | 128 | 0.021 | cca | 0.016 | 0.80 | 101 | 499 | 0.468 |
| videomae_b | clap_htsat | 128 | 0.017 | cca | 0.007 | 0.43 | never | never | 0.302 |

## Methods and controls at m = 100 (mean R@1, 95 % CI)

| x encoder | y encoder | k | Rotation (Procrustes) | Linear map (ridge) | CCA | Random rotation | Shuffled anchors | Identity |
|---|---|---|---|---|---|---|---|---|
| dinov2_b14 | ast_audioset | 32 | 0.009 [0.008, 0.010] | 0.008 [0.007, 0.009] | 0.008 [0.007, 0.009] | 0.001 [0.000, 0.001] | 0.001 [0.001, 0.002] | – |
| dinov2_b14 | ast_audioset | 64 | 0.010 [0.009, 0.011] | 0.010 [0.009, 0.011] | 0.007 [0.006, 0.008] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.002] | – |
| dinov2_b14 | ast_audioset | 128 | 0.012 [0.011, 0.013] | 0.010 [0.009, 0.011] | 0.007 [0.006, 0.008] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.002] | – |
| dinov2_b14 | clap_htsat | 32 | 0.008 [0.007, 0.009] | 0.007 [0.007, 0.008] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| dinov2_b14 | clap_htsat | 64 | 0.010 [0.009, 0.011] | 0.009 [0.008, 0.010] | 0.008 [0.006, 0.009] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| dinov2_b14 | clap_htsat | 128 | 0.010 [0.009, 0.011] | 0.009 [0.008, 0.010] | 0.007 [0.006, 0.009] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| videomae_b | ast_audioset | 32 | 0.005 [0.004, 0.006] | 0.005 [0.004, 0.006] | 0.005 [0.004, 0.006] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| videomae_b | ast_audioset | 64 | 0.007 [0.006, 0.007] | 0.005 [0.005, 0.006] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.002] | – |
| videomae_b | ast_audioset | 128 | 0.007 [0.006, 0.008] | 0.005 [0.004, 0.006] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| videomae_b | clap_htsat | 32 | 0.005 [0.004, 0.005] | 0.004 [0.003, 0.004] | 0.005 [0.004, 0.005] | 0.001 [0.000, 0.001] | 0.001 [0.001, 0.002] | – |
| videomae_b | clap_htsat | 64 | 0.006 [0.005, 0.007] | 0.005 [0.004, 0.005] | 0.006 [0.006, 0.007] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.001] | – |
| videomae_b | clap_htsat | 128 | 0.006 [0.005, 0.007] | 0.004 [0.003, 0.005] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.001] | – |
| vjepa2_l | ast_audioset | 32 | 0.009 [0.008, 0.009] | 0.008 [0.007, 0.009] | 0.007 [0.006, 0.008] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.002] | – |
| vjepa2_l | ast_audioset | 64 | 0.010 [0.009, 0.011] | 0.011 [0.010, 0.012] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.001] | 0.001 [0.000, 0.001] | – |
| vjepa2_l | ast_audioset | 128 | 0.011 [0.010, 0.012] | 0.010 [0.009, 0.011] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.001] | 0.001 [0.000, 0.001] | – |
| vjepa2_l | clap_htsat | 32 | 0.008 [0.007, 0.009] | 0.007 [0.006, 0.008] | 0.005 [0.004, 0.006] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| vjepa2_l | clap_htsat | 64 | 0.009 [0.008, 0.010] | 0.008 [0.007, 0.009] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| vjepa2_l | clap_htsat | 128 | 0.010 [0.009, 0.012] | 0.009 [0.008, 0.010] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.001] | – |

## Is a rotation enough? (H2, m = 500)

Ratio = rotation / linear map. Recall is forgiving of distortions that keep neighbour order; pair_cos (mean cosine to the true partner) is not.

| x encoder | y encoder | k | R@1 rot | R@1 linear | ratio | pair_cos rot | pair_cos linear | ratio |
|---|---|---|---|---|---|---|---|---|
| dinov2_b14 | ast_audioset | 32 | 0.013 | 0.011 | 1.22 | 0.301 | 0.371 | 0.81 |
| dinov2_b14 | ast_audioset | 64 | 0.015 | 0.017 | 0.89 | 0.270 | 0.356 | 0.76 |
| dinov2_b14 | ast_audioset | 128 | 0.019 | 0.020 | 0.91 | 0.248 | 0.329 | 0.75 |
| dinov2_b14 | clap_htsat | 32 | 0.010 | 0.011 | 0.96 | 0.276 | 0.356 | 0.78 |
| dinov2_b14 | clap_htsat | 64 | 0.015 | 0.014 | 1.08 | 0.260 | 0.360 | 0.72 |
| dinov2_b14 | clap_htsat | 128 | 0.016 | 0.015 | 1.13 | 0.246 | 0.351 | 0.70 |
| videomae_b | ast_audioset | 32 | 0.009 | 0.008 | 1.01 | 0.219 | 0.285 | 0.77 |
| videomae_b | ast_audioset | 64 | 0.009 | 0.010 | 0.96 | 0.204 | 0.273 | 0.74 |
| videomae_b | ast_audioset | 128 | 0.010 | 0.012 | 0.81 | 0.193 | 0.264 | 0.73 |
| videomae_b | clap_htsat | 32 | 0.006 | 0.007 | 0.86 | 0.221 | 0.284 | 0.78 |
| videomae_b | clap_htsat | 64 | 0.006 | 0.009 | 0.73 | 0.209 | 0.283 | 0.74 |
| videomae_b | clap_htsat | 128 | 0.007 | 0.011 | 0.67 | 0.208 | 0.287 | 0.73 |
| vjepa2_l | ast_audioset | 32 | 0.013 | 0.013 | 1.01 | 0.271 | 0.352 | 0.77 |
| vjepa2_l | ast_audioset | 64 | 0.016 | 0.018 | 0.90 | 0.250 | 0.340 | 0.74 |
| vjepa2_l | ast_audioset | 128 | 0.021 | 0.023 | 0.91 | 0.232 | 0.321 | 0.72 |
| vjepa2_l | clap_htsat | 32 | 0.014 | 0.010 | 1.37 | 0.263 | 0.346 | 0.76 |
| vjepa2_l | clap_htsat | 64 | 0.015 | 0.013 | 1.09 | 0.248 | 0.347 | 0.72 |
| vjepa2_l | clap_htsat | 128 | 0.017 | 0.016 | 1.04 | 0.241 | 0.346 | 0.70 |

## Recall@1 within ±2.0 s of the true moment (m = 500)

A hit is any frame of the same recording within the tolerance: neighbouring frames are near-duplicates, so exact-frame recall mostly measures noise.

| x encoder | y encoder | k | Rotation (Procrustes) | Linear map (ridge) | CCA | Random rotation |
|---|---|---|---|---|---|---|
| dinov2_b14 | ast_audioset | 32 | 0.034 | 0.031 | 0.033 | 0.003 |
| dinov2_b14 | ast_audioset | 64 | 0.039 | 0.045 | 0.036 | 0.003 |
| dinov2_b14 | ast_audioset | 128 | 0.048 | 0.049 | 0.040 | 0.003 |
| dinov2_b14 | clap_htsat | 32 | 0.026 | 0.030 | 0.030 | 0.003 |
| dinov2_b14 | clap_htsat | 64 | 0.037 | 0.037 | 0.039 | 0.002 |
| dinov2_b14 | clap_htsat | 128 | 0.042 | 0.039 | 0.048 | 0.003 |
| videomae_b | ast_audioset | 32 | 0.021 | 0.020 | 0.019 | 0.003 |
| videomae_b | ast_audioset | 64 | 0.023 | 0.027 | 0.031 | 0.003 |
| videomae_b | ast_audioset | 128 | 0.023 | 0.030 | 0.036 | 0.003 |
| videomae_b | clap_htsat | 32 | 0.015 | 0.018 | 0.019 | 0.003 |
| videomae_b | clap_htsat | 64 | 0.016 | 0.023 | 0.029 | 0.003 |
| videomae_b | clap_htsat | 128 | 0.018 | 0.026 | 0.036 | 0.003 |
| vjepa2_l | ast_audioset | 32 | 0.032 | 0.029 | 0.026 | 0.003 |
| vjepa2_l | ast_audioset | 64 | 0.039 | 0.039 | 0.036 | 0.003 |
| vjepa2_l | ast_audioset | 128 | 0.044 | 0.047 | 0.040 | 0.002 |
| vjepa2_l | clap_htsat | 32 | 0.032 | 0.025 | 0.025 | 0.003 |
| vjepa2_l | clap_htsat | 64 | 0.039 | 0.034 | 0.035 | 0.003 |
| vjepa2_l | clap_htsat | 128 | 0.044 | 0.040 | 0.043 | 0.003 |

## Go / no-go reading

- y = ast_audioset, m = 50: dinov2_b14 > vjepa2_l > videomae_b | best 0.007 (7x chance), worst 0.004 → separated but below 10x chance
- y = ast_audioset, m = 100: vjepa2_l > dinov2_b14 > videomae_b | best 0.009 (9x chance), worst 0.005 → separated but below 10x chance
- y = ast_audioset, m = 250: vjepa2_l > dinov2_b14 > videomae_b | best 0.012 (12x chance), worst 0.007 → separated
- y = clap_htsat, m = 50: dinov2_b14 > vjepa2_l > videomae_b | best 0.007 (7x chance), worst 0.004 → separated but below 10x chance
- y = clap_htsat, m = 100: vjepa2_l > dinov2_b14 > videomae_b | best 0.008 (8x chance), worst 0.005 → separated but below 10x chance
- y = clap_htsat, m = 250: vjepa2_l > dinov2_b14 > videomae_b | best 0.011 (11x chance), worst 0.006 → separated

**GO: rotation curves separate by encoder well above chance.**
