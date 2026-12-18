# epic_video_imu

Dataset `epic`, video → imu, test gallery n = 1010 (chance R@1 = 0.0010), PCA fitted on `pool`, 20 anchor draws per point.

## Anchor efficiency (Table 1)

Rotation (Procrustes) R@1 relative to the best linear-bridge plateau (max of rotation, ridge, CCA at the largest m; `set by` names it).

| x encoder | y encoder | k | plateau R@1 | set by | rotation final R@1 | final/plateau | m50 | m80 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| dinov2_b14 | imu_jepa | 32 | 0.008 | cca | 0.008 | 0.89 | 28 | 318 | 0.615 |
| vjepa2_l | imu_jepa | 32 | 0.030 | cca | 0.016 | 0.52 | 333 | never | 0.379 |
| videomae_b | imu_jepa | 32 | 0.022 | cca | 0.011 | 0.51 | 371 | never | 0.368 |
| dinov2_b14 | imu_jepa | 64 | 0.017 | cca | 0.009 | 0.53 | 354 | never | 0.367 |
| vjepa2_l | imu_jepa | 64 | 0.044 | cca | 0.018 | 0.41 | never | never | 0.284 |
| videomae_b | imu_jepa | 64 | 0.032 | cca | 0.011 | 0.35 | never | never | 0.269 |
| dinov2_b14 | imu_jepa | 128 | 0.022 | cca | 0.010 | 0.46 | never | never | 0.310 |
| vjepa2_l | imu_jepa | 128 | 0.056 | cca | 0.018 | 0.33 | never | never | 0.227 |
| videomae_b | imu_jepa | 128 | 0.043 | cca | 0.011 | 0.26 | never | never | 0.190 |
| videomae_b | imu_simclr | 32 | 0.020 | ridge | 0.016 | 0.79 | 75 | never | 0.498 |
| vjepa2_l | imu_simclr | 32 | 0.026 | cca | 0.021 | 0.78 | 93 | never | 0.461 |
| dinov2_b14 | imu_simclr | 32 | 0.012 | cca | 0.009 | 0.76 | 102 | never | 0.455 |
| dinov2_b14 | imu_simclr | 64 | 0.016 | cca | 0.012 | 0.74 | 122 | never | 0.413 |
| vjepa2_l | imu_simclr | 64 | 0.040 | ridge | 0.026 | 0.66 | 141 | never | 0.385 |
| videomae_b | imu_simclr | 64 | 0.036 | ridge | 0.018 | 0.50 | never | never | 0.322 |
| dinov2_b14 | imu_simclr | 128 | 0.018 | cca | 0.013 | 0.69 | 206 | never | 0.376 |
| vjepa2_l | imu_simclr | 128 | 0.056 | ridge | 0.032 | 0.58 | 317 | never | 0.301 |
| videomae_b | imu_simclr | 128 | 0.053 | ridge | 0.019 | 0.36 | never | never | 0.226 |

## Methods and controls at m = 100 (mean R@1, 95 % CI)

| x encoder | y encoder | k | Rotation (Procrustes) | Linear map (ridge) | CCA | Random rotation | Shuffled anchors | Identity |
|---|---|---|---|---|---|---|---|---|
| dinov2_b14 | imu_jepa | 32 | 0.005 [0.005, 0.006] | 0.006 [0.005, 0.007] | 0.008 [0.006, 0.009] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | – |
| dinov2_b14 | imu_jepa | 64 | 0.007 [0.006, 0.008] | 0.007 [0.006, 0.008] | 0.011 [0.010, 0.012] | 0.001 [0.001, 0.001] | 0.001 [0.000, 0.001] | – |
| dinov2_b14 | imu_jepa | 128 | 0.007 [0.006, 0.008] | 0.007 [0.006, 0.008] | 0.011 [0.010, 0.013] | 0.001 [0.001, 0.002] | 0.001 [0.000, 0.001] | – |
| dinov2_b14 | imu_simclr | 32 | 0.006 [0.006, 0.007] | 0.006 [0.005, 0.006] | 0.006 [0.005, 0.007] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.002] | – |
| dinov2_b14 | imu_simclr | 64 | 0.008 [0.007, 0.008] | 0.006 [0.005, 0.006] | 0.007 [0.007, 0.008] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| dinov2_b14 | imu_simclr | 128 | 0.007 [0.007, 0.008] | 0.007 [0.006, 0.007] | 0.008 [0.008, 0.009] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| videomae_b | imu_jepa | 32 | 0.009 [0.008, 0.010] | 0.011 [0.010, 0.012] | 0.015 [0.014, 0.017] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.002] | – |
| videomae_b | imu_jepa | 64 | 0.010 [0.009, 0.011] | 0.016 [0.014, 0.017] | 0.020 [0.018, 0.022] | 0.001 [0.000, 0.001] | 0.001 [0.001, 0.002] | – |
| videomae_b | imu_jepa | 128 | 0.010 [0.009, 0.010] | 0.017 [0.015, 0.018] | 0.021 [0.019, 0.023] | 0.001 [0.001, 0.001] | 0.001 [0.000, 0.001] | – |
| videomae_b | imu_simclr | 32 | 0.011 [0.010, 0.013] | 0.012 [0.011, 0.013] | 0.011 [0.010, 0.013] | 0.001 [0.000, 0.001] | 0.001 [0.001, 0.002] | – |
| videomae_b | imu_simclr | 64 | 0.014 [0.013, 0.015] | 0.014 [0.013, 0.016] | 0.017 [0.015, 0.019] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| videomae_b | imu_simclr | 128 | 0.014 [0.013, 0.015] | 0.014 [0.012, 0.015] | 0.019 [0.018, 0.020] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| vjepa2_l | imu_jepa | 32 | 0.012 [0.011, 0.013] | 0.019 [0.017, 0.020] | 0.018 [0.016, 0.019] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| vjepa2_l | imu_jepa | 64 | 0.014 [0.013, 0.015] | 0.021 [0.020, 0.023] | 0.021 [0.020, 0.023] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.002] | – |
| vjepa2_l | imu_jepa | 128 | 0.015 [0.014, 0.015] | 0.023 [0.021, 0.025] | 0.023 [0.022, 0.025] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.001] | – |
| vjepa2_l | imu_simclr | 32 | 0.013 [0.012, 0.015] | 0.013 [0.012, 0.015] | 0.012 [0.011, 0.014] | 0.001 [0.000, 0.001] | 0.001 [0.001, 0.002] | – |
| vjepa2_l | imu_simclr | 64 | 0.018 [0.016, 0.019] | 0.017 [0.016, 0.019] | 0.015 [0.014, 0.017] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| vjepa2_l | imu_simclr | 128 | 0.019 [0.017, 0.021] | 0.021 [0.019, 0.023] | 0.015 [0.014, 0.016] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |

## Is a rotation enough? (H2, m = 500)

Ratio = rotation / linear map. Recall is forgiving of distortions that keep neighbour order; pair_cos (mean cosine to the true partner) is not.

| x encoder | y encoder | k | R@1 rot | R@1 linear | ratio | pair_cos rot | pair_cos linear | ratio |
|---|---|---|---|---|---|---|---|---|
| dinov2_b14 | imu_jepa | 32 | 0.007 | 0.008 | 1.00 | 0.259 | 0.546 | 0.47 |
| dinov2_b14 | imu_jepa | 64 | 0.009 | 0.009 | 1.02 | 0.245 | 0.580 | 0.42 |
| dinov2_b14 | imu_jepa | 128 | 0.010 | 0.011 | 0.91 | 0.235 | 0.586 | 0.40 |
| dinov2_b14 | imu_simclr | 32 | 0.009 | 0.009 | 1.08 | 0.167 | 0.237 | 0.71 |
| dinov2_b14 | imu_simclr | 64 | 0.012 | 0.010 | 1.17 | 0.158 | 0.252 | 0.62 |
| dinov2_b14 | imu_simclr | 128 | 0.013 | 0.012 | 1.10 | 0.153 | 0.262 | 0.58 |
| videomae_b | imu_jepa | 32 | 0.011 | 0.020 | 0.55 | 0.396 | 0.602 | 0.66 |
| videomae_b | imu_jepa | 64 | 0.011 | 0.026 | 0.43 | 0.393 | 0.671 | 0.59 |
| videomae_b | imu_jepa | 128 | 0.011 | 0.037 | 0.30 | 0.390 | 0.697 | 0.56 |
| videomae_b | imu_simclr | 32 | 0.016 | 0.020 | 0.79 | 0.328 | 0.414 | 0.79 |
| videomae_b | imu_simclr | 64 | 0.018 | 0.036 | 0.50 | 0.327 | 0.466 | 0.70 |
| videomae_b | imu_simclr | 128 | 0.019 | 0.053 | 0.36 | 0.325 | 0.492 | 0.66 |
| vjepa2_l | imu_jepa | 32 | 0.016 | 0.030 | 0.52 | 0.415 | 0.686 | 0.61 |
| vjepa2_l | imu_jepa | 64 | 0.018 | 0.041 | 0.45 | 0.395 | 0.713 | 0.55 |
| vjepa2_l | imu_jepa | 128 | 0.018 | 0.050 | 0.37 | 0.383 | 0.738 | 0.52 |
| vjepa2_l | imu_simclr | 32 | 0.021 | 0.024 | 0.85 | 0.317 | 0.435 | 0.73 |
| vjepa2_l | imu_simclr | 64 | 0.026 | 0.040 | 0.66 | 0.305 | 0.464 | 0.66 |
| vjepa2_l | imu_simclr | 128 | 0.032 | 0.056 | 0.58 | 0.297 | 0.485 | 0.61 |

## Recall@1 within ±2.0 s of the true moment (m = 500)

A hit is any frame of the same recording within the tolerance: neighbouring frames are near-duplicates, so exact-frame recall mostly measures noise.

| x encoder | y encoder | k | Rotation (Procrustes) | Linear map (ridge) | CCA | Random rotation |
|---|---|---|---|---|---|---|
| dinov2_b14 | imu_jepa | 32 | 0.017 | 0.020 | 0.021 | 0.002 |
| dinov2_b14 | imu_jepa | 64 | 0.020 | 0.023 | 0.033 | 0.004 |
| dinov2_b14 | imu_jepa | 128 | 0.021 | 0.026 | 0.044 | 0.003 |
| dinov2_b14 | imu_simclr | 32 | 0.021 | 0.020 | 0.027 | 0.003 |
| dinov2_b14 | imu_simclr | 64 | 0.025 | 0.022 | 0.031 | 0.003 |
| dinov2_b14 | imu_simclr | 128 | 0.028 | 0.025 | 0.037 | 0.003 |
| videomae_b | imu_jepa | 32 | 0.019 | 0.033 | 0.034 | 0.002 |
| videomae_b | imu_jepa | 64 | 0.019 | 0.041 | 0.046 | 0.003 |
| videomae_b | imu_jepa | 128 | 0.019 | 0.051 | 0.058 | 0.002 |
| videomae_b | imu_simclr | 32 | 0.025 | 0.032 | 0.032 | 0.003 |
| videomae_b | imu_simclr | 64 | 0.028 | 0.052 | 0.049 | 0.003 |
| videomae_b | imu_simclr | 128 | 0.029 | 0.068 | 0.065 | 0.003 |
| vjepa2_l | imu_jepa | 32 | 0.029 | 0.041 | 0.043 | 0.003 |
| vjepa2_l | imu_jepa | 64 | 0.030 | 0.058 | 0.060 | 0.003 |
| vjepa2_l | imu_jepa | 128 | 0.031 | 0.070 | 0.079 | 0.003 |
| vjepa2_l | imu_simclr | 32 | 0.029 | 0.035 | 0.037 | 0.003 |
| vjepa2_l | imu_simclr | 64 | 0.036 | 0.054 | 0.051 | 0.003 |
| vjepa2_l | imu_simclr | 128 | 0.043 | 0.071 | 0.060 | 0.003 |

## Go / no-go reading

- y = imu_jepa, m = 50: vjepa2_l > videomae_b > dinov2_b14 | best 0.011 (11x chance), worst 0.005 → separated
- y = imu_jepa, m = 100: vjepa2_l > videomae_b > dinov2_b14 | best 0.012 (12x chance), worst 0.005 → separated
- y = imu_jepa, m = 250: vjepa2_l > videomae_b > dinov2_b14 | best 0.015 (15x chance), worst 0.006 → separated
- y = imu_simclr, m = 50: vjepa2_l > videomae_b > dinov2_b14 | best 0.011 (11x chance), worst 0.005 → separated
- y = imu_simclr, m = 100: vjepa2_l > videomae_b > dinov2_b14 | best 0.013 (14x chance), worst 0.006 → separated
- y = imu_simclr, m = 250: vjepa2_l > videomae_b > dinov2_b14 | best 0.017 (17x chance), worst 0.008 → separated

**GO: rotation curves separate by encoder well above chance.**
