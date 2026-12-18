# utd_mhad

Dataset `utd_mhad`, video → imu, test gallery n = 250 (chance R@1 = 0.0040), PCA fitted on `pool`, 20 anchor draws per point.

## Anchor efficiency (Table 1)

Rotation (Procrustes) R@1 relative to the best linear-bridge plateau (max of rotation, ridge, CCA at the largest m; `set by` names it).

| x encoder | y encoder | k | plateau R@1 | set by | rotation final R@1 | final/plateau | m50 | m80 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| videomae_b | imu_jepa | 32 | 0.129 | cca | 0.040 | 0.31 | never | never | 0.250 |
| dinov2_b14 | imu_jepa | 32 | 0.136 | cca | 0.033 | 0.24 | never | never | 0.217 |
| vjepa2_l | imu_jepa | 32 | 0.178 | cca | 0.052 | 0.29 | never | never | 0.212 |
| videomae_b | imu_jepa | 64 | 0.250 | cca | 0.045 | 0.18 | never | never | 0.142 |
| vjepa2_l | imu_jepa | 64 | 0.304 | cca | 0.057 | 0.19 | never | never | 0.134 |
| dinov2_b14 | imu_jepa | 64 | 0.248 | cca | 0.039 | 0.16 | never | never | 0.133 |
| vjepa2_l | imu_simclr | 32 | 0.164 | cca | 0.101 | 0.61 | 166 | never | 0.388 |
| videomae_b | imu_simclr | 32 | 0.143 | cca | 0.076 | 0.53 | 316 | never | 0.357 |
| dinov2_b14 | imu_simclr | 32 | 0.168 | cca | 0.090 | 0.54 | 362 | never | 0.344 |
| vjepa2_l | imu_simclr | 64 | 0.294 | cca | 0.115 | 0.39 | never | never | 0.244 |
| videomae_b | imu_simclr | 64 | 0.257 | cca | 0.097 | 0.38 | never | never | 0.235 |
| dinov2_b14 | imu_simclr | 64 | 0.303 | cca | 0.110 | 0.36 | never | never | 0.229 |

## Methods and controls at m = 100 (mean R@1, 95 % CI)

| x encoder | y encoder | k | Rotation (Procrustes) | Linear map (ridge) | CCA | Random rotation | Shuffled anchors | Identity |
|---|---|---|---|---|---|---|---|---|
| dinov2_b14 | imu_jepa | 32 | 0.034 [0.031, 0.036] | 0.056 [0.052, 0.059] | 0.115 [0.109, 0.121] | 0.004 [0.002, 0.005] | 0.004 [0.002, 0.005] | – |
| dinov2_b14 | imu_jepa | 64 | 0.037 [0.033, 0.040] | 0.062 [0.059, 0.066] | 0.177 [0.171, 0.184] | 0.005 [0.004, 0.007] | 0.005 [0.004, 0.007] | – |
| dinov2_b14 | imu_simclr | 32 | 0.066 [0.059, 0.072] | 0.079 [0.073, 0.085] | 0.111 [0.104, 0.117] | 0.004 [0.003, 0.005] | 0.004 [0.002, 0.005] | – |
| dinov2_b14 | imu_simclr | 64 | 0.077 [0.072, 0.083] | 0.092 [0.086, 0.099] | 0.166 [0.157, 0.174] | 0.003 [0.001, 0.004] | 0.005 [0.003, 0.006] | – |
| videomae_b | imu_jepa | 32 | 0.037 [0.034, 0.039] | 0.049 [0.044, 0.055] | 0.114 [0.109, 0.119] | 0.004 [0.003, 0.005] | 0.005 [0.003, 0.007] | – |
| videomae_b | imu_jepa | 64 | 0.040 [0.037, 0.043] | 0.059 [0.055, 0.063] | 0.171 [0.165, 0.177] | 0.004 [0.002, 0.005] | 0.005 [0.004, 0.007] | – |
| videomae_b | imu_simclr | 32 | 0.060 [0.056, 0.065] | 0.072 [0.067, 0.077] | 0.099 [0.091, 0.106] | 0.004 [0.002, 0.005] | 0.005 [0.003, 0.006] | – |
| videomae_b | imu_simclr | 64 | 0.066 [0.061, 0.071] | 0.085 [0.079, 0.091] | 0.155 [0.147, 0.163] | 0.003 [0.002, 0.004] | 0.004 [0.003, 0.006] | – |
| vjepa2_l | imu_jepa | 32 | 0.040 [0.036, 0.045] | 0.072 [0.066, 0.078] | 0.128 [0.121, 0.134] | 0.004 [0.003, 0.005] | 0.004 [0.003, 0.006] | – |
| vjepa2_l | imu_jepa | 64 | 0.045 [0.041, 0.048] | 0.075 [0.068, 0.083] | 0.194 [0.186, 0.203] | 0.005 [0.003, 0.006] | 0.005 [0.003, 0.007] | – |
| vjepa2_l | imu_simclr | 32 | 0.072 [0.068, 0.076] | 0.092 [0.087, 0.097] | 0.117 [0.111, 0.123] | 0.003 [0.002, 0.005] | 0.004 [0.002, 0.005] | – |
| vjepa2_l | imu_simclr | 64 | 0.079 [0.074, 0.084] | 0.107 [0.100, 0.115] | 0.169 [0.162, 0.176] | 0.004 [0.003, 0.006] | 0.005 [0.003, 0.007] | – |

## Is a rotation enough? (H2, m = 500)

Ratio = rotation / linear map. Recall is forgiving of distortions that keep neighbour order; pair_cos (mean cosine to the true partner) is not.

| x encoder | y encoder | k | R@1 rot | R@1 linear | ratio | pair_cos rot | pair_cos linear | ratio |
|---|---|---|---|---|---|---|---|---|
| dinov2_b14 | imu_jepa | 32 | 0.033 | 0.069 | 0.48 | 0.338 | 0.740 | 0.46 |
| dinov2_b14 | imu_jepa | 64 | 0.039 | 0.081 | 0.47 | 0.335 | 0.778 | 0.43 |
| dinov2_b14 | imu_simclr | 32 | 0.090 | 0.133 | 0.68 | 0.325 | 0.473 | 0.69 |
| dinov2_b14 | imu_simclr | 64 | 0.110 | 0.219 | 0.50 | 0.330 | 0.538 | 0.61 |
| videomae_b | imu_jepa | 32 | 0.040 | 0.048 | 0.82 | 0.430 | 0.716 | 0.60 |
| videomae_b | imu_jepa | 64 | 0.045 | 0.064 | 0.70 | 0.427 | 0.749 | 0.57 |
| videomae_b | imu_simclr | 32 | 0.076 | 0.108 | 0.71 | 0.314 | 0.452 | 0.69 |
| videomae_b | imu_simclr | 64 | 0.097 | 0.168 | 0.57 | 0.319 | 0.505 | 0.63 |
| vjepa2_l | imu_jepa | 32 | 0.052 | 0.098 | 0.53 | 0.417 | 0.753 | 0.55 |
| vjepa2_l | imu_jepa | 64 | 0.057 | 0.139 | 0.41 | 0.414 | 0.791 | 0.52 |
| vjepa2_l | imu_simclr | 32 | 0.101 | 0.149 | 0.68 | 0.352 | 0.506 | 0.69 |
| vjepa2_l | imu_simclr | 64 | 0.115 | 0.235 | 0.49 | 0.355 | 0.565 | 0.63 |

## Zero-shot cross-modal transfer (Table 2)

Classifier trained on y-side embeddings, applied to bridged x-side test items.

| x | y | k | method | m | cross acc [95 % CI] | within acc | chance |
|---|---|---|---|---|---|---|---|
| dinov2_b14 | imu_jepa | 32 | cca | 500 | 0.251 [0.242, 0.259] | 0.876 | 0.060 |
| dinov2_b14 | imu_jepa | 32 | procrustes | 500 | 0.183 [0.178, 0.189] | 0.856 | 0.060 |
| dinov2_b14 | imu_jepa | 32 | random_rot | 500 | 0.041 [0.032, 0.050] | 0.856 | 0.060 |
| dinov2_b14 | imu_jepa | 32 | ridge | 500 | 0.404 [0.399, 0.409] | 0.856 | 0.060 |
| dinov2_b14 | imu_jepa | 64 | cca | 500 | 0.370 [0.359, 0.380] | 0.947 | 0.060 |
| dinov2_b14 | imu_jepa | 64 | procrustes | 500 | 0.319 [0.311, 0.327] | 0.928 | 0.060 |
| dinov2_b14 | imu_jepa | 64 | random_rot | 500 | 0.039 [0.032, 0.045] | 0.928 | 0.060 |
| dinov2_b14 | imu_jepa | 64 | ridge | 500 | 0.634 [0.629, 0.640] | 0.928 | 0.060 |
| dinov2_b14 | imu_simclr | 32 | cca | 500 | 0.454 [0.447, 0.461] | 0.921 | 0.060 |
| dinov2_b14 | imu_simclr | 32 | procrustes | 500 | 0.293 [0.284, 0.301] | 0.916 | 0.060 |
| dinov2_b14 | imu_simclr | 32 | random_rot | 500 | 0.040 [0.033, 0.046] | 0.916 | 0.060 |
| dinov2_b14 | imu_simclr | 32 | ridge | 500 | 0.438 [0.431, 0.446] | 0.916 | 0.060 |
| dinov2_b14 | imu_simclr | 64 | cca | 500 | 0.512 [0.504, 0.520] | 0.935 | 0.060 |
| dinov2_b14 | imu_simclr | 64 | procrustes | 500 | 0.331 [0.323, 0.340] | 0.932 | 0.060 |
| dinov2_b14 | imu_simclr | 64 | random_rot | 500 | 0.042 [0.036, 0.049] | 0.932 | 0.060 |
| dinov2_b14 | imu_simclr | 64 | ridge | 500 | 0.599 [0.590, 0.608] | 0.932 | 0.060 |
| videomae_b | imu_jepa | 32 | cca | 500 | 0.303 [0.294, 0.311] | 0.885 | 0.060 |
| videomae_b | imu_jepa | 32 | procrustes | 500 | 0.202 [0.191, 0.213] | 0.856 | 0.060 |
| videomae_b | imu_jepa | 32 | random_rot | 500 | 0.034 [0.027, 0.041] | 0.856 | 0.060 |
| videomae_b | imu_jepa | 32 | ridge | 500 | 0.424 [0.417, 0.431] | 0.856 | 0.060 |
| videomae_b | imu_jepa | 64 | cca | 500 | 0.443 [0.434, 0.451] | 0.935 | 0.060 |
| videomae_b | imu_jepa | 64 | procrustes | 500 | 0.372 [0.362, 0.381] | 0.928 | 0.060 |
| videomae_b | imu_jepa | 64 | random_rot | 500 | 0.038 [0.029, 0.047] | 0.928 | 0.060 |
| videomae_b | imu_jepa | 64 | ridge | 500 | 0.629 [0.617, 0.641] | 0.928 | 0.060 |
| videomae_b | imu_simclr | 32 | cca | 500 | 0.385 [0.377, 0.394] | 0.920 | 0.060 |
| videomae_b | imu_simclr | 32 | procrustes | 500 | 0.271 [0.263, 0.279] | 0.916 | 0.060 |
| videomae_b | imu_simclr | 32 | random_rot | 500 | 0.036 [0.028, 0.044] | 0.916 | 0.060 |
| videomae_b | imu_simclr | 32 | ridge | 500 | 0.404 [0.397, 0.411] | 0.916 | 0.060 |
| videomae_b | imu_simclr | 64 | cca | 500 | 0.554 [0.544, 0.564] | 0.930 | 0.060 |
| videomae_b | imu_simclr | 64 | procrustes | 500 | 0.399 [0.391, 0.407] | 0.932 | 0.060 |
| videomae_b | imu_simclr | 64 | random_rot | 500 | 0.040 [0.033, 0.047] | 0.932 | 0.060 |
| videomae_b | imu_simclr | 64 | ridge | 500 | 0.620 [0.612, 0.628] | 0.932 | 0.060 |
| vjepa2_l | imu_jepa | 32 | cca | 500 | 0.345 [0.333, 0.356] | 0.883 | 0.060 |
| vjepa2_l | imu_jepa | 32 | procrustes | 500 | 0.245 [0.236, 0.254] | 0.856 | 0.060 |
| vjepa2_l | imu_jepa | 32 | random_rot | 500 | 0.036 [0.030, 0.042] | 0.856 | 0.060 |
| vjepa2_l | imu_jepa | 32 | ridge | 500 | 0.548 [0.540, 0.555] | 0.856 | 0.060 |
| vjepa2_l | imu_jepa | 64 | cca | 500 | 0.598 [0.588, 0.608] | 0.927 | 0.060 |
| vjepa2_l | imu_jepa | 64 | procrustes | 500 | 0.462 [0.453, 0.470] | 0.928 | 0.060 |
| vjepa2_l | imu_jepa | 64 | random_rot | 500 | 0.033 [0.026, 0.040] | 0.928 | 0.060 |
| vjepa2_l | imu_jepa | 64 | ridge | 500 | 0.803 [0.797, 0.809] | 0.928 | 0.060 |
| vjepa2_l | imu_simclr | 32 | cca | 500 | 0.559 [0.551, 0.567] | 0.918 | 0.060 |
| vjepa2_l | imu_simclr | 32 | procrustes | 500 | 0.338 [0.329, 0.348] | 0.916 | 0.060 |
| vjepa2_l | imu_simclr | 32 | random_rot | 500 | 0.039 [0.030, 0.048] | 0.916 | 0.060 |
| vjepa2_l | imu_simclr | 32 | ridge | 500 | 0.600 [0.593, 0.606] | 0.916 | 0.060 |
| vjepa2_l | imu_simclr | 64 | cca | 500 | 0.686 [0.675, 0.697] | 0.933 | 0.060 |
| vjepa2_l | imu_simclr | 64 | procrustes | 500 | 0.473 [0.463, 0.482] | 0.932 | 0.060 |
| vjepa2_l | imu_simclr | 64 | random_rot | 500 | 0.033 [0.027, 0.038] | 0.932 | 0.060 |
| vjepa2_l | imu_simclr | 64 | ridge | 500 | 0.798 [0.790, 0.807] | 0.932 | 0.060 |

## Go / no-go reading

- y = imu_jepa, m = 50: vjepa2_l > videomae_b > dinov2_b14 | best 0.037 (9x chance), worst 0.030 → separated but below 10x chance
- y = imu_jepa, m = 100: vjepa2_l > videomae_b > dinov2_b14 | best 0.040 (10x chance), worst 0.034 → CIs overlap
- y = imu_jepa, m = 250: vjepa2_l > videomae_b > dinov2_b14 | best 0.048 (12x chance), worst 0.033 → separated
- y = imu_simclr, m = 50: vjepa2_l > dinov2_b14 > videomae_b | best 0.055 (14x chance), worst 0.045 → separated
- y = imu_simclr, m = 100: vjepa2_l > dinov2_b14 > videomae_b | best 0.072 (18x chance), worst 0.060 → separated
- y = imu_simclr, m = 250: vjepa2_l > dinov2_b14 > videomae_b | best 0.089 (22x chance), worst 0.069 → separated

**GO: rotation curves separate by encoder well above chance.**
