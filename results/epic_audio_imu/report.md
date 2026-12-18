# epic_audio_imu

Dataset `epic`, audio → imu, test gallery n = 1010 (chance R@1 = 0.0010), PCA fitted on `pool`, 20 anchor draws per point.

## Anchor efficiency (Table 1)

Rotation (Procrustes) R@1 relative to the best linear-bridge plateau (max of rotation, ridge, CCA at the largest m; `set by` names it).

| x encoder | y encoder | k | plateau R@1 | set by | rotation final R@1 | final/plateau | m50 | m80 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| clap_htsat | imu_jepa | 32 | 0.004 | cca | 0.004 | 0.94 | 10 | 201 | 0.655 |
| ast_audioset | imu_jepa | 32 | 0.006 | ridge | 0.004 | 0.68 | 83 | never | 0.449 |
| clap_htsat | imu_jepa | 64 | 0.004 | cca | 0.003 | 0.59 | 20 | never | 0.627 |
| ast_audioset | imu_jepa | 64 | 0.005 | cca | 0.004 | 0.82 | 29 | 401 | 0.595 |
| ast_audioset | imu_simclr | 32 | 0.004 | ridge | 0.003 | 0.87 | 36 | 162 | 0.643 |
| clap_htsat | imu_simclr | 32 | 0.004 | cca | 0.004 | 0.87 | 16 | 365 | 0.633 |
| clap_htsat | imu_simclr | 64 | 0.004 | cca | 0.003 | 0.95 | 15 | 110 | 0.752 |
| ast_audioset | imu_simclr | 64 | 0.005 | cca | 0.003 | 0.75 | 31 | never | 0.573 |

## Methods and controls at m = 100 (mean R@1, 95 % CI)

| x encoder | y encoder | k | Rotation (Procrustes) | Linear map (ridge) | CCA | Random rotation | Shuffled anchors | Identity |
|---|---|---|---|---|---|---|---|---|
| ast_audioset | imu_jepa | 32 | 0.003 [0.003, 0.004] | 0.003 [0.002, 0.003] | 0.003 [0.003, 0.004] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.002] | – |
| ast_audioset | imu_jepa | 64 | 0.003 [0.003, 0.004] | 0.003 [0.003, 0.004] | 0.004 [0.003, 0.004] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.002] | – |
| ast_audioset | imu_simclr | 32 | 0.003 [0.002, 0.003] | 0.003 [0.002, 0.003] | 0.002 [0.002, 0.003] | 0.001 [0.000, 0.001] | 0.001 [0.001, 0.001] | – |
| ast_audioset | imu_simclr | 64 | 0.003 [0.002, 0.003] | 0.003 [0.002, 0.003] | 0.002 [0.001, 0.003] | 0.001 [0.001, 0.001] | 0.001 [0.001, 0.001] | – |
| clap_htsat | imu_jepa | 32 | 0.002 [0.002, 0.003] | 0.003 [0.002, 0.003] | 0.003 [0.002, 0.003] | 0.001 [0.001, 0.001] | 0.001 [0.000, 0.001] | – |
| clap_htsat | imu_jepa | 64 | 0.003 [0.002, 0.003] | 0.003 [0.002, 0.004] | 0.004 [0.003, 0.004] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.001] | – |
| clap_htsat | imu_simclr | 32 | 0.003 [0.002, 0.003] | 0.002 [0.002, 0.003] | 0.002 [0.001, 0.003] | 0.000 [0.000, 0.001] | 0.001 [0.001, 0.002] | – |
| clap_htsat | imu_simclr | 64 | 0.003 [0.002, 0.004] | 0.003 [0.002, 0.003] | 0.003 [0.002, 0.003] | 0.001 [0.001, 0.002] | 0.001 [0.001, 0.001] | – |

## Is a rotation enough? (H2, m = 500)

Ratio = rotation / linear map. Recall is forgiving of distortions that keep neighbour order; pair_cos (mean cosine to the true partner) is not.

| x encoder | y encoder | k | R@1 rot | R@1 linear | ratio | pair_cos rot | pair_cos linear | ratio |
|---|---|---|---|---|---|---|---|---|
| ast_audioset | imu_jepa | 32 | 0.004 | 0.006 | 0.68 | 0.165 | 0.335 | 0.49 |
| ast_audioset | imu_jepa | 64 | 0.004 | 0.005 | 0.90 | 0.154 | 0.346 | 0.44 |
| ast_audioset | imu_simclr | 32 | 0.003 | 0.004 | 0.87 | 0.094 | 0.151 | 0.62 |
| ast_audioset | imu_simclr | 64 | 0.003 | 0.003 | 1.19 | 0.091 | 0.158 | 0.57 |
| clap_htsat | imu_jepa | 32 | 0.004 | 0.003 | 1.31 | 0.171 | 0.326 | 0.53 |
| clap_htsat | imu_jepa | 64 | 0.003 | 0.004 | 0.61 | 0.164 | 0.319 | 0.51 |
| clap_htsat | imu_simclr | 32 | 0.004 | 0.003 | 1.02 | 0.104 | 0.155 | 0.67 |
| clap_htsat | imu_simclr | 64 | 0.003 | 0.003 | 1.09 | 0.098 | 0.151 | 0.65 |

## Recall@1 within ±2.0 s of the true moment (m = 500)

A hit is any frame of the same recording within the tolerance: neighbouring frames are near-duplicates, so exact-frame recall mostly measures noise.

| x encoder | y encoder | k | Rotation (Procrustes) | Linear map (ridge) | CCA | Random rotation |
|---|---|---|---|---|---|---|
| ast_audioset | imu_jepa | 32 | 0.011 | 0.012 | 0.011 | 0.003 |
| ast_audioset | imu_jepa | 64 | 0.011 | 0.013 | 0.013 | 0.003 |
| ast_audioset | imu_simclr | 32 | 0.008 | 0.010 | 0.008 | 0.003 |
| ast_audioset | imu_simclr | 64 | 0.009 | 0.008 | 0.010 | 0.002 |
| clap_htsat | imu_jepa | 32 | 0.011 | 0.010 | 0.012 | 0.003 |
| clap_htsat | imu_jepa | 64 | 0.009 | 0.010 | 0.013 | 0.003 |
| clap_htsat | imu_simclr | 32 | 0.009 | 0.008 | 0.009 | 0.003 |
| clap_htsat | imu_simclr | 64 | 0.010 | 0.010 | 0.009 | 0.003 |

## Go / no-go reading

- y = imu_jepa, m = 50: ast_audioset > clap_htsat | best 0.002 (2x chance), worst 0.002 → CIs overlap
- y = imu_jepa, m = 100: ast_audioset > clap_htsat | best 0.003 (3x chance), worst 0.002 → CIs overlap
- y = imu_jepa, m = 250: clap_htsat > ast_audioset | best 0.003 (3x chance), worst 0.003 → CIs overlap
- y = imu_simclr, m = 50: clap_htsat > ast_audioset | best 0.002 (2x chance), worst 0.002 → CIs overlap
- y = imu_simclr, m = 100: ast_audioset > clap_htsat | best 0.003 (3x chance), worst 0.003 → CIs overlap
- y = imu_simclr, m = 250: ast_audioset > clap_htsat | best 0.003 (3x chance), worst 0.003 → CIs overlap

**NO CLEAR SEPARATION: consider the scenario C/D framing (plan §9) before scaling up.**
