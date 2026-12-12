# ICL checkpoint 3 — Table 1 evaluation

December 9, 2026

**Uniform verdict — Reproduced.** The preregistered paired `[2:]` evaluation gives Transformer MSE of `3.5325e-5` at σ=1, `3.4741` at σ=5 and `25.851` at σ=10. NMSE rises from `8.3322e-5` to `0.32539` to `0.60546` at those scales. The increase persists after normalizing for target energy. [Preregistration](preregistration.md) · [Primary results](table1/uniform-paired.json)

## Checkpoints and protocol

- The evaluator loaded each arm's final `state.pt`. Uniform stored zero-based `train_step=499999`, and all AdamW counters were `500000`. The released-config `bigaussian` arm stored `train_step=500000` after `500001` updates. Its exported `model_500000.pt` and the model weights in `state.pt` matched tensor for tensor. Both arms used training seed 42. [Checkpoint verification and hashes](table1/checkpoints.log)
- Uniform training met the convergence check. The sampled mean full-prompt training loss was `0.01453–0.01459` across the final four 10,000-update windows. The final logged minibatch loss was `0.0173093`. Training loss includes the first two positions, which the evaluation excludes. [Training-loss audit](table1/training-loss.log)
- Both arms were evaluated on a local RTX 3050 Laptop GPU using the evaluator at `b6cb870` with an inference batch size of 64. Each run uses 100 degree-one functions per seed, 64 prompts per function, 41 points per prompt, and evaluation seeds `42, 123, 456, 789, 1011`. Inputs remain uniform on `[-1, 1]` while σ scales both coefficients. `[2:]` scores positions 2–40 and `[3:]` drops position 2. Paired runs reuse the same base draws across scales. Unpaired runs draw fresh functions and prompts per scale. [Appendix C](https://arxiv.org/html/2502.03503v4#A3)
- Reported spreads are population standard deviations across the five evaluation seeds for a single training seed. NMSE is calculated within each seed as total squared error divided by total squared target values, then averaged across seeds.

## Uniform verdict checks

| Tier checked | Preregistered condition | Paired `[2:]` observation | Met |
| --- | --- | --- | --- |
| Falsified | MSE at σ=10 < `0.5` and MSE at σ=5 ≤ `0.57` | `25.851` and `3.4741` | No, both exceed the thresholds |
| Falsified | Converged σ=1 MSE > `1e-4` | `3.5325e-5` | No |
| Reproduced | σ=1 MSE ≤ `1e-4` | `3.5325e-5` | Yes |
| Reproduced | σ=5 MSE > `0.74` | `3.4741` | Yes |
| Reproduced | σ=10 MSE > `5` | `25.851` | Yes |
| Reproduced | NMSE rises strictly through σ=1, 5, 10 and reaches `0.3` | `8.3322e-5` → `0.32539` → `0.60546` | Yes |

The check proceeds from Falsified to Reproduced and stops there because all Reproduced gates pass. The verdict covers this uniform checkpoint. Five evaluation seeds cannot estimate variability across independently trained checkpoints.

## Paper versus uniform arm

MSE for all Table 1 scales. Local rows use paired `[2:]` and report mean ± evaluation-seed standard deviation. [Paper Table 1](https://arxiv.org/html/2502.03503v4#S3.T1) · [Local primary JSON](table1/uniform-paired.json)

| Source / method | σ=1 | σ=2 | σ=3 | σ=5 | σ=7 | σ=10 |
| --- | --- | --- | --- | --- | --- | --- |
| Paper Transformer | 9e-6 | 0.04 | 0.62 | 4.29 | 10.36 | 27.06 |
| Our Transformer | 3.5325e-05 ± 9.8335e-06 | 0.031342 ± 0.002261 | 0.4362 ± 0.027138 | 3.4741 ± 0.22653 | 9.8454 ± 0.61688 | 25.851 ± 1.5495 |
| Our Least squares | 7.6416e-30 ± 1.0751e-29 | 3.0566e-29 ± 4.3004e-29 | 6.8775e-29 ± 9.6759e-29 | 1.9104e-28 ± 2.6878e-28 | 3.7444e-28 ± 5.268e-28 | 7.6416e-28 ± 1.0751e-27 |
| Paper KRR (Poly) | 2.2e-5 | 9.4e-5 | 2.1e-4 | 6.7e-4 | 1.1e-3 | 2.3e-3 |
| Our KRR (Poly) | 0.00017605 ± 2.2361e-05 | 0.00070421 ± 8.9446e-05 | 0.0015845 ± 0.00020125 | 0.0044013 ± 0.00055904 | 0.0086266 ± 0.0010957 | 0.017605 ± 0.0022361 |
| Paper KRR (RBF) | 0.002 | 0.008 | 0.022 | 0.057 | 0.095 | 0.230 |
| Our KRR (RBF) | 0.005141 ± 0.00025915 | 0.020564 ± 0.0010366 | 0.046269 ± 0.0023324 | 0.12852 ± 0.0064789 | 0.25191 ± 0.012699 | 0.5141 ± 0.025915 |
| Paper NW (RBF) | 0.023 | 0.09 | 0.27 | 0.74 | 1.14 | 2.75 |
| Our NW (RBF) | 0.028698 ± 0.002779 | 0.11479 ± 0.011116 | 0.25828 ± 0.025011 | 0.71745 ± 0.069475 | 1.4062 ± 0.13617 | 2.8698 ± 0.2779 |

Transformer NMSE rises with σ in both the paper's evaluation and our primary evaluation. [Paper Table 4](https://arxiv.org/html/2502.03503v4#A4.T4) · [Local primary JSON](table1/uniform-paired.json)

| Transformer | σ=1 | σ=2 | σ=3 | σ=5 | σ=7 | σ=10 |
| --- | --- | --- | --- | --- | --- | --- |
| Paper Table 4 | 2.05e-5 | 0.02 | 0.15 | 0.37 | 0.52 | 0.65 |
| Uniform paired `[2:]` | 8.3322e-05 ± 2.4152e-05 | 0.018348 ± 0.00065703 | 0.11352 ± 0.002628 | 0.32539 ± 0.0047864 | 0.47054 ± 0.0052251 | 0.60546 ± 0.0050111 |

The primary uniform Transformer MSE is about 3.9× the paper's at σ=1 and 4.5% lower at σ=10. At σ=10 the local Transformer MSE is about 50× the local KRR-RBF MSE. The paper's corresponding ratio is about 118×. [Paper Table 1](https://arxiv.org/html/2502.03503v4#S3.T1)

The kernel baseline convention gap is sensitive to the scoring slice. In paired data, position 2 accounts for 95.3% of polynomial KRR's total squared error, 43.7% of RBF KRR's, and 9.6% of RBF NW's. At σ=10, `[3:]` moves KRR-Poly from `0.017605` to `0.00085232`, KRR-RBF from `0.51410` to `0.29680`, and NW-RBF from `2.8698` to `2.6632`. Appendix C explicitly describes `[2:]` and leaves implementation details such as the polynomial kernel formula, ridge normalization, and bandwidth-grid size and seed unspecified. The sensitivity isolates how much dropping one query changes our baselines. [Appendix C](https://arxiv.org/html/2502.03503v4#A3) · [Prior convention-gap report](ckpt1_report.md)

## Uniform sensitivity

Each cell is mean Transformer MSE / mean Transformer NMSE. All preregistered gate outcomes are the same under each sensitivity as under paired `[2:]`. The σ=1 draws are identical because both modes start their seeded streams at σ=1. [Paired JSON](table1/uniform-paired.json) · [Unpaired JSON](table1/uniform-unpaired.json)

| σ | Paired `[2:]` | Paired `[3:]` | Unpaired `[2:]` | Unpaired `[3:]` |
| --- | --- | --- | --- | --- |
| 1 | 3.5325e-05 / 8.3322e-05 | 1.4043e-05 / 3.3043e-05 | 3.5325e-05 / 8.3322e-05 | 1.4043e-05 / 3.3043e-05 |
| 2 | 0.031342 / 0.018348 | 0.030456 / 0.01783 | 0.034666 / 0.020437 | 0.033833 / 0.01994 |
| 3 | 0.4362 / 0.11352 | 0.43072 / 0.1121 | 0.54285 / 0.13191 | 0.53754 / 0.13059 |
| 5 | 3.4741 / 0.32539 | 3.4525 / 0.32339 | 4.0179 / 0.34485 | 3.999 / 0.34316 |
| 7 | 9.8454 / 0.47054 | 9.8026 / 0.46851 | 10.086 / 0.47542 | 10.049 / 0.4736 |
| 10 | 25.851 / 0.60546 | 25.76 / 0.60337 | 26.921 / 0.61113 | 26.834 / 0.60925 |

## Released-config `bigaussian` metrics

Each cell is mean Transformer MSE / mean Transformer NMSE on the same test protocol. The classical baselines are shared with the uniform arm because the evaluation draws are identical between arms within each sampling mode. [Paired JSON](table1/gaussian-paired.json) · [Unpaired JSON](table1/gaussian-unpaired.json)

| σ | Paired `[2:]` | Paired `[3:]` | Unpaired `[2:]` | Unpaired `[3:]` |
| --- | --- | --- | --- | --- |
| 1 | 3.5219e-05 / 8.2994e-05 | 2.7841e-05 / 6.5467e-05 | 3.5219e-05 / 8.2994e-05 | 2.7841e-05 / 6.5467e-05 |
| 2 | 6.4614e-05 / 3.8197e-05 | 3.2756e-05 / 1.9276e-05 | 5.6072e-05 / 3.3668e-05 | 3.3202e-05 / 1.9837e-05 |
| 3 | 0.00015178 / 3.9807e-05 | 6.2178e-05 / 1.6236e-05 | 0.00015586 / 3.7689e-05 | 7.472e-05 / 1.8219e-05 |
| 5 | 0.0016931 / 0.00015851 | 0.00096125 / 9.0126e-05 | 0.0020425 / 0.00017425 | 0.0012164 / 0.00010366 |
| 7 | 0.024189 / 0.0011549 | 0.01622 / 0.00077542 | 0.022204 / 0.0010469 | 0.015511 / 0.00073054 |
| 10 | 0.50856 / 0.011899 | 0.44907 / 0.010504 | 0.51437 / 0.01172 | 0.46049 / 0.010498 |

## Evaluation artifacts

Each JSON stores the configuration, per-seed and aggregate MSE and NMSE, and per-position MSE for all five methods.

| Run | Results | Command and exit log |
| --- | --- | --- |
| Uniform paired | [JSON](table1/uniform-paired.json) | [Log](table1/uniform-paired.log) |
| Uniform unpaired | [JSON](table1/uniform-unpaired.json) | [Log](table1/uniform-unpaired.log) |
| Released-config paired | [JSON](table1/gaussian-paired.json) | [Log](table1/gaussian-paired.log) |
| Released-config unpaired | [JSON](table1/gaussian-unpaired.json) | [Log](table1/gaussian-unpaired.log) |
