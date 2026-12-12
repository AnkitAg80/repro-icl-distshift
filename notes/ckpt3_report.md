# ICL checkpoint 3 — Table 1 evaluation

December 9, 2026

<!-- BEGIN VERDICT -->

**Reproduced (pre-registered criteria): the qualitative cliff in Table 1, not every value.**

One independently trained degree-one checkpoint (U(−1,1) training, 500,000 updates, single training seed) has near-zero in-distribution error (σ=1 MSE 3.5e-05, about 4× the paper's 9e-06). Error rises sharply with σ to 25.85 at σ=10, inside the paper's 27.1 ± 2.3. NMSE rises 8.3e-05 → 0.33 → 0.61 at σ=1, 5, 10 (paper 2.05e-05, 0.37, 0.65). At σ=2, 3, and 5, MSE is 19–30% below the paper with paired draws and 6–13% below with fresh per-σ draws. [Paper Tables 1, 3 and 4](https://arxiv.org/html/2502.03503v4) · [Paired evaluation](table1/uniform-paired.json) · [Unpaired evaluation](table1/uniform-unpaired.json)

<!-- END VERDICT -->

[Preregistration](preregistration.md) · [Primary results](table1/uniform-paired.json)

## Checkpoints and protocol

- The evaluator loaded each arm's final `state.pt`. Uniform stored zero-based `train_step=499999`, and all Adam step counters were `500000`. Training used plain Adam with zero weight decay. The released-config `bigaussian` arm stored `train_step=500000` after `500001` updates. Its exported `model_500000.pt` and the model weights in `state.pt` matched tensor for tensor. Both arms used training seed 42. [Checkpoint verification and hashes](table1/checkpoints.log)
- Uniform training met the convergence check. The sampled mean full-prompt training loss was `0.01453–0.01459` across the final four 10,000-update windows. The final logged minibatch loss was `0.0173093`. Training loss includes the first two positions, which the evaluation excludes. [Training-loss audit](table1/training-loss.log)
- Both arms were evaluated on a local RTX 3050 Laptop GPU using the evaluator at `b6cb870` with an inference batch size of 64. Each run uses 100 degree-one functions per seed, 64 prompts per function, 41 points per prompt, and evaluation seeds `42, 123, 456, 789, 1011`. Inputs remain uniform on `[-1, 1]` while σ scales both coefficients. `[2:]` scores positions 2–40 and `[3:]` drops position 2. Paired runs reuse the same base draws across scales. Unpaired runs draw fresh functions and prompts per scale. [Appendix C](https://arxiv.org/html/2502.03503v4#A3)
- Reported spreads are population standard deviations across the five evaluation seeds for a single training seed. NMSE is calculated within each seed as total squared error divided by total squared target values, then averaged across seeds.

### Declared differences

<!-- BEGIN PROTOCOL -->

The uniform arm uses the released GPT-2 architecture with 12 pre-normalized layers, 8 heads, width 256, final LayerNorm, and zero dropout. It interleaves scalar inputs and labels and reads predictions at input tokens. Its positional table has 512 entries and its prompts use at most 82 tokens. The stock token-embedding table has shape `(50257, 256)` and is unused because the model receives scalar embeddings directly. Training inputs and coefficients are U(−1,1), with fresh noiseless degree-one prompts. At test time the inputs stay U(−1,1) and σ scales both coefficients.

- **Optimizer and curriculum.** Plain Adam, zero weight decay, no decoupled decay, fixed learning rate 1e-4, β=(0.9, 0.999), ε=1e-8 and batch size 64. The degree stays at one. The context grows from 11 to 41 points by two every 2,000 updates. The loader restores model, optimizer and RNG state and replays the curriculum at resume. Like the authors' released training code, our loss averages squared error over every prompt position, including the first prediction. A literal reading of the sum in the paper's Eq. (1) starts at the next prediction.
- **Hardware and precision.** The paper reports about four hours on one A100 80 GB. Its released PyTorch 1.11 environment permitted TF32 CUDA matmul by default on that GPU and lists Transformers 4.17.0. The paper gives no run-specific precision setting. We ran three resumed Kaggle sessions using the dual-T4 launcher. The final session log records Tesla T4, PyTorch 2.11.0+cu130 and Transformers 4.53.3. The first two logs omit GPU names. Training used FP32 with SDPA. T4 hardware has no TF32 support. The full evaluation ran on an RTX 3050 with PyTorch 2.7.1+cu128 and Transformers 4.53.3, using FP32 model inference and the default CUDA matmul setting of TF32 disabled. The CPU demonstrations use NumPy FP32.
- **Training sessions.** The uniform checkpoint advanced from 0 → 231,036 updates on account B, then → 455,079 on B, then → 500,000 on account A after B's weekly quota ran out. The three logged training loops took approximately 11 h, 11 h and 2.2 h, at roughly 5.7–5.8 updates per second.
- **Draws.** We trained one checkpoint per arm with seed 42. The paper does not specify a training seed. The reported spreads are population standard deviations (`ddof=0`) across its five evaluation seeds. With `ddof=1`, the values would be about 1.118× as large. These spreads describe test draws for one trained model. Our NumPy `default_rng` draws fresh inputs for each function. The paper does not state its exact generator, and the upstream evaluation utility reused one input grid across functions. The primary evaluation reuses base draws across σ. The paper's kernel rows suggest different draws, so we also evaluate fresh functions and prompts at each σ.
- **Scoring and numerics.** We score Eq. (7)'s `[2:]` and report `[3:]` to check the alternative reading of the prose. The full evaluation casts inputs and model labels to float32, constructs target labels in float64 and uses inference batches of 64. It reports the Table 1 scale subset for MSE and NMSE. Tables 3 and 4 also include intermediate scales outside that subset.
- **Kernel conventions.** The authors did not release baseline code. We use polynomial kernel `1 + xx′`, unnormalized ridge `K + λI` with λ=1e-3, and RBF bandwidth from a 4,096-point uniform training-distribution grid at seed 0 plus the paper's 1e-6 epsilon. Appendix C leaves the polynomial formula, ridge normalization, and exact bandwidth grid unspecified.

<!-- END PROTOCOL -->

## Independent verification

<!-- BEGIN VERIFICATION -->

Three independent checkers from distinct model families confirmed the protocol and the Reproduced tier. Antigravity / Gemini ([icl_ckpt3_agy.md](../space/data/verification/icl_ckpt3_agy.md)), lj-claude / Claude ([icl_ckpt3_claude.md](../space/data/verification/icl_ckpt3_claude.md)), Grok / xAI ([icl_ckpt3_grok.md](../space/data/verification/icl_ckpt3_grok.md)). The reports will also appear in the agent-trace dataset.

The seed-42 paired GPU re-run was bit-identical across all stored metrics, methods and positions. The training logs and Adam step counters confirm continuity across the three sessions (0 → 231,036 → 455,079 → 500,000 updates).

<!-- END VERIFICATION -->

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

<!-- BEGIN COMPARISON -->

At σ=10 our Transformer MSE is about 112× the paper's published KRR-RBF (0.230). The paper's own ratio is about 118×. [Paper Table 1](https://arxiv.org/html/2502.03503v4#S3.T1)

The paired KRR rows are roughly 2–8× the paper's. NW is within about 30%. The authors released no KRR or NW baseline code. Appendix C leaves the polynomial kernel formula, ridge normalization and bandwidth-grid size and seed unspecified. Dropping position 2 changes the baselines without reconciling all rows. At σ=10 KRR-Poly falls below the published value and KRR-RBF remains about 1.3× the paper's. [Appendix C](https://arxiv.org/html/2502.03503v4#A3)

<!-- END COMPARISON -->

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

<!-- BEGIN GAUSSIAN -->

**Extra run, not a paper claim.** The released configuration trains inputs and coefficients on N(0,1) instead of U(−1,1). On the same test protocol it stays accurate through σ=7 (MSE 0.024) and reaches 0.51 at σ=10. This points in the same direction as Appendix G.3 Table 7's finding that wider training support delays degradation. The comparison is not like-for-like because both training distributions change and unbounded Gaussian tails differ from widening a uniform range. It keeps σ=1 accurate (3.5e-05 versus Table 7's 0.01 and 0.13). σ > 10 was not tested, so this shows a later collapse, not immunity. Reproducing Table 1 requires replacing the released configuration with U(−1,1). Table 7 is paper-reported, not reproduced by us. [Paper Table 7](https://arxiv.org/html/2502.03503v4#A7.T7)

<!-- END GAUSSIAN -->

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
