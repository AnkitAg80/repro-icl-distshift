---
title: ICL Table 1 reproduction
emoji: 📉
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.11"
app_file: app.py
license: mit
pinned: false
---

# When in-context regression stops generalizing

## Claim

The paper's uniform-trained Transformer fits degree-one functions with very low error in distribution. When the test coefficients grow, its error rises sharply relative to the kernel baselines. This Space evaluates the uniform arm against that Table 1 claim. [Paper Table 1](https://arxiv.org/html/2502.03503v4#S3.T1) · [Paper Table 4](https://arxiv.org/html/2502.03503v4#A4.T4)

## Verdict and comparison

<!-- BEGIN GENERATED -->

**Reproduced (pre-registered criteria): the qualitative cliff in Table 1, not every value.**

One independently trained degree-one checkpoint (U(−1,1) training, 500,000 updates, single training seed) has near-zero in-distribution error (σ=1 MSE 3.5e-05, about 4× the paper's 9e-06). Error rises sharply with σ to 25.85 at σ=10, inside the paper's 27.1 ± 2.3. NMSE rises 8.3e-05 → 0.33 → 0.61 at σ=1, 5, 10 (paper 2.05e-05, 0.37, 0.65). At σ=2, 3, and 5, MSE is 19–30% below the paper with paired draws and 6–13% below with fresh per-σ draws. [Paper Tables 1, 3 and 4](https://arxiv.org/html/2502.03503v4) · [Paired evaluation](data/uniform-paired.json) · [Unpaired evaluation](data/uniform-unpaired.json)

### Table 1 MSE

| Source / method | σ=1 | σ=2 | σ=3 | σ=5 | σ=7 | σ=10 |
| --- | --- | --- | --- | --- | --- | --- |
| Paper · Transformer | 9e-06 | 0.04 | 0.62 | 4.29 | 10.36 | 27.06 |
| Uniform · Transformer | 3.5325e-05 | 0.031342 | 0.4362 | 3.4741 | 9.8454 | 25.851 |
| Uniform · Least squares | 7.6416e-30 | 3.0566e-29 | 6.8775e-29 | 1.9104e-28 | 3.7444e-28 | 7.6416e-28 |
| Paper · KRR (Poly) | 2.2e-05 | 9.4e-05 | 0.00021 | 0.00067 | 0.0011 | 0.0023 |
| Uniform · KRR (Poly) | 0.00017605 | 0.00070421 | 0.0015845 | 0.0044013 | 0.0086266 | 0.017605 |
| Paper · KRR (RBF) | 0.002 | 0.008 | 0.022 | 0.057 | 0.095 | 0.23 |
| Uniform · KRR (RBF) | 0.005141 | 0.020564 | 0.046269 | 0.12852 | 0.25191 | 0.5141 |
| Paper · NW (RBF) | 0.023 | 0.09 | 0.27 | 0.74 | 1.14 | 2.75 |
| Uniform · NW (RBF) | 0.028698 | 0.11479 | 0.25828 | 0.71745 | 1.4062 | 2.8698 |

### Table 4 Transformer NMSE

| Source / method | σ=1 | σ=2 | σ=3 | σ=5 | σ=7 | σ=10 |
| --- | --- | --- | --- | --- | --- | --- |
| Paper · Transformer | 2.05e-05 | 0.02 | 0.15 | 0.37 | 0.52 | 0.65 |
| Uniform · Transformer | 8.3322e-05 | 0.018348 | 0.11352 | 0.32539 | 0.47054 | 0.60546 |

### Run sizes and measured training time

The full evaluation uses 5 evaluation seeds, 100 functions per seed, 64 prompts per function and 41 points per prompt. The quick check uses one of those seeds, 2 functions and 2 prompts per function, with the same points and scales.

| Arm | Completed updates | Training-loop T4 hours | Model SHA-256 |
| --- | --- | --- | --- |
| uniform | 500,000 | 24.16 | `15fd815b8fe4f5cb9f08eb2dcfe63d7b03f986ed4e25ca664313544497d1ed9c` |
| gaussian | 500,001 | 22.68 | `e8070e6394f8442169e13248d1d8b345d7c5cc0d4afda02d2a3911e15b6fd399` |

Training-loop time sums the elapsed times recorded in the per-arm progress logs. The two arms ran concurrently.

<!-- END GENERATED -->

## Protocol and differences

<!-- BEGIN PROTOCOL -->

The uniform arm uses the released GPT-2 architecture with 12 pre-normalized layers, 8 heads, width 256, final LayerNorm, and zero dropout. It interleaves scalar inputs and labels and reads predictions at input tokens. Its positional table has 512 entries and its prompts use at most 82 tokens. The stock token-embedding table has shape `(50257, 256)` and is unused because the model receives scalar embeddings directly. Training inputs and coefficients are U(−1,1), with fresh noiseless degree-one prompts. At test time the inputs stay U(−1,1) and σ scales both coefficients.

- **Optimizer and curriculum.** Plain Adam, zero weight decay, no decoupled decay, fixed learning rate 1e-4, β=(0.9, 0.999), ε=1e-8 and batch size 64. The degree stays at one. The context grows from 11 to 41 points by two every 2,000 updates. The loader restores model, optimizer and RNG state and replays the curriculum at resume. Like the authors' released training code, our loss averages squared error over every prompt position, including the first prediction. A literal reading of the sum in the paper's Eq. (1) starts at the next prediction.
- **Hardware and precision.** The paper reports about four hours on one A100 80 GB. Its released PyTorch 1.11 environment permitted TF32 CUDA matmul by default on that GPU and lists Transformers 4.17.0. The paper gives no run-specific precision setting. We ran three resumed Kaggle sessions using the dual-T4 launcher. The final session log records Tesla T4, PyTorch 2.11.0+cu130 and Transformers 4.53.3. The first two logs omit GPU names. Training used FP32 with SDPA. T4 hardware has no TF32 support. The full evaluation ran on an RTX 3050 with PyTorch 2.7.1+cu128 and Transformers 4.53.3, using FP32 model inference and the default CUDA matmul setting of TF32 disabled. The CPU demonstrations use NumPy FP32.
- **Training sessions.** The uniform checkpoint advanced from 0 → 231,036 updates on account B, then → 455,079 on B, then → 500,000 on account A after B's weekly quota ran out. The three logged training loops took approximately 11 h, 11 h and 2.2 h, at roughly 5.7–5.8 updates per second.
- **Draws.** We trained one checkpoint per arm with seed 42. The paper does not specify a training seed. The reported spreads are population standard deviations (`ddof=0`) across its five evaluation seeds. With `ddof=1`, the values would be about 1.118× as large. These spreads describe test draws for one trained model. Our NumPy `default_rng` draws fresh inputs for each function. The paper does not state its exact generator, and the upstream evaluation utility reused one input grid across functions. The primary evaluation reuses base draws across σ. The paper's kernel rows suggest different draws, so we also evaluate fresh functions and prompts at each σ.
- **Scoring and numerics.** We score Eq. (7)'s `[2:]` and report `[3:]` to check the alternative reading of the prose. The full evaluation casts inputs and model labels to float32, constructs target labels in float64 and uses inference batches of 64. It reports the Table 1 scale subset for MSE and NMSE. Tables 3 and 4 also include intermediate scales outside that subset.
- **Kernel conventions.** The authors did not release baseline code. We use polynomial kernel `1 + xx′`, unnormalized ridge `K + λI` with λ=1e-3, and RBF bandwidth from a 4,096-point uniform training-distribution grid at seed 0 plus the paper's 1e-6 epsilon. Appendix C leaves the polynomial formula, ridge normalization, and exact bandwidth grid unspecified.

At σ=10 our Transformer MSE is about 112× the paper's published KRR-RBF (0.230). The paper's own ratio is about 118×. [Paper Table 1](https://arxiv.org/html/2502.03503v4#S3.T1)

The paired KRR rows are roughly 2–8× the paper's. NW is within about 30%. The authors released no KRR or NW baseline code. Appendix C leaves the polynomial kernel formula, ridge normalization and bandwidth-grid size and seed unspecified. Dropping position 2 changes the baselines without reconciling all rows. At σ=10 KRR-Poly falls below the published value and KRR-RBF remains about 1.3× the paper's. [Appendix C](https://arxiv.org/html/2502.03503v4#A3)

**Extra run, not a paper claim.** The released configuration trains inputs and coefficients on N(0,1) instead of U(−1,1). On the same test protocol it stays accurate through σ=7 (MSE 0.024) and reaches 0.51 at σ=10. This points in the same direction as Appendix G.3 Table 7's finding that wider training support delays degradation. The comparison is not like-for-like because both training distributions change and unbounded Gaussian tails differ from widening a uniform range. It keeps σ=1 accurate (3.5e-05 versus Table 7's 0.01 and 0.13). σ > 10 was not tested, so this shows a later collapse, not immunity. Reproducing Table 1 requires replacing the released configuration with U(−1,1). Table 7 is paper-reported, not reproduced by us. [Paper Table 7](https://arxiv.org/html/2502.03503v4#A7.T7)

<!-- END PROTOCOL -->

The [pre-registration](data/preregistration.md) revision is dated December 8, 2026, before the full results. See the [training and evaluation logs](logs/) and [failed or interrupted attempts](logs/attempts.md) for the queue stalls, Kaggle quota interruption and session budgets.

## Independent verification

<!-- BEGIN VERIFICATION -->

Three independent checkers from distinct model families confirmed the protocol and the Reproduced tier. Antigravity / Gemini ([icl_ckpt3_agy.md](data/verification/icl_ckpt3_agy.md)), lj-claude / Claude ([icl_ckpt3_claude.md](data/verification/icl_ckpt3_claude.md)), Grok / xAI ([icl_ckpt3_grok.md](data/verification/icl_ckpt3_grok.md)). The reports are also in the [agent-trace dataset](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/icl-agent-trace).

The seed-42 paired GPU re-run was bit-identical across all stored metrics, methods and positions. The training logs and Adam step counters confirm continuity across the three sessions (0 → 231,036 → 455,079 → 500,000 updates).

<!-- END VERIFICATION -->

## Reproduce

For the app and the CPU quick mode, install the Python 3.11 environment from [requirements.txt](requirements.txt). The quick mode runs the committed weights through a NumPy forward pass, so it needs no torch. For full mode (training and GPU evaluation), install [repro/requirements-full.txt](repro/requirements-full.txt) instead. It pins CUDA torch (2.7.1+cu128, as used for our evaluation) and `transformers==4.53.3`, which cannot share an environment with Gradio 6 because of their `huggingface-hub` ranges. When using Git, run `git lfs pull` to fetch the model files.

```bash
python app.py
python run_repro.py --mode quick
```

The quick button runs the same fixed CPU evaluation as the CLI. It loads the final uniform model and evaluates every published scale and all five methods on the smaller draw described above. The output places that draw beside the recorded full-run means. The quick check uses a NumPy FP32 forward pass against the same safetensors weights. `test_cpu.py` checks its predictions against the original PyTorch Transformer. Full mode uses the original PyTorch implementation.

For training and the full evaluation, use a CUDA environment with the matching CUDA build of Torch, such as `torch==2.7.1+cu128`, in place of the CPU pin. Use a separate run directory per arm.

```bash
python run_repro.py --mode full --arm uniform --run-dir runs/uniform --gpu 0
python run_repro.py --mode full --arm gaussian --run-dir runs/gaussian --gpu 1
```

Full mode prints the training command and both evaluation commands. Add `--execute` to run them on the configured CUDA device. Training honors the session budget. Resume with the same run directory or point `--resume-from` at the previous session's arm directory containing `state.pt` and `config.yaml`. The full evaluator runs after the configured training updates finish. Keep all previous logs and checkpoint files in a separate Kaggle session output or local directory.

## Agent trace

Agent trace dataset: [https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/icl-agent-trace](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/icl-agent-trace)

## Takeaways (written by the human participant)

_To be written by the human participant._
