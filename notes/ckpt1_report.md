# ICL checkpoint 1 report

## Smoke tests

- The released Gaussian config ran three CUDA updates with the 12-layer, eight-head, 256-wide GPT-2 at batch 2 and 41 points. Final training loss was **1.140219**.
- The uniform smoke used a two-layer, two-head, 32-wide GPT-2, batch 8 and a 5-to-11 point curriculum. With seed 42, training stopped after 120 updates at loss **0.357371**. It resumed at zero-indexed step 120 and ended at loss **0.239007** after 200 updates. Model parameters and optimizer state matched a seeded uninterrupted 200-update run exactly.
- Four regression tests covered the released and paper configs, seeded sampling, baseline formulas, prefix isolation, paired coefficient scaling, the evaluation batch limit, and exact continuation from an off-schedule deadline save.
- The Kaggle launcher ran locally in two fresh processes with the paper-size model, batch 2 and a cap of 850 MiB on the PyTorch allocator. The second process imported the first run's checkpoint, started at zero-indexed step 2, and wrote its own `state.pt`, `config.yaml`, and `train.log`. The source checkpoint's SHA-256 was unchanged.
- A separate CUDA test used an intentionally short wall-clock budget. The launcher saved at the step-2 boundary and exited successfully. A fresh process restored that checkpoint, advanced one update, and reproduced the expected loss. The source checkpoint's SHA-256 was unchanged.

The **11-point CPU smoke** used seeds 42 and 123, four functions per seed, four prompts per function and batches of two prompts. All five methods returned finite MSE at all six scales. Its results verify pipeline execution only.

## Kernel convention gap

The reviewer ran the checkpoint evaluator with the full Appendix C sample counts and its documented kernel conventions. The resulting KRR MSEs differ from the published Table 1 rows, as recorded in H2 of `paper_debate/reviews/icl_review.md`. Appendix C specifies ridge 0.001 and an RBF bandwidth computed from a training-input grid. The exact grid draw and polynomial kernel convention are unspecified. This implementation uses 4,096 uniform points at seed 0 (bandwidth 0.576064) and polynomial kernel `1 + x*x'`. This is a documented convention gap and the published KRR rows remain unreproduced. [Paper Table 1 and Appendix C](https://arxiv.org/html/2502.03503v4#A3)

| σ | KRR polynomial, local / paper | KRR RBF, local / paper | NW RBF, local / paper |
| ---: | ---: | ---: | ---: |
| 1 | 0.000176 / 0.000022 | 0.00514 / 0.002 | 0.0287 / 0.023 |
| 10 | 0.0176 / 0.0023 | 0.514 / 0.23 | 2.87 / 2.75 |

The proposed falsification threshold stays at **transformer MSE below about 0.5 at σ = 10**, anchored to the paper's KRR-RBF MSE of **0.23**. The local RBF result of 0.514 leaves that threshold in place. Check the near-zero σ = 1 result separately. The paper reports transformer MSEs of 0.000009, 4.29 and 27.06 at σ = 1, 5 and 10. [Paper Table 1](https://arxiv.org/html/2502.03503v4#A3)

## Throughput and T4 budget

Measured on the RTX 3050 Laptop GPU with CUDA PyTorch 2.7.1 and Transformers 4.53.3, using the 12-layer, eight-head, 256-wide model in FP32, 41 points, batch 16 and 10 warm-up updates. Timed 50 updates per arm. Checkpointing and W&B logging were disabled for timing. At batch 32, both jobs hit the 1,150 MiB PyTorch allocator cap and were stopped. Reserved memory below refers to the PyTorch allocator and excludes CUDA context and other process memory.

| Training distribution | Timed seconds | Updates/s | Peak allocated / reserved |
| --- | ---: | ---: | ---: |
| Released Gaussian | 8.548 | 5.849 | 638.7 / 738.0 MiB |
| Paper uniform | 8.651 | 5.780 | 638.7 / 738.0 MiB |

The reviewer measured about five updates/s at batches 4, 8 and 16 on the laptop and found that CUDA launch overhead dominated. The original 95 h extrapolation assumed fixed prompts/s as batch size increased, so we withdrew it. The reviewer estimates **10–17 T4 GPU hours per arm** from approximately 1.5e17 training FLOPs, a T4 FP32 peak of 8.1 TFLOP/s, assumed compute utilization of 40–60%, and an allowance for kernel launches. This is a planning estimate. Measure batch 64 at 41 points on the actual T4 before budgeting either full run.

## Reproduction choices and checkpoint 2

- The released `bigaussian` config keeps its coincident standard-normal components and 500,001 updates. The opt-in paper config uses U(−1, 1) for inputs and coefficients and 500,000 updates. Both use the authors' architecture, Adam, learning rate 1e−4, batch 64 and the 11-to-41 point curriculum. The modern dependency stack can select different attention kernels from the original stack.
- The evaluator reuses a base draw across σ and reports the population standard deviation across seeds. Its full default uses all five paper seeds, 100 functions per seed, 64 prompts per function and 41 points per prompt. [Paper Appendix C](https://arxiv.org/html/2502.03503v4#A3)
- Resume is exact for the tested seeded CUDA run. Legacy checkpoints lack the RNG state needed for exact replay. Checkpoint 1 used native Windows, so the Kaggle environment and full runs remain unverified.
- At checkpoint 2, measure each arm with `python kaggle/run_train.py <uniform|gaussian> --benchmark`. The probe runs 60 FP32 updates at batch 64 and 41 points, discards the first 10 for timing, and prints updates/s and projected hours. Prioritize the uniform run. On two T4s, the Gaussian comparison can run concurrently on GPU 1 while uniform runs on GPU 0. The launcher defaults to an 11-hour session budget and saves at an update boundary. Follow the [Kaggle handoff procedure](../readme_ckpt1.md#checkpoint-2-handoff), then use full evaluator defaults on each completed checkpoint.
