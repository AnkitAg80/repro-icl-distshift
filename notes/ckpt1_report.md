# ICL checkpoint 1 report

## Smoke tests

- The released Gaussian config ran three CUDA updates with the 12-layer, eight-head, 256-wide GPT-2 at batch 2 and 41 points. Final training loss was **1.140219**.
- The uniform smoke used a two-layer, two-head, 32-wide GPT-2, batch 8 and a 5-to-11 point curriculum. With seed 42, training stopped after 120 updates at loss **0.357371**. It resumed at zero-indexed step 120 and ended at loss **0.239007** after 200 updates. Model parameters and optimizer state matched a seeded uninterrupted 200-update run exactly.
- Three regression tests covered the released and paper configs, seeded sampling, baseline formulas, prefix isolation, paired coefficient scaling and the evaluation batch limit.
- The Kaggle launcher ran locally in two fresh processes with the paper-size model, batch 2 and a cap of 850 MiB on the PyTorch allocator. The second process imported the first run's checkpoint, started at zero-indexed step 2, and wrote its own `state.pt`, `config.yaml`, and `train.log`. The source checkpoint's SHA-256 was unchanged.

The CPU Table 1 smoke scored the uniform checkpoint on seeds 42 and 123, with four functions per seed, four prompts per function, 11 points and batches of two prompts. Each row averages 288 scored queries. The small run exercises the pipeline. The paper's transformer MSEs at σ = 1, 5 and 10 were 0.000009, 4.29 and 27.06 with the full model and evaluation protocol. [Paper Table 1 and Appendix C](https://arxiv.org/html/2502.03503v4#A3)

| Coefficient scale | Transformer | Least squares | KRR polynomial | KRR RBF | NW RBF |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.32882 | 1.27e−31 | 0.000958 | 0.01913 | 0.05991 |
| 2 | 1.44795 | 5.08e−31 | 0.003830 | 0.07652 | 0.23964 |
| 3 | 3.60369 | 1.14e−30 | 0.008619 | 0.17218 | 0.53919 |
| 5 | 11.16674 | 3.18e−30 | 0.023940 | 0.47827 | 1.49776 |
| 7 | 23.08481 | 6.23e−30 | 0.046923 | 0.93741 | 2.93561 |
| 10 | 49.13188 | 1.27e−29 | 0.095762 | 1.91309 | 5.99104 |

## Throughput and T4 budget

Measured on the RTX 3050 Laptop GPU with CUDA PyTorch 2.7.1 and Transformers 4.53.3, using the 12-layer, eight-head, 256-wide model in FP32, 41 points, batch 16 and 10 warm-up updates. Timed 50 updates per arm. Checkpointing and W&B logging were disabled for timing. At batch 32, both jobs hit the 1,150 MiB PyTorch allocator cap and were stopped. Reserved memory below refers to the PyTorch allocator and excludes CUDA context and other process memory.

| Training distribution | Timed seconds | Updates/s | Prompts/s | Peak allocated / reserved | Provisional T4 hours at batch 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released Gaussian | 8.548 | 5.849 | 93.58 | 638.7 / 738.0 MiB | 95 h at matched throughput, 76–127 h across the scenarios below |
| Paper uniform | 8.651 | 5.780 | 92.48 | 638.7 / 738.0 MiB | 96 h at matched throughput, 77–128 h across the scenarios below |

The projection preserves measured prompts per second when scaling from batch 16 to 64, then divides the required updates by the projected update rate. The center uses equal effective throughput on the T4 and RTX 3050. The range uses explicit T4 prompt-throughput scenarios of 0.75× and 1.25× the measured laptop rate. These are budget scenarios. The T4 can have different kernel selection, batch efficiency, and thermal behavior. The short starting curriculum may be faster and checkpoint I/O adds time. The paper reports about four hours on an A100 80 GB card. Neither that result nor the earlier 8–15 T4-hour planning figure has been measured on this stack. [Paper Appendix C](https://arxiv.org/html/2502.03503v4#A3)

## Reproduction choices and checkpoint 2

- The released `bigaussian` config keeps its coincident standard-normal components and 500,001 updates. The opt-in paper config uses U(−1, 1) for inputs and coefficients and 500,000 updates. Both use the authors' architecture, Adam, learning rate 1e−4, batch 64 and the 11-to-41 point curriculum. The modern dependency stack can select different attention kernels from the original stack.
- Appendix C specifies ridge 0.001 and a fixed grid for RBF bandwidth. The evaluator fixes its own 4,096 uniform input points at seed 0, giving bandwidth 0.576064, and uses the degree-one kernel `1 + x*x'`. The paper leaves the exact grid draw and polynomial kernel convention open. The evaluator reuses a base draw across σ and reports the population standard deviation across seeds. Its full default uses all five paper seeds, 100 functions per seed, 64 prompts per function and 41 points per prompt. [Paper Appendix C](https://arxiv.org/html/2502.03503v4#A3)
- Resume is exact for the tested seeded CUDA run. Legacy checkpoints lack the RNG state needed for exact replay. Checkpoint 1 used native Windows, so the Kaggle environment and full runs remain unverified.
- At checkpoint 2, first time batch 64 at 41 points on the actual T4 using `src/train.py --config <config-path> --test-run --steps 60 --benchmark-warmup 10` with `src/conf/polynomial_regression_paper.yaml` and `src/conf/polynomial_regression.yaml`. If the measured budget is viable, launch the uniform arm with `kaggle/run_train.py uniform`, then the Gaussian comparison with `kaggle/run_train.py gaussian`. Keep copies of `state.pt` and `config.yaml` between sessions. Run `src/eval_table1.py` on each completed checkpoint with full evaluation defaults.
