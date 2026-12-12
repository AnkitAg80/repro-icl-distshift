# ICL checkpoint 4 build report

## Deliverables

- [Reproduction Space](../space/README.md) packages both final model-only checkpoints, all four full evaluation JSONs, the preregistration, the three resumed training sessions, and the independent reports. The launcher runs the bounded CPU check or prints the full training and evaluation commands. An explicit execution flag enables the full CUDA workflow.
- [Best Explainer entry](../build/README.md) uses the same evidence. The slider steps through the paper's evaluated scales, the arm toggle changes the stored result rows, and the chart shows error by query position. The live plot compares the uniform Transformer, least squares, and the true line on a single deterministic prompt. Both folders have their own dependencies and assets.

## Verification corrections

The [checkpoint 3 report](ckpt3_report.md) and both apps use the independently confirmed qualitative-cliff verdict. The [checkpoint log](table1/checkpoints.log) identifies plain Adam with its correct step counters. The public text uses the published KRR-RBF anchor, distinguishes KRR from NW, explains the remaining slice gap, and labels the Gaussian result as a directional comparison. Both READMEs list the training and evaluation differences and link all three reviewers. The verdict and paper comparisons are rendered from the packaged evidence by [the vendoring script](../space/vendor.py).

## Local CPU checks

The Space quick run keeps the original context length and all evaluated scales and methods. It uses one seed, two functions, and two prompts per function. Its NumPy FP32 forward pass reads the final model-only safetensors and shares the scoring routine with the full evaluator. On the parity test, the maximum absolute difference from PyTorch was `2.51e-6` across all scales. Editing labels at or beyond the scored query left that query unchanged. The six existing checkpoint regression tests passed. [Parity log](../space/logs/cpu-parity.log)

| Check | Local wall time | Evidence |
| --- | --- | --- |
| Space cold quick CLI | 8.26 s | [CLI and app log](../space/logs/cpu-app.log) |
| Space quick button | 10.99 s | [CLI and app log](../space/logs/cpu-app.log) |
| Explainer first live request | 1.68 s | [Explainer log](../build/local-smoke.log) |

The first queued explainer request exceeded the live budget. The final app loads the checkpoint during server startup and serves the fixed-size live callback directly. [Initial queued check](../build/local-smoke-initial.log)

The tests ran Gradio 6.33.0 on localhost with CUDA disabled. Both front pages were checked by HTTP, and the test harness shut the servers down after measuring their endpoints. These timings describe the local Windows machine. A hosted CPU Space was outside the scope of this build.
