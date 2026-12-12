# ICL checkpoint 1

Goal: prepare and smoke-test the degree-1 polynomial reproduction of arXiv 2502.03503v4 on the RTX 3050, with separate paper-uniform and release-Gaussian training configurations. Keep the original Gaussian training and evaluation paths as defaults.

Constraints: local lane repo only, no uploads, no long training, no subagents. Keep each GPU job below approximately 1.5 GB VRAM and 10 minutes. Check in at each implementation boundary and wait for explicit approval before the next part.

- [x] Read the common and ICL briefs, the full ICL claim card, the debate decision, and the paper sections covering Table 1 and Appendix C. Inspect the released entry points and verify the installed GPU and `uv`.
- [x] **Part 1 — Restore the released training entry point.** In `src/schema.py`, replace Quinine with `argparse` and `yaml.safe_load`, retaining `--config`, `--test_run`, nested relative inheritance and defaults. Test merge precedence and exported YAML round-tripping with the `src/eval.py` run reader. Supply offline W&B defaults for the missing `src/conf/wandb.yaml`. In `src/train.py`, use the new parser and keep the released polynomial config on `bigaussian`. Add `.venv/` to `.gitignore` and record the tested dependency versions. Create the CUDA `.venv` and execute a bounded legacy-config training smoke run with finite loss. Verify resolved values against the released YAML before running training.
- [x] **Part 2 — Paper training distribution.** Select the existing `uniform` input sampler and coefficient mode with explicit [−1, 1] bounds in `src/conf/polynomial_regression_paper.yaml`. Check bounds, seeded repeatability, truncation, coefficient shape, and finite training loss. Keep the 12-layer, eight-head, 256-wide model, batch 64, Adam at 1e-4, and 11-to-41 point curriculum. Use 500,000 steps for the paper config and preserve 500,001 in the released config.
- [x] **Part 3 — Table 1 evaluation.** Add an opt-in evaluator alongside `src/eval.py` that loads a run and gives the transformer, least squares, RBF KRR, polynomial KRR and RBF Nadaraya–Watson the same fixed prompts. For each query after the first two positions, fit the baseline only on previous context points. Use the six Table 1 scales, the five Appendix C seeds, 100 functions per seed, 64 prompts per function, and 41 points per prompt. Expose smaller smoke counts. Use fixed RBF bandwidth from a uniform training grid and ridge 1e-3. Document the fixed grid and polynomial-kernel choices where Appendix C leaves details open. Verify exact least-squares predictions on a known line, coefficient scaling, sample counts, and finite per-seed MSE outputs.
- [x] **Part 4 — Resume and Kaggle runner.** In `src/train.py`, fix the checkpoint step boundary so a resume executes the next unfinished update. Preserve optimizer, curriculum position and relevant RNG state. Keep legacy checkpoints readable, save atomically, and verify interrupted and uninterrupted runs agree when resumed with the same configuration. Add `kaggle/run_train.py` for two explicit run identities with checkpoints and logs in `/kaggle/working`; allow a checkpoint path from a previous session and reject incompatible run configurations. Check CLI and launch wiring locally.
- [x] **Part 5 — Smoke and timing.** Run a few hundred tiny steps on the 3050, resume, and run all evaluation baselines. Time both distributions on the paper-size model after warm-up at a batch and context size that fit the per-lane memory cap. Record measured steps/s, peak CUDA memory, extrapolation assumptions and estimated T4 hours per distribution. Validate the report, trace and WHAT/WHERE/HOW readme against the actual runs.
- [x] Commit the checkpoint 1 implementation locally on `main`. The moderator acknowledged receipt of the result via the conversation and asked to review the follow-up on screen.

## Review conditions

- [x] M1. Pass a launcher wall-clock deadline to the trainer. Test a deadline between completed updates, a readable atomic checkpoint, and exact continuation. Route each arm to a separate GPU using `CUDA_VISIBLE_DEVICES` and document how to attach a stopped session's outputs as a Kaggle dataset.
- [x] H1. Add the launcher `--benchmark` mode for 60 FP32 updates at batch 64 and 41 points. Keep logging separate from training. Test the dispatch and projection and replace the batch-16 extrapolation with the reviewer's 10–17 T4-hour estimate.
- [x] H2. Document the full-protocol kernel convention gap and keep the claim's falsification bar anchored to the paper's 0.23 KRR-RBF result. Label reduced evaluation evidence as smoke only.
- [x] Verify the follow-up diff and released-path smoke before committing.

## Review

The released config trained on CUDA. The uniform run resumed to a checkpoint with exactly the same parameters and Adam state as an uninterrupted run. The Table 1 smoke covered all scales and estimators. The Kaggle launcher stopped at its deadline and restored the saved checkpoint in a fresh local process. Checkpoint 2 still requires the batch-64 T4 measurement and the Kaggle dataset handoff.

## Checkpoint 2 bundle handoff

- [x] Add shared Kaggle entry code and separate benchmark and training entry points. Wire two GPUs, benchmark JSON, and prior-output discovery without changing the direct training defaults.
- [x] Exercise standalone entries with fake Kaggle mounts and run a bounded local training smoke. Check exact upload metadata and exclude repo state and outputs.
- [x] Verify the staged code dataset and two kernel folders in the requested handoff directory. Prepare the entry scripts for a local commit.

Both copied entries passed with fake T4 devices. The benchmark used an expanded code dataset, and training used a nested zipped code dataset and separate expanded and zipped checkpoints. A real local CUDA step produced the Gaussian checkpoint, and importing a completed uniform checkpoint populated all three files in the requested arm directory. The actual dual-T4 run remains with the moderator.

## Checkpoint 4 local builds

- [x] Read the lane briefs, inspect the example Spaces, and locate the committed results and training logs.
- [x] Package the standalone reproduction Space, verify its provenance, and launch and time its CPU quick mode. Report this part and await approval.
- [x] Build and launch the standalone explainer after approval. Check every scale and both arms against their source JSON.
- [x] Write the checkpoint report and readme and verify the artifacts for the local commit and moderator handoff.

The approved follow-up uses NumPy FP32 for CPU inference and the original PyTorch forward pass for full evaluation. The final two-function, two-prompt quick draw passed the stricter timing limit. Both apps' launch and CPU timings are in `notes/ckpt4_report.md`. The independent reports and corrections are included in each standalone folder.
