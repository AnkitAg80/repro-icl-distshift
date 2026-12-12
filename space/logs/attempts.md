# Run history

- Kaggle queue stalls and quota exhaustion interrupted access to training sessions. These are operational events recorded in the lane brief. No training-output logs are available for jobs that never began.
- The first two successful training sessions stopped at their wall-clock budgets and saved resume checkpoints. Their complete per-arm and Kaggle session logs are under `s1/` and `s2/`.
- The final session resumed both arms through their configured update counts. Its per-arm and Kaggle session logs are under `s3/`.
- `bench/` contains the dual-T4 timing probe. `table1/` contains the checkpoint audit, convergence check, and local evaluation logs.
- The first local CPU quick draw, with 10 functions and 8 prompts per function, took 116.52 seconds end to end. The smaller PyTorch run in `cpu-quick-initial.log` narrowly met the original limit. The final app uses the NumPy FP32 forward pass and the smaller draw recorded in `data/quick.json`. See `cpu-app.log` for the final CLI and button checks.
