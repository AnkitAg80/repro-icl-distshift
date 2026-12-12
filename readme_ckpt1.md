# ICL checkpoint 1

The two configurations compare the paper's training distribution with the authors' released one. Both use the authors' GPT-2 model and the degree-one polynomial task.

| What changed | Where | How it helps |
| --- | --- | --- |
| Safe YAML loading with relative inheritance | `src/schema.py`, `src/train.py` | The upstream `--config` command works without Quinine. Missing repository-local W&B settings use offline defaults. |
| Selectable paper-uniform training | `src/conf/polynomial_regression_paper.yaml` | Existing uniform samplers draw both inputs and coefficients from U(−1, 1), while the released config still selects `bigaussian`. |
| Paired Table 1 evaluation | `src/eval_table1.py` | Transformer, least squares, polynomial and RBF kernel ridge, and RBF Nadaraya–Watson use identical prefixes and the same six coefficient scales. Small batches keep the evaluator usable on a shared laptop. |
| Checkpoint continuation and timing | `src/train.py` | The next optimizer update starts after the saved step. Checkpoints record random-number-generator state and are replaced atomically, including at the launcher deadline. The benchmark reports throughput and projected full-run hours. |
| Kaggle launcher | `kaggle/run_train.py` | Each training arm has a stable directory with checkpoints and appended logs. `--max-hours` sets the session budget, `--gpu` selects the child's physical GPU, and `--resume-from` imports a previous session's checkpoint. |

## Local setup and smoke commands

From the repository root, use Python 3.11. In PowerShell, `python` below refers to `.venv\Scripts\python.exe` after activation.

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -r requirements-ckpt1.txt
.venv\Scripts\Activate.ps1
python src/test_ckpt1.py
python src/train.py --config src/conf/polynomial_regression.yaml --test-run --steps 3 --batch-size 2 --cuda-memory-mib 1150
python src/train.py --config src/conf/ckpt1_smoke.yaml --run-dir .ckpt1/smoke --steps 120 --seed 42 --skip-eval --no-wandb --cuda-memory-mib 1150
python src/train.py --config src/conf/ckpt1_smoke.yaml --run-dir .ckpt1/smoke --steps 200 --seed 42 --skip-eval --no-wandb --cuda-memory-mib 1150
python src/eval_table1.py .ckpt1/smoke --functions 4 --prompts 4 --points 11 --seeds 42 123 --batch-size 2 --output .ckpt1/smoke/table1.json
```

## Checkpoint 2 handoff

After checkpoint 2 is authorized, use the Kaggle runtime's CUDA-enabled PyTorch and install the rest of the dependencies with `pip install -r requirements-ckpt1.txt`. Measure the uniform and Gaussian arms sequentially on the T4 before deciding the training budget. Each command runs 60 FP32 updates at batch 64 and 41 points, uses the final 50 for timing, and writes `benchmark.log`.

```bash
python kaggle/run_train.py uniform --gpu 0 --benchmark
python kaggle/run_train.py gaussian --gpu 0 --benchmark
```

Prioritize the uniform arm on a single GPU. On a two-T4 runtime, launch the two arms in distinct processes and wait for both before exporting the notebook outputs. `--gpu` sets `CUDA_VISIBLE_DEVICES` in the child. Use one process per run directory. The launcher defaults to 11 hours from launch and checks the budget between optimizer updates. Allow time for the final atomic checkpoint to finish writing.

```bash
python kaggle/run_train.py uniform --gpu 0 --max-hours 11 &
uniform_pid=$!
python kaggle/run_train.py gaussian --gpu 1 --max-hours 11 &
gaussian_pid=$!
status=0
wait "$uniform_pid" || status=1
wait "$gaussian_pid" || status=1
test "$status" -eq 0
```

1. Let each run finish or reach its budget and report that `state.pt` was saved. Save a Kaggle notebook version that contains the resulting `/kaggle/working/icl-<distribution>-seed42/` outputs, and confirm that the version has `state.pt`, `config.yaml`, and `train.log`.
2. Create or version a Kaggle dataset from those outputs. Preserve each run directory with its `state.pt` and `config.yaml` together. Include `train.log` if you want the earlier session's log available for inspection.
3. Attach that dataset as input to the next Kaggle session. From the path where Kaggle mounts it, pass the run directory to `--resume-from`. Keep the same distribution, seed, and batch size. The new session writes to `/kaggle/working`. If that destination already has a checkpoint, the launcher continues from it.

```bash
python kaggle/run_train.py uniform --gpu 0 --max-hours 11 \
  --resume-from /kaggle/input/icl-checkpoints/icl-uniform-seed42
```

The uniform arm finishes at 500,000 updates and the Gaussian comparison at 500,001. After each arm finishes, run the full evaluation on its final checkpoint.

```bash
python src/eval_table1.py /kaggle/working/icl-uniform-seed42 --device cuda --output /kaggle/working/icl-uniform-table1.json
python src/eval_table1.py /kaggle/working/icl-gaussian-seed42 --device cuda --output /kaggle/working/icl-gaussian-table1.json
```

See [the checkpoint report](notes/ckpt1_report.md) for measured results and deviations and [the log](notes/ckpt1_log.md) for commands and failures.

## Checkpoint 2 upload bundles

`KAGGLE_USERNAME=<your-kaggle-username> python kaggle/build_bundles.py <new-directory>` prepares `code/`, `bench/`, and `train/`. Upload `code/` as the `<your-kaggle-username>/icl-code` dataset first. The included flat `icl-code.zip` preserves the source tree when the Kaggle CLI uses its default directory handling. Upload `bench/` as `<your-kaggle-username>/icl-t4-bench` and use the resulting `bench.json` for scheduling. Upload `train/` as `<your-kaggle-username>/icl-train` for the 11-hour training session.

The kernel entries start both arms concurrently on the two T4s. They accept the code dataset as an expanded tree or as the uploaded zip. To continue training, attach the saved outputs as an additional dataset source. Keep `state.pt` and `config.yaml` together under `uniform/` or `gaussian/`, or in `uniform.zip` and `gaussian.zip`. Each arm resumes independently and writes under the matching `/kaggle/working/<arm>/` directory. Attach one prior checkpoint per arm.
