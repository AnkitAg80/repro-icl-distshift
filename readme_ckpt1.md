# ICL checkpoint 1

The two configurations compare the paper's training distribution with the authors' released one. Both use the authors' GPT-2 model and the degree-one polynomial task.

| What changed | Where | How it helps |
| --- | --- | --- |
| Safe YAML loading with relative inheritance | `src/schema.py`, `src/train.py` | The upstream `--config` command works without Quinine. Missing repository-local W&B settings use offline defaults. |
| Selectable paper-uniform training | `src/conf/polynomial_regression_paper.yaml` | Existing uniform samplers draw both inputs and coefficients from U(−1, 1), while the released config still selects `bigaussian`. |
| Paired Table 1 evaluation | `src/eval_table1.py` | Transformer, least squares, polynomial and RBF kernel ridge, and RBF Nadaraya–Watson use identical prefixes and the same six coefficient scales. Small batches keep the evaluator usable on a shared laptop. |
| Checkpoint continuation and timing | `src/train.py` | The next optimizer update starts after the saved step. Current checkpoints include random-number-generator state and are replaced atomically. `--test-run --benchmark-warmup` enables bounded timing. |
| Kaggle launcher | `kaggle/run_train.py` | Each training arm has a stable directory with checkpoints and appended logs. `--resume-from` can read a checkpoint restored from a prior session. |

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

After checkpoint 2 is authorized, use the Kaggle runtime's CUDA-enabled PyTorch and install the rest of the dependencies with `pip install -r requirements-ckpt1.txt`. Use one process per run directory. The uniform config runs 500,000 optimizer updates. The released Gaussian config retains its 500,001 updates.

```bash
python kaggle/run_train.py uniform
python kaggle/run_train.py gaussian
python src/eval_table1.py /kaggle/working/icl-uniform-seed42 --device cuda --output /kaggle/working/icl-uniform-table1.json
python src/eval_table1.py /kaggle/working/icl-gaussian-seed42 --device cuda --output /kaggle/working/icl-gaussian-table1.json
```

Keep a copy of each run's `state.pt` and `config.yaml` across sessions. If the checkpoint is mounted read-only in a new session, rerun the matching training arm with `--resume-from /kaggle/input/<checkpoint-folder>/<run-directory>` to write new checkpoints under `/kaggle/working`. The same command resumes from the destination once that directory has its own checkpoint. Follow the same batch size, seed and distribution when continuing a run.

See [the checkpoint report](notes/ckpt1_report.md) for measured results and deviations and [the log](notes/ckpt1_log.md) for commands and failures.
