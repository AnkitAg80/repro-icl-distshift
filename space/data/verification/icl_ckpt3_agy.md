# Independent Adversarial Verification: ICL (`arXiv:2502.03503v4`) Checkpoint 3

- **Checker:** `antigravity` (read-only audit; CPU-only recomputation from raw JSONs, training logs, and checkpoints; zero GPU usage; no edits outside this file).
- **Evidence audited:** `C:\Users\ankit\Downloads\neurips\icl.pdf` (pp. 1–32, full text + Appendices A–O), `repos/icl/notes/preregistration.md` (`b6cb870`), `repos/icl/notes/ckpt3_report.md` (`0fccbfd`), `paper_debate/verify/{icl_paper_agy,icl_prereg_grok}.md`, `repos/icl/src/{eval_table1,train,models,tasks,samplers,curriculum,eval}.py`, `kaggle_out/icl_train_s{1,2,3}/{uniform,gaussian}/{config.yaml,train.log,state.pt}`, `kaggle_out/icl_train_s3/gaussian/model_500000.pt`, `kaggle_out/icl_train_s{1,2,3}/icl-train*.log`, and `repos/icl/notes/table1/{uniform,gaussian}-{paired,unpaired}.{json,log}` plus `{checkpoints,training-loss}.log`.

## Summary Verdict Table

| Claim | Verdict | Key Finding |
|---|---|---|
| **C1. Like-for-like protocol** | **CONFIRMED** | Uniform arm matches Appendix C across architecture, distributions, optimizer, curriculum, steps, and evaluation counts/σ-scaling; 8 documented minor/stack/convention differences listed below (plus an `AdamW` misnomer in `ckpt3_report.md:9` / `checkpoints.log:1,4` flagged under C2). |
| **C2. Training completed across 3 sessions** | **WORDING-FIX** | Training continuity, zero lost/repeated steps (`0→231,036→455,079→500,000`), exact final checkpoint hashes, and Bayes-floor loss plateau (`~0.01457`) are **CONFIRMED** directly from S1/S2/S3 `state.pt` and `train.log`. **Fix required:** `ckpt3_report.md:9` and `checkpoints.log:1,4` call the optimizer `"AdamW"`, whereas `src/train.py:71` and `state.pt` confirm standard `torch.optim.Adam` (`weight_decay=0`, `decoupled_weight_decay=False`). |
| **C3. Report numbers match JSON** | **CONFIRMED** | All 180+ reported numbers (MSE/NMSE means, `ddof=0` stds, sensitivity tables, position-2 shares `95.3% / 43.7% / 9.6%`, `[3:]` baselines, ratios `3.9×`, `4.5% lower`, `50×`, `118×`, and cross-arm/σ=1 identities) match independent CPU recomputation from `per_seed` and `per_position_mse` (`max |recomp - json.summary| = 0.0`). |
| **C4. Paper numbers quoted correctly** | **CONFIRMED** | All 24 Table 1 cells (`icl.pdf` p. 4), all 6 Table 4 NMSE cells (`icl.pdf` p. 15), and paper anchor thresholds (`0.57`, `0.74`) match the rendered PDF verbatim. |
| **C5. Verdict follows preregistration** | **CONFIRMED** | `b6cb870` predated S3 completion by ~5 h and evaluation by ~6.4 h. Mechanical check (Falsified → Reproduced → Partial) yields **Reproduced** on primary `[2:]` and all 3 sensitivity modes; `3.53e-5` vs. `9e-6` (`3.9×`, dropping to `1.40e-5` = `1.56×` under `[3:]`) still represents 99.992% variance explained (`NMSE = 8.33e-5`) and a 732,000× MSE jump to `25.85`. |
| **C6. Baseline gap** | **CONFIRMED** | Report's explanation (position-2 sensitivity + unspecified App. C kernel/ridge/grid details) is accurate and does not affect the Transformer verdict. Minor completeness additions: `[3:]` actually *overshoots* KRR-Poly 2.7× *below* Table 1 (`0.000852` vs `0.0023`) while leaving KRR-RBF 29% above (`0.2968` vs `0.230`), and App. C p. 14 prose vs. Eq. (7) has a minor `[2:]`/`[3:]` ambiguity. |
| **C7. Bigaussian arm framing** | **WORDING-FIX** | "Extra run, not a paper claim" is right, and shifting *both* input and coefficient training distributions matches Table 7's design (`icl.pdf` p. 19). However, calling `σ=10 MSE = 0.51` simply *"consistent with Table 7"* is too loose: despite smaller variance (`std=1` vs. `2.89`/`5.77`), $\mathcal{N}(0,1)$ avoids Table 7's `1,100×–14,400×` $\sigma=1$ degradation (`3.52e-5` vs. `0.01`/`0.13`) while beating $\mathcal{U}(-5,5)$ (`1.61`) and matching $\mathcal{U}(-10,10)$ (`0.49`) at $\sigma=10$. Accurate wording proposed below. |
| **C8. GPU re-run (seed 42)** | **NOT RUN (OUT OF SCOPE)** | Reserved for `lj-claude` only per `VERIFY_ICL.md:8,29`; GPU was not touched. |

---

## Detailed Verification

### C1. Like-for-like protocol — **CONFIRMED**

Checked `kaggle_out/icl_train_s{1,2,3}/uniform/config.yaml` (all three identical), `repos/icl/src/{models,tasks,samplers,curriculum,train,eval_table1}.py`, `repos/icl/notes/table1/uniform-{paired,unpaired}.json`, and `icl.pdf` (Sec. 2.1 p. 2, Sec. 3 pp. 3–4, Sec. 4.1–4.2 pp. 6–7, App. C pp. 14–15).

- **Verified matches:**
  - **Architecture:** `GPT2Model` (`src/models.py:84–131`), 12 layers, 8 heads, `n_embd=256`, `n_positions=2*256=512`, dropout `0.0` (`resid/embd/attn_pdrop=0.0`), pre-norm blocks + final LayerNorm `ln_f`, shared linear scalar encoder `_read_in=nn.Linear(1, 256)`, linear scalar readout `_read_out=nn.Linear(256, 1)`, interleaved `[x_0, y_0, ...]`, causal prediction on even tokens `[:, ::2, 0]`. Matches App. C p. 14 and upstream `9622f5b` identically.
  - **Training distribution & task:** `data: uniform` (`lower=-1.0, upper=1.0`), `task: polynomial_regression` (`distribution=uniform, lower=-1.0, upper=1.0`, `polynomial_degree: start=1, end=1`), noiseless degree-1 monomial $c_0 x + c_1$. Matches Sec. 2.1 p. 2 and Table 1 p. 4.
  - **Optimization & curriculum:** `torch.optim.Adam(lr=1e-4)` (`weight_decay=0`, `betas=(0.9, 0.999)`, `eps=1e-8`, constant LR), batch size 64, 500,000 steps, fresh prompts every step, prompt length curriculum `11 → 41` (+2 every 2,000 steps, reaching 41 at step 30,000). Matches App. C p. 14.
  - **Evaluation counts & $\sigma$ scaling:** `100` functions × `64` prompts × `41` points × seeds `{42, 123, 456, 789, 1011}`, scoring `39` positions `[2:]` ($k=3\dots 41$, Eq. 7 p. 14).
  - **What $\sigma$ scales in the paper:** Sec. 3 p. 3 (*"At test time, we expand the coefficient distribution to $\mathcal{U}(-\sigma, \sigma)$ while keeping the input distribution fixed"*), Table 1 caption p. 4 (*"Test inputs are sampled from $\mathcal{U}(-1, 1)$ and coefficients from $\mathcal{U}(-\sigma, \sigma)$"*), and Sec. 4.2 p. 7 (*"we multiply all context labels and the target by a factor $\alpha$. For polynomial regression, this is equivalent to scaling all coefficients by $\alpha$"*). `src/eval_table1.py:84–101` fixes $x \sim \mathcal{U}(-1,1)$ and multiplies both in-context labels and target labels by $\sigma$ (`scaled_labels = sigma * labels`), mathematically identical to scaling coefficients to $\mathcal{U}(-\sigma, \sigma)$.

- **Complete list of differences (paper vs. our uniform arm):**
  1. **Optimizer misnomer in report/log (documentation only):** `ckpt3_report.md:9` and `checkpoints.log:1,4` write `"AdamW"`, whereas training actually used `torch.optim.Adam` (see C2). The code matches the paper; the prose is wrong.
  2. **Paired vs. unpaired draws across $\sigma$:** Primary eval reuses base `(slope, intercept, xs)` across $\sigma$ (lower variance; matches App. E.1 p. 16), whereas Table 1's linear smoothers fluctuate 20–30% in $\text{MSE}/\sigma^2$ across $\sigma$ (proving unpaired draws across $\sigma$ in Table 1, like upstream `test_over_xandy.py:83–87`). Both paired and unpaired are reported (`uniform-unpaired.json` gives `26.921` at $\sigma=10$, within 0.5% of `27.06`).
  3. **Fresh inputs per function vs. possible fixed input grid:** `eval_table1.py:85` draws fresh `(64, 41)` inputs per function (matching App. C p. 14 prose: *"For each function, we sample $N_b = 64$ batches"*), whereas App. C p. 15 refers to *"the fixed input grid sampled under the training distribution"* and upstream `test_over_xandy.py:55–64` reused one `(64, 40)` grid across all 100 functions.
  4. **Scoring slice (`[2:]` vs. `[3:]`):** Primary uses Eq. (7)'s explicit 39-position `[2:]`; `[3:]` (38 positions, matching a literal reading of p. 14's prose) is reported alongside as a sensitivity.
  5. **Unspecified kernel baseline conventions:** App. C pp. 14–15 omits the polynomial kernel formula ($d, \gamma, c_0$), ridge scaling convention, and exact fixed-grid draw for $\text{std}(x)$; `eval_table1.py:20–49` fixes $k_{\text{poly}}(x,x') = 1 + xx'$, $(K+\lambda I)^{-1}y$ with $\lambda=10^{-3}$, and a 4,096-point `default_rng(0)` uniform grid ($\ell = 0.576064$).
  6. **Hardware/software stack:** Paper trained on 1× A100 80GB (`pytorch=1.11.0`, `transformers==4.17.0` in `environment.yml`, where PyTorch 1.11 enabled TF32 by default on A100). We trained on Kaggle Tesla T4 FP32 (`PyTorch 2.11.0+cu130`, `transformers==4.53.3`, SDPA default, no TF32 on Turing; `icl-train-s3.log:25,76`) and evaluated on local RTX 3050 Laptop GPU (`PyTorch 2.7.1+cu128`, `transformers==4.53.3`; `checkpoints.log:8–10`).
  7. **Training loss prose vs. upstream code:** Eq. (1) p. 2 writes $\sum_{i=1}^k$ (excluding position 0), while upstream `tasks.py:10–11` (`9622f5b`) and our code average squared error over all `n_points` positions $0\dots P-1$. Exact match to authors' code.
  8. **Std `ddof`, training seed, and scale subset:** Paper does not state `ddof` for Table 3's 5-seed std (ours uses `ddof=0`; `ddof=1` is $1.118\times$ larger) nor its training seed (ours uses `seed=42`, single model per arm). Our evaluator runs Table 1's 6 scales $\{1,2,3,5,7,10\}$ rather than Table 3–4's full $\{1,\dots,10\}$.

---

### C2. Training completed correctly across 3 resumed sessions — **WORDING-FIX**

Independently loaded all six `state.pt` files (`icl_train_s{1,2,3}/{uniform,gaussian}/state.pt`) and `icl_train_s3/gaussian/model_500000.pt` on CPU (`CUDA_VISIBLE_DEVICES=""`, `weights_only=True`) and parsed all six `train.log` files directly:

- **Uniform arm (`train_steps = 500,000`, steps `0..499,999`) — zero steps lost or repeated:**
  - **S1 (`icl_train_s1/uniform`):** `train_step=231035`, all Adam `opt_steps=[231036]`, `train.log` SHA-256 `5b562e6c80a588ff76742e2822bd30c57e832a3e357fda2c8c04ba88cc6a557a` (exact match to `training-loss.log:5`), `36,609` tqdm samples (`1..231036/500000`), ended with `Session budget reached after 231036 updates. Saved /kaggle/working/uniform/state.pt`.
  - **S2 (`icl_train_s2/uniform`):** Printed `Resuming at step 231036` (`train.py:84` sets `starting_step = train_step + 1 = 231036`; curriculum replayed `231,036` times → `n_points = 41`). `train_step=455078`, all Adam `opt_steps=[455079]`, `train.log` SHA-256 `b3fa588cd1a322756f0fef349affc53a980a8a5356ce85736a3fcef6cb8c79aa` (exact match to `training-loss.log:6`), `37,341` tqdm samples (`1..224043/268964`, where `231036 + 224043 = 455079` and `231036 + 268964 = 500000`), ended with `Session budget reached after 455079 updates`.
  - **S3 (`icl_train_s3/uniform`):** Resumed from `/kaggle/input/datasets/ankitag9818/icl-s2-state/uniform` (`icl-train-s3.log:77`), printed `Resuming at step 455079`. Ran `44,921/44,921` updates (`455079 + 44921 = 500000`), finished with `Last training loss: 0.0173093472`. `train_step=499999`, all Adam `opt_steps=[500000]`, `train.log` SHA-256 `75e2c60463b2dabb177916b2bf4ede2936b1b3b21e36547029835d9b0c08073e` (exact match to `training-loss.log:7`).
  - **Evaluated weights are the final ones:** Recomputed SHA-256 of `icl_train_s3/uniform/state.pt` = `1b84115ea29bed94153fa60ad4b7b339ecf80419ef397975df3c18928657816a` (exact match to `checkpoints.log:2`). Both `uniform-paired.log:2` and `uniform-unpaired.log:2` ran `src/eval_table1.py` on `kaggle_out/icl_train_s3/uniform` (where `src/eval.py:26` loads `state.pt`).
  - **Loss continuity & Bayes-floor convergence:** All 11 window means/medians in `training-loss.log:10–20` reproduced to 8 decimal places. Direct ±2,000-step boundary checks show zero discontinuity:
    - S1→S2 (`231,036`): `[-2k, 0]` mean `0.014579` ($n=335$) → `(0, +2k]` mean `0.014687` ($n=333$).
    - S2→S3 (`455,079`): `[-2k, 0]` mean `0.014651` ($n=335$) → `(0, +2k]` mean `0.014514` ($n=329$).
    - Analytical check: for degree-1 $ax+b$ ($a,b,x \sim \mathcal{U}(-1,1)$), irreducible Bayes MSE is $\frac{4}{9} = 0.4444$ at position 0 (0 examples) and $\approx 0.153$ at position 1 (1 example), so $(0.4444 + 0.153 + 39 \times 3.5\times 10^{-5})/41 \approx \mathbf{0.01457}$—the observed plateau (`0.01453–0.01459`) sits right on the Bayes-optimal floor.
- **Gaussian arm (`train_steps = 500,001`, steps `0..500,000`):** S1 `train_step=248092` (`opt_steps=[248093]`) → S2 `Resuming at step 248093`, `train_step=484793` (`opt_steps=[484794]`) → S3 `Resuming at step 484794`, `15,207/15,207` updates (`484794 + 15207 = 500001`), `train_step=500000`, `opt_steps=[500001]`. SHA-256 `0dee5136a0f8d8cd8f22acc49c51f7c23dff0ce3669e4a5e093e2644e1b099b4` matches `checkpoints.log:5`, and `model_500000.pt` matches `state.pt["model_state_dict"]` with `torch.equal=True` for every tensor.
- **WORDING-FIX required:** `ckpt3_report.md:9` writes *"and all AdamW counters were `500000`"* and `checkpoints.log:1,4` write *"AdamW update counters=[500000]"* / *"[500001]"*. Inspection of `src/train.py:71` (`torch.optim.Adam`) and `state.pt["optimizer_state_dict"]["param_groups"][0]` (`lr=0.0001, weight_decay=0, betas=(0.9, 0.999), eps=1e-08, decoupled_weight_decay=False`) proves the optimizer is **Adam**, not **AdamW**. Replace `"AdamW"` with `"Adam"` in `ckpt3_report.md:9` (and note the mislabel in `checkpoints.log:1,4`).

---

### C3. Report numbers match the JSON — **CONFIRMED**

Recomputed every aggregate directly from `per_seed` (5 seeds `{42, 123, 456, 789, 1011}`) and `per_position_mse` across all four JSONs (`uniform-paired.json`, `uniform-unpaired.json`, `gaussian-paired.json`, `gaussian-unpaired.json`):

- **Internal JSON consistency:** `max |recomputed_from_per_seed - json.summary| = 0.000e+00` (mean & `ddof=0` std) for all 4 metric groups (`mse`, `mse_from_3`, `nmse`, `nmse_from_3`) in all 4 JSONs, and `max |mean(per_position_mse) - per_seed| = 0.000e+00` for both `[2:]` and `[3:]`.
- **Main tables (`ckpt3_report.md:34–41, 48`):** All 30 MSE mean ± `ddof=0` std cells (60 values) and all 6 NMSE mean ± `ddof=0` std cells (12 values) match our recomputation to every printed significant figure. *(For context, `ddof=1` std at $\sigma=10$ is `1.7324` for MSE and `0.0056026` for NMSE vs. reported `ddof=0` `1.5495` and `0.0050111`.)*
- **Sensitivity tables (`ckpt3_report.md:60–65, 73–78`):** All 48 uniform sensitivity values and all 48 gaussian sensitivity values match to every printed significant figure.
- **Cross-file identities (`ckpt3_report.md:56, 69`):** Max baseline difference between `uniform` and `gaussian` JSONs = `0.000e+00` (paired and unpaired); max $\sigma=1$ Transformer difference between paired and unpaired = `0.000e+00` (uniform and gaussian).
- **Position-2 shares & `[3:]` baselines (`ckpt3_report.md:52`):**
  - Pooled position-2 share of total squared error ($\sum_s \text{MSE}_{s,2} / \sum_{s,p} \text{MSE}_{s,p}$, invariant across $\sigma$ for paired linear baselines):
    - `krr_poly`: `95.2829%` → **`95.3%`** (exact match; mean of per-seed shares `95.2623%`).
    - `krr_rbf`: `43.7474%` → **`43.7%`** (exact match; confirms pooled definition, as mean of per-seed shares is `43.7757%` → `43.8%`).
    - `nw_rbf`: `9.5775%` → **`9.6%`** (exact match; mean of per-seed shares `9.5673%`).
  - `[3:]` baseline MSE at $\sigma=10$: `krr_poly` `0.0176053 → 0.000852317` (report: `0.00085232`), `krr_rbf` `0.514100 → 0.2968047` (report: `0.29680`), `nw_rbf` `2.86980 → 2.66323` (report: `2.6632`) — all exact to 5 significant figures.
- **Ratios (`ckpt3_report.md:50`):**
  - $\sigma=1$ Transformer vs. paper: `3.53254e-5 / 9e-6 = 3.9250×` → `"about 3.9×"` (**exact**).
  - $\sigma=10$ Transformer vs. paper: `(25.8506 - 27.06) / 27.06 = -4.4693%` → `"4.5% lower"` (**exact**).
  - $\sigma=10$ local Transformer / local KRR-RBF: `25.8506 / 0.514100 = 50.283×` → `"about 50×"` (**exact**).
  - $\sigma=10$ paper Transformer / paper KRR-RBF: `27.06 / 0.230 = 117.652×` → `"about 118×"` (**exact**).

---

### C4. Paper numbers quoted correctly — **CONFIRMED**

Verified every paper number in `ckpt3_report.md` against the rendered pages of `C:\Users\ankit\Downloads\neurips\icl.pdf`:

- **Table 1 (`icl.pdf` p. 4, Sec. 3) vs. `ckpt3_report.md:33, 36, 38, 40`:**
  - Transformer: `9×10⁻⁶, 0.04, 0.62, 4.29, 10.36, 27.06` — **exact match** (`ckpt3_report.md:33`).
  - KRR (Poly): `2.2×10⁻⁵, 9.4×10⁻⁵, 2.1×10⁻⁴, 6.7×10⁻⁴, 1.1×10⁻³, 2.3×10⁻³` — **exact match** (`ckpt3_report.md:36`).
  - KRR (RBF): `0.002, 0.008, 0.022, 0.057, 0.095, 0.230` — **exact match** (`ckpt3_report.md:38`).
  - NW (RBF): `2.3×10⁻², 0.09, 0.27, 0.74, 1.14, 2.75` — **exact match** (`ckpt3_report.md:40`).
- **Table 4 (`icl.pdf` p. 15, App. D, Deg 1 NMSE) vs. `ckpt3_report.md:47`:**
  - `2.05×10⁻⁵, 0.02, 0.15, 0.37, 0.52, 0.65` at $\sigma=1, 2, 3, 5, 7, 10$ — **exact match**.
- **Paper-derived thresholds (`ckpt3_report.md:18, 21`):** `0.57` (`10 × 0.057`) and `0.74` (NW-RBF at $\sigma=5$) — **exact match**.

---

### C5. Verdict follows the pre-registration mechanically — **CONFIRMED**

- **Timestamp audit:** Commit `b6cb870` (`notes/preregistration.md`) was recorded at `2026-12-08 23:34:11 +0530` (`18:04:11 UTC`). Kaggle S3 started `2026-12-08 20:49:03 UTC` (`icl-train-s3.log:1`) and finished ~`23:01 UTC`; evaluation started `2026-12-09 00:25:50 UTC` (`uniform-paired.log:1`). The preregistration strictly predated results by >5 hours.
- **Mechanical gate evaluation (`preregistration.md:17–25`):**
  1. **Precondition (complete, converged uniform run):** `500,000` updates, plateau at Bayes floor `~0.01457` → **Pass**.
  2. **Falsified (checked first):**
     - `MSE(σ=10) < 0.5` AND `MSE(σ=5) ≤ 0.57`: `25.851` and `3.4741` → **No**.
     - Converged `MSE(σ=1) > 1e-4`: `3.5325e-5 ≤ 1e-4` → **No**.
  3. **Reproduced (checked second):**
     - `MSE(σ=1) ≤ 1e-4`: `3.5325e-5` → **Yes**.
     - `MSE(σ=5) > 0.74`: `3.4741` → **Yes**.
     - `MSE(σ=10) > 5`: `25.851` → **Yes**.
     - `NMSE` rises strictly through $\sigma=1, 5, 10$ and reaches $\ge 0.3$: `8.3322e-5 < 0.32539 < 0.60546` ($\ge 0.3$) → **Yes**.
  4. **All 3 sensitivity modes agree:** Paired `[3:]` (`1.40e-5 / 3.45 / 25.76`; NMSE `3.30e-5 → 0.323 → 0.603`), Unpaired `[2:]` (`3.53e-5 / 4.02 / 26.92`; NMSE `8.33e-5 → 0.345 → 0.611`), and Unpaired `[3:]` (`1.40e-5 / 4.00 / 26.83`; NMSE `3.30e-5 → 0.343 → 0.609`) all pass every Reproduced gate identically.
- **Is "Reproduced" fair despite $\sigma=1$ MSE being `3.9×` the paper's (`3.53e-5` vs `9e-6`)?** **Yes**, with transparent disclosure:
  1. `3.53e-5` corresponds to `NMSE = 8.33e-5` (99.992% variance explained vs. paper's `99.998%`), and MSE still jumps **732,000×** (NMSE **7,267×**) between $\sigma=1$ and $\sigma=10$.
  2. **61.3%** of our Transformer's $\sigma=1$ MSE comes from the single ill-conditioned 2-point position `i=2`; dropping position 2 (`[3:]`) reduces $\sigma=1$ MSE to **`1.4043e-5`** (only **`1.56×`** the paper's `9.0 ± 1.0 × 10⁻⁶`).
  3. The paper's own degree-1 runs vary at $\sigma=1$ across single checkpoints (e.g., `3×10⁻⁵` for large-$\gamma$ init in Table 12 p. 27; `4×10⁻⁶` to `1×10⁻⁴` across attention variants in Table 14 p. 30).
- **Proposed accurate one-sentence public verdict:**
  > *Under the preregistered paper-uniform protocol (single training seed, 500k updates, five evaluation seeds), we reproduce the paper's core Table 1 cliff-shaped OOD collapse—Transformer MSE jumps from near-zero in-distribution (`3.53e-5`, NMSE `8.33e-5`; `1.40e-5` excluding position 2) to `3.47` at $\sigma=5$ and `25.85` at $\sigma=10$ (NMSE `0.61`, within 4.5% of the paper's `27.06` / `0.65`), ~50× worse than our KRR-RBF baseline—while the exact published KRR baseline rows remain unreproduced due to unspecified kernel/indexing details in Appendix C.*

---

### C6. Baseline gap — **CONFIRMED**

- **Accuracy of report's explanation (`ckpt3_report.md:52`):** All stated numbers are verified (`95.3%`, `43.7%`, `9.6%` position-2 shares; `[3:]` at $\sigma=10$ moves KRR-Poly `0.017605 → 0.00085232`, KRR-RBF `0.51410 → 0.29680`, NW-RBF `2.8698 → 2.6632`), and Appendix C (pp. 14–15) genuinely omits the polynomial kernel formula ($d, \gamma, c_0$), ridge scaling convention, and exact fixed-grid draw for $\text{std}(x)$, while the authors' repo (`9622f5b`) contains no KRR or NW code at all.
- **Two completeness nuances worth noting (not errors in `ckpt3_report.md`, which carefully says *"isolates how much dropping one query changes our baselines"*):**
  1. Switching to `[3:]` alone does **not** solve the gap: at $\sigma=10$, `[3:]` overshoots KRR-Poly **2.7× below** the paper (`0.000852` vs. `0.0023`) while leaving KRR-RBF still **29% above** (`0.2968` vs. `0.230`), whereas NW-RBF lands within 3% (`2.663` vs. `2.75`). (Combining `[3:]` with a higher-degree polynomial kernel such as degree 2 or 3 could push KRR-Poly back toward `0.0023`.)
  2. Saying *"Appendix C explicitly describes `[2:]`"* slightly glosses over a minor internal tension in Appendix C p. 14: Eq. (7) explicitly defines 39 positions (`[2:]`, denominator $N_p - (n+1) = 39$), whereas the preceding prose (*"$k \ge 2$"*, *"first $n+1$ prediction positions excluded"*) can be read as 38 positions (`[3:]`).
- **Impact on Transformer verdict:** **None.** The preregistered verdict gates are anchored to the paper's published Table 1 rows (`0.5`, `0.57`, `0.74`, `5.0`), and even against our own local baselines under *either* `[2:]` or `[3:]`, the uniform Transformer at $\sigma=10$ (`25.85`) is **50×–87× worse than KRR-RBF**, **1,468×–30,300× worse than KRR-Poly**, and **9.0×–9.7× worse than NW-RBF**.

---

### C7. Bigaussian arm — **WORDING-FIX**

Checked the entire 32-page PDF (`icl.pdf` / `icl.txt`): the paper **never** trains on a Gaussian distribution anywhere; the only training-distribution width study is **Appendix G.3 Table 7 (p. 19)**:

| Training $(D_I, D_F)$ | $\sigma=1$ | $\sigma=2$ | $\sigma=3$ | $\sigma=5$ | $\sigma=7$ | $\sigma=10$ |
|---|---:|---:|---:|---:|---:|---:|
| Paper Table 7: $\mathcal{U}(-1,1)$ (`std=0.577`) | `9e-6` | `0.04` | `0.62` | `4.29` | `10.36` | `27.06` |
| Paper Table 7: $\mathcal{U}(-5,5)$ (`std=2.89`) | **`0.01`** | `0.01` | `0.02` | `0.03` | `0.12` | **`1.61`** |
| Paper Table 7: $\mathcal{U}(-10,10)$ (`std=5.77`) | **`0.13`** | `0.15` | `0.17` | `0.26` | `0.32` | **`0.49`** |
| **Our `bigaussian` $\mathcal{N}(0,1)$ (`std=1.00`, paired `[2:]`)** | **`3.52e-5`** | **`6.46e-5`** | **`1.52e-4`** | **`1.69e-3`** | **`0.0242`** | **`0.509`** |

- **Is the comparison fair given both input and coefficient distributions change?** **Yes, on that axis**—Table 7 (p. 19) *also* changes **both** inputs and coefficients together during training (*"Each model is trained with inputs and coefficients sampled from $\mathcal{U}(-a, a)$... All models are evaluated with inputs sampled from $\mathcal{U}(-1, 1)$ and coefficients sampled from $\mathcal{U}(-\sigma, \sigma)$"*). However, `bigaussian` changes the **distribution family** from bounded uniform to unbounded Gaussian $\mathcal{N}(0,1)$, not merely support width.
- **Is *"consistent with the paper's wider-training-support results (Table 7)"* accurate?** **Too loose / misleading without qualification.**
  - *What is consistent:* Broader training coverage delays the cliff (and error is already accelerating sharply by $\sigma=7\to 10$: a **21× jump** in MSE from `0.0242` to `0.509`, and **10.3×** in NMSE from `0.00115` to `0.0119`). Because we did not evaluate $\sigma > 10$, we have not tested where the Gaussian model saturates (Theorem 2 p. 7 guarantees finite readout bounds still exist).
  - *What diverges sharply from Table 7:* Despite having **smaller** per-coordinate standard deviation (`1.0`) than $\mathcal{U}(-5,5)$ (`2.89`) and $\mathcal{U}(-10,10)$ (`5.77`), $\mathcal{N}(0,1)$ avoids Table 7's massive in-distribution penalty (`3.52e-5` at $\sigma=1$ vs. `0.01` and `0.13`, i.e., `280×–3,700×` better) while still outperforming $\mathcal{U}(-5,5)$ by **3.2×** at $\sigma=10$ (`0.509` vs. `1.61`) and matching $\mathcal{U}(-10,10)$ (`0.49`). Mechanistically, $\mathcal{N}(0,1)$ keeps ~68% of mass in $[-1,1]$ while still exposing the model over $3.2\times 10^7$ prompts to rare tail draws out to $|z|\approx 5\text{--}6$. Crucially, this also means the authors' released default `polynomial_regression.yaml` does **not** exhibit Table 1's cliff on $\sigma \in [1, 10]$.
- **Accurate wording to use:**
  > *"As an extra diagnostic run (not a Table 1 claim), the authors' released default `polynomial_regression.yaml` trains both inputs and coefficients on $\mathcal{N}(0, 1)$ instead of $\mathcal{U}(-1, 1)$. Under the same $\mathcal{U}(-1, 1) / \mathcal{U}(-\sigma, \sigma)$ test protocol, it stays accurate through $\sigma=5$ (`1.69e-3`) and $\sigma=7$ (`0.0242`) before accelerating sharply to `0.509 ± 0.104` (NMSE `0.0119`) at $\sigma=10$. Directionally, this aligns with Appendix G.3 Table 7 (which likewise shifts both input and coefficient training distributions to $\mathcal{U}(-a,a)$ and finds that broader training coverage delays degradation), but quantitatively $\mathcal{N}(0,1)$ behaves differently from uniform domain expansion: its unbounded tails achieve $\sigma=10$ error comparable to $\mathcal{U}(-10,10)$ (`0.49`) and 3.2× below $\mathcal{U}(-5,5)$ (`1.61`) without Table 7's severe $\sigma=1$ degradation (`3.52e-5` vs. `0.01`/`0.13`). Because $\sigma > 10$ was not evaluated, this run shows delayed onset rather than immunity to saturation, and confirms that reproducing Table 1 requires replacing the repo's released `bigaussian` config with $\mathcal{U}(-1, 1)$."*

---

### C8. GPU re-run (lj-claude only) — **NOT RUN (OUT OF SCOPE)**

Per `VERIFY_ICL.md:8,29`, C8 is restricted to `lj-claude` only; this audit ran strictly on CPU and did not touch the GPU.
