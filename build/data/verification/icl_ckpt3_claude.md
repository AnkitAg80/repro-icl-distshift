# Independent verification: ICL checkpoint 3 (arXiv 2502.03503v4, Table 1)

Checker: lj-claude (Claude Opus 5.5). Date: 2026-12-13. Spec: `lanes/VERIFY_ICL.md`.
Scope: read-only on everything except this file. I did not read `secrets.env` and pushed or published nothing.
All recomputation used CPU, except the single C8 GPU re-run.
Scratch outputs went to `%TEMP%\icl_c8\` (outside every repo).
I read the whole paper PDF (32 pages, text extracted with PyMuPDF).

## Summary

| Claim | Verdict | One line |
|---|---|---|
| C1 Like-for-like protocol | **CONFIRMED + WORDING-FIX** | The architecture, data, σ semantics, slice and eval sizes match App. C. The optimizer is Adam, not "AdamW". The remaining differences are listed below. |
| C2 Training completed across 3 sessions | **CONFIRMED** | 231,036 + 224,043 + 44,921 = 500,000. The Adam step counter carries across sessions, and the evaluated `state.pt` is the final one (SHA matches). |
| C3 Report numbers match JSON | **CONFIRMED** | Every number recomputes exactly from the per-seed values. |
| C4 Paper numbers quoted correctly | **CONFIRMED** | Table 1, all rows and σ, and Table 4 deg-1 match PDF pp. 4 and 15. |
| C5 Verdict follows pre-registration | **CONFIRMED (tier) + WORDING-FIX** | "Reproduced" is the mechanical outcome. The public wording should be qualitative and state the quantitative deviations. |
| C6 Baseline gap explanation | **WORDING-FIX** | The explanation is accurate but incomplete. The gap does not affect the Transformer verdict, but it does affect the "50× vs 118×" sentence. |
| C7 Bigaussian arm | **WORDING-FIX** | "Consistent with Table 7" is too strong. The result is directionally consistent only, and the comparison is not like-for-like. |
| C8 GPU re-run, seed 42 | **CONFIRMED** | The re-run is bit-identical to the committed JSON for every metric, method and position. |

---

## C1. Like-for-like protocol: CONFIRMED, with a wording fix

### Matches (evidence)

**Architecture**
- Paper App. C (p.14): "12 layers, 8 attention heads, and hidden dimension 256 … Dropout is disabled".
- `kaggle_out/icl_train_s3/uniform/config.yaml`: `n_layer: 12, n_head: 8, n_embd: 256`.
- `src/models.py:92-94`: `resid_pdrop=embd_pdrop=attn_pdrop=0.0`.
- I loaded `state.pt` with `strict=True`: "All keys matched successfully". This matters because `eval.get_model_from_run` uses `strict=False` (`src/eval.py:31`), which could otherwise have silently left weights unloaded. It did not.

**Training distribution**
- Paper p.2: "both DI and DF are uniform distributions on [−1, 1]".
- Config: `data: uniform, data_kwargs {lower:-1, upper:1}` and `task_kwargs {distribution: uniform, lower:-1, upper:1}`.
- `src/tasks.py:494-495` draws the coefficients as `torch.rand*(upper-lower)+lower`.
- `src/samplers.py` (`UniformSampler`) draws the inputs the same way.
- Degree 1: `curriculum.polynomial_degree start=end=1`. `tasks.py:523-534` evaluates `c0·x + c1` with no output rescaling (`scale=1`).

**Optimisation**
- Paper p.14: "500k steps with Adam (learning rate 10−4, batch size 64)".
- Config: `train_steps: 500000, learning_rate: 0.0001, batch_size: 64`.
- `src/train.py:71`: `torch.optim.Adam`. The saved param_groups show `weight_decay: 0, decoupled_weight_decay: False`.

**Curriculum**
- Paper p.14: "starts with … 11 input–output pairs, … increased by 2 every 2,000 … until … k = 41".
- Config: `points {start 11, inc 2, interval 2000, end 41}`.
- On resume, the curriculum is replayed `starting_step` times (`train.py:85-86`).

**Evaluation sizes and seeds**
- Paper p.14: `S = {42,123,456,789,1011}`, N=100 functions, Nb=64, Np=41.
- `uniform-paired.json` config: the same values.

**Scored slice**
- Paper eq. (7), p.14, sums k = n+2 … Np and normalises by Np − (n+1). For n=1 that is 1-based positions 3…41, i.e. 39 queries.
- `eval_table1.py` scores zero-based `[2:]`, which is the same 39 queries. `[2:]` is therefore the literal Appendix C slice.

**What σ scales**
- Paper p.3: "we expand the coefficient distribution to U(−σ, σ) while keeping the input distribution fixed". Table 1 caption: "coefficients from U(−σ, σ)".
- `eval_table1.py:84-100` draws slope and intercept from U(−1,1) and scores the label `σ·(slope·x + intercept)`.
- Since σ·U(−1,1) is distributed as U(−σ,σ), this is the paper's shift exactly. σ scales the coefficients (equivalently the outputs, for a linear function), never the inputs. The inputs stay at U(−1,1).

**Training objective**
- Paper eq. (1) is the Garg et al. next-token MSE over all positions. `train.py:23-28` uses `task.get_training_metric()` = mean squared error over all positions. They match.

### Differences (complete list I could find)

1. **Optimizer name.** The report (line 9) and `checkpoints.log` say "AdamW update counters". The optimizer is plain `torch.optim.Adam` with weight_decay 0, as in the paper. *Fix:* "Adam step counters".
2. **Hardware and run shape.**
   - Paper: a single A100 run of about 4 h (p.15).
   - Ours: three resumed Kaggle T4 sessions (about 11 h, 11 h and 2.2 h at about 5.5 it/s), with RNG state restored at each resume (see C2).
   - Evaluation ran on an RTX 3050 Laptop GPU with torch 2.7.1+cu128.
3. **Training seed.** The paper does not state one. Ours is 42. Each side is one checkpoint, so training-seed variance is unmeasured on both sides.
4. **Test-draw generator and pairing.**
   - Ours uses `numpy.default_rng(seed)`. Within a seed, paired mode reuses one draw across all σ.
   - The paper fixes "the random seed when generating the 100 test functions and the corresponding prompting points" (p.14) but does not say whether draws are shared across σ, and its RNG is unknown. The test sets are therefore not the same draws.
   - Hint: the paper's kernel rows are not exactly proportional to σ² (KRR-Poly 2.2e-5 → 9.4e-5, 2.1e-4, 6.7e-4 versus the σ²-exact 8.8e-5, 2.0e-4, 5.5e-4). Kernel predictors are linear in the labels, so on shared draws their MSE scales exactly with σ². The paper therefore likely redrew per σ. This makes the **unpaired** sensitivity at least as close to the paper's procedure as the paired primary.
5. **Positional table size.** The config has `n_positions: 256`, so GPT-2 `n_positions` = 512. The paper does not state it. Only the first 82 positions are used, so this has no effect on the computation.
6. **Kernel baselines.** These are our own implementation: the released repo contains no KRR or NW code. A grep for `KernelRidge|Nadaraya|rbf|ridge` across `repos/icl` finds hits only in `eval_table1.py` and `test_ckpt1.py`. See C6.
7. **Evaluation numerics.** Inputs are cast to float32 and labels are computed in float64, then cast to float32 for the model. The inference batch is 64. Neither affects results beyond float rounding.

---

## C2. Training completed correctly across 3 resumed sessions: CONFIRMED

**Resume logic** (`src/train.py`)
- At the deadline, the loop saves `train_step = step − 1`, the last completed update (line 100).
- Resume starts at `train_step + 1` (line 84). It restores the torch, CUDA, python and numpy RNG states (lines 57-63, 87-88) and replays the curriculum (85-86).
- So no step is skipped or repeated, and the data stream continues rather than restarting.

**Session logs** (`kaggle_out/icl_train_s{1,2,3}/uniform/train.log`)

| Session | Saved `train_step` | Adam counter | Resume line / updates run |
|---|---|---|---|
| s1 | 231035 | 231036 | "Session budget reached after 231036 updates" |
| s2 | 455078 | 455079 | "Resuming at step 231036"; 224,043 of 268,964 updates, then "Session budget reached after 455079 updates" |
| s3 | 499999 | **500000** | "Resuming at step 455079"; 44,921/44,921, "Last training loss: 0.0173093472" |

- The Adam counter is cumulative, so s2 and s3 really did load the previous session's optimizer and model. A fresh start would show counters of 224,043 and 44,921.

**The evaluated weights are the final ones**
- I computed `sha256(kaggle_out/icl_train_s3/uniform/state.pt)` = `1b84115e…57816a`. This matches `notes/table1/checkpoints.log`.
- Both eval logs (`uniform-paired.log`, `uniform-unpaired.log`) name `kaggle_out/icl_train_s3/uniform` as the run directory.
- `get_model_from_run(step=-1)` loads that `state.pt`.

**Loss is continuous across the resumes.** Mean of sampled minibatch losses in the 5k updates before and after each boundary:
- 231,036: 0.014532 (n=834) before, 0.014635 (n=833) after.
- 455,079: 0.014565 (n=966) before, 0.014629 (n=1354) after.
- Both steps are within the window-to-window range in `training-loss.log` (0.014525–0.014677 across the 10k windows from 40k on).
- The first losses after each resume (0.0132, 0.0122) are trained-model values, not the 0.83 seen at initialisation.

**Convergence.** The loss plateaus at about 0.0146 from about 50k updates onward (`training-loss.log`), consistent with the paper's Fig. 9 ("plateaus").

---

## C3. Report numbers match the JSON: CONFIRMED

I recomputed every number from the per-seed values (mean, population std with `ddof=0`).

- **Stored summaries.** Max relative difference between the stored `summary` blocks and my recomputation is **0** for `mse`, `mse_from_3`, `nmse` and `nmse_from_3`, in all four JSONs.

**Paired `[2:]` table (report lines 34-41)**

| Method | Recomputed values |
|---|---|
| Transformer | 3.5325e-05±9.8335e-06, 0.031342±0.002261, 0.4362±0.027138, 3.4741±0.22653, 9.8454±0.61688, 25.851±1.5495 |
| LS | 7.6416e-30 … 7.6416e-28 |
| KRR-Poly | 0.00017605 … 0.017605 |
| KRR-RBF | 0.005141 … 0.5141 |
| NW | 0.028698 … 2.8698 |

All stds match as well.

- **NMSE row (line 48):** 8.3322e-05 … 0.60546, matching.
- **Sensitivity tables (lines 60-65 and 73-78):** every MSE/NMSE pair matches, for both arms, both pairing modes and both slices.

**Position-2 shares.** Computed as position-2 squared error divided by total squared error, pooled over seeds, paired:

| Method | Share |
|---|---|
| KRR-Poly | 0.9528 |
| KRR-RBF | 0.4375 |
| NW | 0.0958 |

These are identical at every σ, as they must be for label-linear predictors on paired draws. They match the report's 95.3% / 43.7% / 9.6%.

**σ=10 `[3:]` values:** KRR-Poly 0.00085232, KRR-RBF 0.29680, NW 2.6632, matching.

**Ratios**

| Report wording | Recomputed |
|---|---|
| "3.9×" | 3.5325e-5 / 9e-6 = **3.925** |
| "4.5% lower" | 1 − 25.851/27.06 = **4.47%** |
| "50×" | 25.851 / 0.51410 = **50.28** |
| "118×" | 27.06 / 0.230 = **117.65** |

**Other claims**
- "The σ=1 draws are identical because both modes start their seeded streams at σ=1": confirmed. Paired and unpaired σ=1 values are equal to the last digit.
- "All preregistered gate outcomes are the same under each sensitivity": confirmed. The worst case is paired `[3:]`: σ1 1.40e-5, σ5 3.45, σ10 25.76, NMSE 3.3e-5 → 0.323 → 0.603. All gates pass.
- Bigaussian "baselines shared with the uniform arm": confirmed. The kernel and LS per-seed values are exactly equal between `uniform-*.json` and `gaussian-*.json` in both modes.

---

## C4. Paper numbers quoted correctly: CONFIRMED

Checked against the PDF text (v4, 9 Nov 2026).

**Table 1 (p.4)**

| Row | Values |
|---|---|
| Transformer | 9×10⁻⁶, 0.04, 0.62, 4.29, 10.36, 27.06 |
| NW (RBF) | 2.3×10⁻², 0.09, 0.27, 0.74, 1.14, 2.75 |
| KRR (RBF) | 0.002, 0.008, 0.022, 0.057, 0.095, 0.230 |
| KRR (Poly) | 2.2×10⁻⁵, 9.4×10⁻⁵, 2.1×10⁻⁴, 6.7×10⁻⁴, 1.1×10⁻³, 2.3×10⁻³ |

These are identical to report lines 33-40.

**Table 4 (p.15), deg 1:** 2.05×10⁻⁵, 0.02, 0.15, (0.27), 0.37, (0.44), 0.52, (0.56), (0.61), 0.65. The report's σ ∈ {1,2,3,5,7,10} entries (line 47) match.

**Pre-registration constants** (9e-6, 4.29, 27.06; 2.05e-5, 0.37, 0.65; 0.057, 0.230; NW 0.74, 2.75) all match. So does the "27.1 ± 2.3" in Table 3 (p.15).

**Context for readers.** The same deg-1 baseline row recurs verbatim in Tables 2, 6, 7, 11, 12 and 14. The paper also reports other deg-1 retrains:
- σ=1: 4.4e-6 (no final norm), 3e-5 (large γ init), 4e-6 to 1e-4 (attention variants, Table 14).
- σ=10: 28–39.

So our σ=1 value of 3.5e-5 sits inside the spread of the paper's own deg-1 retrains, though not of its headline checkpoint.

---

## C5. Verdict follows the pre-registration: CONFIRMED (tier), WORDING-FIX (public sentence)

**Integrity of the pre-registration**
- `git diff b6cb870 HEAD -- notes/preregistration.md src/` is empty.
- b6cb870 was committed 2026-12-08T23:34+05:30, which is 18:04 UTC.
- The final training session s3 started at about 2026-12-08 20:50 UTC (Kaggle log epoch 1796762999).
- The first Table 1 evaluation started 2026-12-09T00:25:50 UTC (`uniform-paired.log`).
- So the gates were fixed before the final checkpoint existed and before any Table 1 evaluation.
- The 0d00a25 → b6cb870 change only made the tiers exhaustive. It removed an "expected 15–45" sentence and added "Check Falsified first". It did not move any threshold.

**Mechanical application** (paired `[2:]`)

| Tier | Gate | Value | Outcome |
|---|---|---|---|
| Falsified (a) | σ10 < 0.5 **and** σ5 ≤ 0.57 | 25.851, 3.4741 | Not met |
| Falsified (b) | converged and σ1 > 1e-4 | 3.5325e-5 | Not met |
| Reproduced | σ1 ≤ 1e-4 | 3.5325e-5 | ✓ |
| Reproduced | σ5 > 0.74 | 3.4741 | ✓ |
| Reproduced | σ10 > 5 | 25.851 | ✓ |
| Reproduced | NMSE rises strictly σ1 → σ5 → σ10 and reaches ≥ 0.3 | 8.33e-5 → 0.325 → 0.605 | ✓ |
| Precondition | complete and converged | 500,000 updates; loss plateau since about 50k | ✓ |

→ **Reproduced** is the correct tier. It is also robust: it holds under all three sensitivity variants.

**Is "reproduced" fair, given σ=1 is about 3.9× the paper's?**
- The gates test the *qualitative* claim: near-zero in-distribution error, then a cliff far above every kernel baseline. σ=1 at 3.5e-5 is "near-zero", with NMSE 8.3e-5. It is 3× under the pre-registered 1e-4 ceiling and inside the spread of the paper's own deg-1 retrains (C4).
- As a *quantitative* match to the paper's headline checkpoint it is not exact:
  - σ=1 is 3.9× higher. The paper's Table 3 gives (9.0 ± 1.0)e-6, so ours is far outside its eval-seed band.
  - Under paired draws, the intermediate shifts are lower: σ=2 −22%, σ=3 −30%, σ=5 −19%, σ=7 −5.0%, σ=10 −4.5%.
  - Under unpaired draws (arguably closer to the paper's procedure, C1 item 4) the gap shrinks: −13%, −12%, −6.3%, −2.6%, −0.5%.
  - Only σ=10 is inside the paper's ±2.3 at both pairings. σ=3 is inside ±0.1 only when unpaired.
  - NMSE is slightly lower throughout (0.325 vs 0.37 at σ=5, 0.605 vs 0.65 at σ=10).
- With one checkpoint per side, a ~20–30% mid-σ difference cannot be attributed to protocol versus training seed.
- "Reproduced" is therefore fair **only when worded as a reproduction of the qualitative cliff under pre-registered criteria**. It is not a match of the table's values.

**Proposed one-sentence public verdict:**
> Under our pre-registered criteria, one independently trained degree-1 checkpoint reproduces the cliff in Table 1. The paper's Table 1 numbers in brackets come from the authors' single trained model; σ is the coefficient-shift scale.
> - Error at σ=1 is near zero: MSE 3.5e-5, about 4× the paper's 9e-6.
> - It rises to 25.9 at σ=10, inside the paper's 27.1 ± 2.3.
> - NMSE climbs from 8.3e-5 to 0.33 to 0.61 at σ=1, 5 and 10 (paper: 2.0e-5, 0.37, 0.65).
> - Intermediate-shift errors are 19–30% below the paper's under paired test draws, and 6–13% below under fresh per-σ draws.

---

## C6. Baseline gap: WORDING-FIX (accurate, but incomplete)

**The ratios.** Our/paper ratios, paired `[2:]`, σ = 1, 2, 3, 5, 7, 10:

| Baseline | Ratios | Note |
|---|---|---|
| KRR-Poly | 8.00, 7.49, 7.55, 6.57, 7.84, 7.65 | |
| KRR-RBF | 2.57, 2.57, 2.10, 2.25, 2.65, 2.24 | |
| NW | 1.25, 1.28, 0.96, 0.97, 1.23, 1.04 | |

"2–8× above" is correct for the two KRR rows only. NW matches to within about ±30%.

**What the report gets right**
- App. C (pp.14-15) does specify the RBF form exp(−‖x−x′‖²/2ℓ²), ℓ = 1.0·std(x) + 1e-6 from "the fixed input grid", and λ = 1e-3.
- It does **not** specify:
  - the polynomial kernel (degree, offset, γ);
  - whether λ is scaled by the context size;
  - the grid size or seed.
- So the report's list of unspecified items is accurate.
- Our bandwidth, std of 4,096 U(−1,1) draws (0.5761), is a faithful reading.

**What is missing**
1. **No baseline code is released.** The released repo has no KRR or NW code at all (grep, C1 item 6). The baselines are therefore entirely our implementation, not a port.
2. **`[3:]` does not reconcile the rows consistently.** At σ=10:
   - KRR-Poly drops to 0.00085, *below* the paper's 0.0023 (0.37×).
   - KRR-RBF drops to 0.297, still 1.29× above.
   - NW drops to 2.66 (0.97×).

   "Position-2 sensitivity" therefore shows the gap is *convention-sensitive*. It does not show that one indexing convention explains it.
3. **Other conventions do not close it.** I probed alternatives on CPU (seed 42, same draws, 16 of 64 prompts per function, σ=1, `[2:]`):

   | Convention | `[2:]` MSE |
   |---|---|
   | (1+xx′) | 2.8e-4 |
   | (1+xx′)² | 8.2e-4 |
   | (1+xx′)³ (sklearn `poly` default with coef0=1) | 1.5e-3 |
   | linear xx′ | 0.37 |
   | RBF with λ·n | 5.6e-3 |

   None reaches the paper's 2.2e-5 (Poly) or 0.002 (RBF) at `[2:]`. Errors at positions 2–3 come from 2–3-point fits and are heavy-tailed, which makes these baselines draw-sensitive.
4. **Pairing.** The paper's baseline rows are not σ²-proportional (C1 item 4), so its draws differ per σ. Our paired baselines are σ²-exact by construction.

**Does the gap affect the Transformer verdict?** No.
- Every gate is anchored to the paper's *published* values: 0.74 (NW σ=5), 0.57 (10× KRR-RBF σ=5), 5 and 0.5 (anchored to the published 0.230).
- None uses our kernel numbers. Even the strictest relevant comparison, our σ=10 Transformer MSE of 25.85 against the paper's KRR-RBF 0.230, is 112×.

**It does affect one sentence.** "At σ=10 the local Transformer MSE is about 50× the local KRR-RBF MSE. The paper's corresponding ratio is about 118×" (report line 50). This contrast is driven by our 2.2× higher KRR-RBF, not by the Transformer.

**Suggested replacement for that sentence:**
> At σ=10 our Transformer MSE is about 112× the paper's published KRR-RBF MSE; the paper's own ratio is about 118×.

Drop the local-KRR ratio, or label it as dependent on our unreleased-convention baselines.

**Suggested wording for the gap:**
> Our KRR baselines are 2–8× above the paper's, while NW (RBF) is within about 30%. The paper releases no baseline code and leaves the polynomial kernel, the ridge scaling and the bandwidth grid unspecified. Most of the gap sits at the first scored query (position 2), but dropping that query does not reconcile all rows: KRR-Poly then falls below the paper's value and KRR-RBF stays about 1.3× above. The gap does not enter the Transformer verdict, whose thresholds use the paper's published baseline values.

---

## C7. Bigaussian arm: WORDING-FIX

**What the arm actually is**
- Config: `data: bigaussian, data_kwargs {bias1 0, bias2 0, scale1 1, scale2 1}` and `task_kwargs` the same, with `train_steps: 500001`.
- With both biases 0 and both scales 1, the two-component mixtures in `samplers.py` (`BiGaussianSampler`) and `tasks.py:487-491` collapse to **N(0,1) inputs and N(0,1) coefficients**. The report's description is correct.
- It was evaluated with U(−1,1) inputs and U(−σ,σ) coefficients. The results:

| Measure | σ=1 | σ=5 | σ=10 |
|---|---|---|---|
| MSE | 3.52e-5 | 0.0017 | **0.509** |
| NMSE | 8.3e-5 | | 0.0119 |

**Paper Table 7 (p.19).** Inputs **and** coefficients are trained on U(−a,a). σ=1 / σ=10 MSE:

| Training support | σ=1 | σ=10 |
|---|---|---|
| a=1 | 9e-6 | 27.06 |
| a=5 | 0.01 | 1.61 |
| a=10 | 0.13 | 0.49 |
| a=100 | 2218 | 2093 |

The text says: "broader training support can delay the degradation, but naive domain expansion alone does not eliminate the problem."

**Is "consistent with Table 7" accurate?** Only directionally.
- *Consistent:* training on a wider coefficient distribution strongly delays the degradation (σ=10 MSE 0.51 vs the uniform arm's 25.9), but does not remove it (MSE rises about 14,000× and NMSE 143× from σ=1 to σ=10).
- *Not consistent / not comparable:*
  1. **Different family.** Table 7 widens a bounded uniform support. N(0,1) is unbounded but concentrated: it has variance 1 against U(−1,1)'s 1/3, so a standard deviation 1.73× larger, with P(|c|>3) ≈ 0.27%.
  2. **The quantitative pattern differs from Table 7.** Our N(0,1) arm keeps σ=1 MSE at 3.5e-5, whereas Table 7's wider supports pay heavily in-distribution (0.01, 0.13). Its σ=10 error (0.51) also roughly matches the a=10 model (0.49), even though it almost never saw coefficients beyond ±3.
  3. **Two things change at once.** The input distribution also changes: Gaussian training, uniform test, with test inputs inside the training bulk. The arm also differs in update count (500,001) and data RNG. Any difference therefore cannot be attributed to coefficient support alone.
  4. One checkpoint, one training seed.

**Accurate wording:**
> Extra run (not a paper experiment, no verdict): the released configuration trains on N(0,1) inputs and N(0,1) coefficients. On the same Table 1 test protocol its error stays low much further out (σ=10 MSE 0.51, NMSE 0.012), but still grows by about four orders of magnitude from σ=1. This is in the same direction as the paper's Table 7 finding that wider training support delays, but does not remove, the degradation. It is not a like-for-like comparison: it changes both the input and coefficient distributions and uses a Gaussian rather than a widened uniform family. Unlike Table 7's wider-support models, it keeps near-zero in-distribution error (3.5e-5).

---

## C8. Independent GPU re-run, uniform arm, paired, seed 42: CONFIRMED

The GPU was idle (`nvidia-smi`: 9 MiB / 4096 MiB used, 0% utilisation). This was one run, with no retry needed.

**Command** (from `repos/icl`, Codex's `.venv`: torch 2.7.1+cu128, CUDA 12.8, transformers 4.53.3, NVIDIA GeForce RTX 3050 Laptop GPU; `PYTHONDONTWRITEBYTECODE=1`, output to a temp file):

```
.venv/Scripts/python.exe src/eval_table1.py C:/Users/ankit/Downloads/neurips/kaggle_out/icl_train_s3/uniform \
  --device cuda --functions 100 --prompts 64 --points 41 --seeds 42 --batch-size 64 > %TEMP%/icl_c8/seed42.json
```

**Output.** Exit 0, 2 min 22 s wall (2026-12-12T20:26:43Z → 20:30:48Z, including startup). Seed 42, transformer:

| σ | MSE re-run | MSE committed | NMSE re-run | NMSE committed |
|---|---|---|---|---|
| 1 | 4.9750629e-05 | 4.9750629e-05 | 0.00011529209 | 0.00011529209 |
| 2 | 0.033499016 | 0.033499016 | 0.019407652 | 0.019407652 |
| 3 | 0.45961967 | 0.45961967 | 0.11834694 | 0.11834694 |
| 5 | 3.552233 | 3.552233 | 0.32927774 | 0.32927774 |
| 7 | 9.9926571 | 9.9926571 | 0.47259144 | 0.47259144 |
| 10 | 26.102677 | 26.102677 | 0.60490336 | 0.60490336 |

- The maximum relative difference over **all** metric groups (`mse`, `mse_from_3`, `nmse`, `nmse_from_3`, `per_position_mse`), all σ, and all methods is **0**. The re-run is bit-identical, which well exceeds the required ≥4 significant digits.
- Caveat: this used the same machine, GPU and software stack as the committed run. It confirms the evaluator is deterministic and that the JSON came from this checkpoint and code. It does not test portability across hardware.

---

## Requested edits to `notes/ckpt3_report.md` (and `checkpoints.log`)

1. Line 9 and `checkpoints.log`: "AdamW update counters" → "Adam step counters". `torch.optim.Adam`, weight_decay 0, matching the paper.
2. Headline: use the qualified C5 sentence. "Reproduced" means the pre-registered qualitative cliff. State σ=1 as about 4× the paper's, and the mid-σ deficits of 19–30% (paired) and 6–13% (unpaired).
3. Line 50: replace the "50× vs 118×" contrast with the paper-anchored ratio (112× vs 118×), or label the local ratio as dependent on our baselines.
4. Line 52: add that no baseline code is released and that `[3:]` does not reconcile all rows (KRR-Poly falls below the paper's value, KRR-RBF stays about 1.3× above). Restrict "2–8×" to KRR, with NW within about 30%.
5. Bigaussian section: use the C7 wording. Make it directional only, name the two-distribution change, and do not write "consistent with Table 7" unqualified.
6. Optional: note that the paper's baseline rows are not σ²-proportional, which suggests per-σ redraws, so the unpaired sensitivity is a reasonable proxy for the paper's procedure.
