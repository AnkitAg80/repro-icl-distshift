# ICL checkpoint 3 — independent check (grok)

Adversarial check of `repos/icl/notes/ckpt3_report.md` (HEAD `0fccbfd`). The report is the claim under test. Numbers below were recomputed from `notes/table1/*.json` per-seed values with `np.mean` and `np.std` (`ddof=0`), and from the three uniform `train.log` files. Paper cells are from rendered PDF pages of `icl.pdf` (32 pages), not from the scrambled text extract. Preregistration gates are `git show b6cb870:notes/preregistration.md` (the working tree matches that blob). C8 was not run: this checker does not use the GPU.

## C1. Like-for-like protocol — CONFIRMED

The uniform arm matches the specified Table 1 protocol. σ scales coefficients. These differences remain, and none of them changes those specified settings.

Matches, with the file that sets each one:

- Architecture: GPT-2, 12 layers, 8 heads, hidden 256. Saved config `kaggle_out/icl_train_s3/uniform/config.yaml` lines 2–6. `models.py:87-94` builds `GPT2Config` with dropout 0. PDF p.14: "12 layers, 8 attention heads, and hidden dimension 256... Dropout is disabled."
- Degree 1, inputs and coefficients U(−1, 1) in training. Config lines 24–32 and 40–43. `samplers.py:91-92` and `tasks.py:494-495` scale `torch.rand` onto `[lower, upper]`. PDF p.4 Figure 1: training inputs and coefficients from U(−1, 1). At test, inputs stay on that distribution and coefficients come from U(−σ, σ).
- 500,000 updates, batch 64, Adam learning rate 10⁻⁴. Config lines 12, 34, 44. `train.py:71` is `torch.optim.Adam`. PDF p.14: "500k steps with Adam... learning rate 10⁻⁴, batch size 64."
- Curriculum: 11 points, then +2 every 2,000 steps, stop at 41. Config lines 19–23. `curriculum.py:18-32`. PDF p.14 states the same schedule. The degree schedule has start = end = 1 (`config.yaml` lines 24–28), so the degree stays 1. PDF p.14 limits the degree curriculum to multi-degree runs.
- Evaluation: 100 functions × 64 prompts × 41 points × seeds 42, 123, 456, 789, 1011. `uniform-paired.json` `config` records those values, batch size 64, scales 1, 2, 3, 5, 7, 10. The command in `notes/table1/uniform-paired.log` line 2 is the same list, exit 0. PDF p.14: N = 100, Nb = 64 batches, Np = 41, seeds {42, 123, 456, 789, 1011}.
- σ scales both coefficients, not the inputs. `eval_table1.py:84-104` draws slope and intercept from U(−1, 1), keeps inputs on U(−1, 1), and multiplies labels by σ. For a degree-1 polynomial that is U(−σ, σ) on both coefficients. PDF p.4 Table 1 caption: inputs U(−1, 1), coefficients U(−σ, σ).

Differences:

1. One training seed, 42 (`config.yaml` line 9). PDF p.14 fixes five evaluation seeds and does not state a training seed. The ± spreads are evaluation-seed spreads for this checkpoint.
2. Hardware. PDF p.14: one A100 80GB. Session 3's wrapper `kaggle_out/icl_train_s3/icl-train-s3.log` records two Tesla T4s and PyTorch 2.11.0+cu130. Sessions 1 and 2 do not print a GPU name; both write under `/kaggle/working`. Evaluation was the local RTX 3050 (`checkpoints.log`: PyTorch 2.7.1+cu128, device cuda). The eval commands use `--device cuda`.
3. Context table. `models.py:88` sets the GPT-2 position table to `2 * n_positions` = 512. Prompts use 41 points, 82 tokens. The extra rows are unused. The backbone also allocates `_backbone.wte.weight` of shape (50257, 256). The forward pass feeds `inputs_embeds` (`models.py:129`), and that tensor is optimizer slot 2, the only slot with no Adam state. It does not enter the forward pass.
4. Training loss is the mean over every prompt position (`tasks.py:10-11`, called from `train.py:125`). Evaluation scores the Eq. (7) slice. PDF p.14 does not say the training loss is masked. The report already says this.
5. Cross-σ pairing is the preregistered primary. PDF p.14 says the same seed is reused so that models share the 100 functions and the prompting points. It does not say one base draw is scaled across σ. PDF p.16 (Appendix E.1) states that pairing for the high-dimensional experiment. Table 1's caption says every method gets the same in-context examples.
6. The scored slice follows Eq. (7), not the other reading of the prose. PDF p.14 Eq. (7) sums k = n+2 through Np and divides by Np − (n+1). For n = 1 and Np = 41 that is 39 terms, which is `positions` 2..40 in the JSON (39 entries) and `eval_table1.py` predictions `[:, 2:]`. The same page says the prompt uses k ≥ 2 and that the first n+1 prediction positions are excluded. That sentence can be read as dropping k = 2 and k = 3 as well. The primary metric is the formula. `[3:]` is reported beside it.
7. Kernel rows are a separate implementation. Covered under C6. The Transformer protocol does not depend on them.
8. The report's "AdamW" name is wrong. The run is Adam. Covered under C2.

`src/eval_table1.py` and `src/train.py` are identical at `b6cb870` and `0fccbfd`. The eval log records the command and exit 0. It does not record a git hash.

## C2. Three resumed sessions — CONFIRMED

The uniform arm executed 500,000 updates. The 455,079 boundary does not skip or repeat a step. The evaluated file is the final uniform `state.pt`. The sampled loss means are continuous across both resumes.

The report and `checkpoints.log` call the optimizer AdamW. The checkpoint is Adam. `train.py:71` constructs `torch.optim.Adam`. The saved uniform param group has `decoupled_weight_decay` false, `weight_decay` 0, betas (0.9, 0.999). All 151 populated Adam slots have step 500,000. Slot 2, the unused token embedding, has no state. With weight decay 0 the numerical update matches AdamW. The name in the report should be Adam.

Step accounting, from `train.py:84-101` and `train.py:148-154`. The loop index runs over `range(starting_step, train_steps)`. A budget stop saves `step - 1` and prints "after {step} updates" before that step's update. Resume sets `starting_step = train_step + 1`. A finished run saves the last executed index. For `train_steps = 500000` that last index is 499999, and the Adam step is 500000.

| Session | Evidence | What ran |
| --- | --- | --- |
| 1 | `icl_train_s1/uniform/train.log` line 36613: "Session budget reached after 231036 updates." Bar total 500000. Last progress sample 231036/500000. | Steps 0..231035. Saved `train_step` 231035. |
| 2 | Line 4: "Resuming at step 231036." Line 37346: "after 455079 updates." Bar total 268964 = 500000 − 231036. Last sample 224043/268964, and 231036 + 224043 = 455079. | Steps 231036..455078. |
| 3 | Line 4: "Resuming at step 455079." No budget stop. Bar total 44921 = 500000 − 455079. Line 7490: "Last training loss: 0.0173093472." Last sample 44921/44921. | Steps 455079..499999. |

The budget text is glued to the previous tqdm refresh (231034/500000 on session 1, 224042/268964 on session 2) because tqdm uses a carriage return and `mininterval=1`. The following progress sample is already at the resume index, and the next session's bar total equals the remaining step count. SHA-256 of the three uniform logs matches `training-loss.log` (`5b562e6c…`, `b3fa588c…`, `75e2c604…`).

Final weights. CPU load of `icl_train_s3/uniform/state.pt`, `map_location=cpu`: `train_step` 499999, Adam steps {500000}, lr 10⁻⁴. File SHA-256 `1b84115ea29bed94153fa60ad4b7b339ecf80419ef397975df3c18928657816a`, equal to `checkpoints.log`. The directory contains `config.yaml`, `state.pt`, and `train.log` only. `eval.py:25-31` loads `state.pt` when no step is given. `uniform-paired.log` points at that directory and exits 0. There is no uniform `model_500000.pt`. The final executed index is 499999, which is not a multiple of `keep_every_steps` 100000 (`train.py:150-151`), so no side export is expected.

The gaussian sentence in the report is a different arm. Its `state.pt` has `train_step` 500000 and Adam step 500001, SHA-256 `0dee5136a0f8d8cd8f22acc49c51f7c23dff0ce3669e4a5e093e2644e1b099b4`. A CPU tensor hash of `model_500000.pt` equals the hash of `state.pt`'s `model_state_dict` (`3c0b9b89…`). That match is the released-config arm, which the report already scopes with "Its".

Loss. Recomputed from the sampled tqdm losses in the three uniform logs, using global update = session offset + bar count. The windows match `training-loss.log` to all 8 printed decimals, including the sample counts. The last four 10,000-update windows have means 0.01457690, 0.01459036, 0.01452540, 0.01457048. That span rounds to 0.01453–0.01459. The final sample is 0.0173093, and the logged line is 0.0173093472, which rounds to the report's 0.0173093. Across the 500 updates on each side of 231036 the means are 0.01447 and 0.01467. Across 455079 they are 0.01449 and 0.01438. One minibatch inside session 2, near update 426122, jumps from 0.0215 to 0.115 and back to 0.056. That is inside a session. The resume boundaries do not jump.

## C3. Report numbers match the JSON — CONFIRMED

Every recomputed cell matches the printed report token within half a unit of its last digit. `JSON` summary blocks match the per-seed means and population standard deviations. Zero mismatches.

Primary uniform paired `[2:]` Transformer, recomputed: σ=1 MSE 3.532540149×10⁻⁵ ± 9.833499244×10⁻⁶, σ=5 3.474076147 ± 0.226529867, σ=10 25.85061597 ± 1.549505114. NMSE 8.332176804×10⁻⁵, 0.3253916862, 0.6054633148. The report's `3.5325e-5`, `3.4741`, `25.851`, `8.3322e-5`, `0.32539`, `0.60546` are those values rounded. The same check passed for every uniform baseline MSE and standard deviation, every uniform sensitivity cell, and every bigaussian Transformer MSE/NMSE cell in the two sensitivity tables.

Position-2 shares are pooled squared error, and for the kernels they are invariant to σ. Polynomial KRR 95.282869% prints as 95.3%. RBF KRR 43.747417% prints as 43.7%. RBF NW 9.577520% prints as 9.6%. At σ=10, `[3:]` means are KRR-Poly 0.000852317, KRR-RBF 0.2968047, NW-RBF 2.663235. The report's `0.00085232`, `0.29680`, `2.6632` match. The sentence's `0.51410` is the σ=10 RBF KRR `[2:]` mean 0.5140996; the table's `0.5141` is the same number at one fewer digit.

Ratios from the full-precision means: σ=1 Transformer / 9×10⁻⁶ = 3.925, which is "about 3.9×". σ=10 is 4.469% below 27.06, which prints as 4.5% lower. Local σ=10 Transformer / KRR-RBF = 50.283, "about 50×". Paper 27.06 / 0.230 = 117.65, "about 118×".

Classical baselines are identical between the uniform and gaussian JSON of the same sampling mode. Max absolute difference on least squares, both KRRs, and NW is 0 for MSE and NMSE, `[2:]` and `[3:]`, paired and unpaired. Transformer values differ, as they should. At σ=1, paired and unpaired are exactly equal for every method on both arms. The report's two sentences on shared draws are right.

Uniform gate outcomes are the same on all four slices. Paired and unpaired, `[2:]` and `[3:]`: σ=1 MSE is about 1.4×10⁻⁵ or 3.5×10⁻⁵, σ=5 is 3.45 to 4.02, σ=10 is 25.76 to 26.92, and NMSE rises through σ=1, 5, 10 to about 0.60–0.61.

## C4. Paper numbers quoted in the report — CONFIRMED

Rendered PDF p.4 Table 1, columns σ = 1, 2, 3, 5, 7, 10:

| Row | σ=1 | σ=2 | σ=3 | σ=5 | σ=7 | σ=10 |
| --- | --- | --- | --- | --- | --- | --- |
| Transformer | 9×10⁻⁶ | 0.04 | 0.62 | 4.29 | 10.36 | 27.06 |
| NW (RBF) | 2.3×10⁻² | 0.09 | 0.27 | 0.74 | 1.14 | 2.75 |
| KRR (RBF) | 0.002 | 0.008 | 0.022 | 0.057 | 0.095 | 0.230 |
| KRR (Poly) | 2.2×10⁻⁵ | 9.4×10⁻⁵ | 2.1×10⁻⁴ | 6.7×10⁻⁴ | 1.1×10⁻³ | 2.3×10⁻³ |

The report's NW σ=1 entry `0.023` is 2.3×10⁻². Every other Table 1 cell in the report matches this page.

Rendered PDF p.15 Table 4, degree 1, σ = 1 through 10: 2.05×10⁻⁵, 0.02, 0.15, 0.27, 0.37, 0.44, 0.52, 0.56, 0.61, 0.65. The report quotes σ = 1, 2, 3, 5, 7, 10 as `2.05e-5`, `0.02`, `0.15`, `0.37`, `0.52`, `0.65`. Those six cells are the degree-1 row. The 27.06 and 9×10⁻⁶ used in the ratios are the Table 1 cells above. The 0.230 in the 118× ratio is Table 1 KRR (RBF) at σ=10.

## C5. Preregistered tier — WORDING-FIX

Reproduced is the tier `b6cb870` requires. The headline needs the 3.9× and 4.5% facts in the same sentence, so it is not read as a digit match of Table 1.

Gates, applied to uniform paired `[2:]` in the stated order. Falsified first: σ=10 MSE 25.851 is not below 0.5, and σ=1 MSE 3.5325×10⁻⁵ is not above 10⁻⁴. Falsified fails. Reproduced: σ=1 is at most 10⁻⁴, σ=5 is 3.4741 which is above the paper NW-RBF 0.74, σ=10 is 25.851 which is above 5, and NMSE rises 8.3322×10⁻⁵ → 0.32539 → 0.60546, which reaches 0.3. All four gates pass, so the procedure stops. Partial is not reached. The same four gates pass on paired `[3:]`, unpaired `[2:]`, and unpaired `[3:]`.

The σ=1 bar of 10⁻⁴ was fixed before the result. It sits about 11× above the paper's 9×10⁻⁶, and 3.9× is inside it. Using the preregistered label is the rule that was written down. Publishing "Reproduced" as if Table 1's digits were recovered would overstate the run.

Public sentence: The uniform arm meets the preregistered Reproduced gates (σ=1 MSE 3.53×10⁻⁵ ≤ 10⁻⁴, σ=5 MSE 3.47 > 0.74, σ=10 MSE 25.85 > 5, NMSE 8.33×10⁻⁵ → 0.325 → 0.605); in-distribution MSE is 3.9× the paper's 9×10⁻⁶, and σ=10 is 4.5% below Table 1's 27.06.

## C6. Baseline gap — WORDING-FIX

KRR is about 2.1× to 8.0× the paper's KRR rows. The position-2 shares are right. They do not recover the paper's baseline numbers, and Appendix C does specify the RBF formula and λ. The gap does not change the Transformer tier.

Uniform paired `[2:]` divided by the Table 1 cells, across σ = 1, 2, 3, 5, 7, 10:

- KRR (Poly): 8.00, 7.49, 7.55, 6.57, 7.84, 7.65. Span 6.57× to 8.00×.
- KRR (RBF): 2.57, 2.57, 2.10, 2.25, 2.65, 2.24. Span 2.10× to 2.65×.
- NW (RBF): 1.25, 1.28, 0.957, 0.970, 1.23, 1.04. At σ=3 and σ=5 our NW is slightly under the paper.

"2–8×" is a fair bracket for the two KRR rows together. The precise statement is 2.10× to 8.00×. NW is outside that claim.

Position 2's pooled shares, 95.3%, 43.7%, and 9.6%, match C3. Dropping it at σ=10 moves Poly from 0.017605 to 0.000852 (0.37× the paper's 0.0023), RBF from 0.5141 to 0.2968 (1.29× the paper's 0.230), and NW from 2.8698 to 2.663 (0.97× the paper's 2.75). The slice accounts for most of our polynomial excess and then overshoots the published polynomial row. It leaves RBF about 1.2× to 1.5× the paper on `[3:]` (1.48, 1.48, 1.21, 1.30, 1.53, 1.29 across the six scales).

PDF p.14–15 specifies the RBF kernel exp(−‖x−x′‖² / (2ℓ²)), ℓ = c_ℓ std(x) + ε, c_ℓ = 1, ε = 10⁻⁶, std(x) from the fixed input grid under the training distribution, and ridge λ = 10⁻³ for both kernels, with no OOD tuning. It does not specify the polynomial kernel, whether the ridge term is λI or λ/n I, or the grid length and seed. The code uses the feature map [1, x], so the polynomial kernel is 1 + x x′ (`eval_table1.py:40-42`), ridge λI with λ = 10⁻³ (`eval_table1.py:20`), and `std` of 4,096 draws from U(−1, 1) with NumPy seed 0 plus 10⁻⁶ (`eval_table1.py:21`; the JSON records bandwidth 0.576063531). The report's list of unspecified details is the right list. "Appendix C explicitly describes `[2:]`" is too strong for the prose on that page. The formula's limits match `[2:]`. The sentence about the first n+1 prediction positions is the ambiguous one.

The Transformer tier uses the Transformer's own MSE and NMSE, the paper's NW value 0.74, and the absolute bars 10⁻⁴ and 5. The preregistration anchors the 0.5 falsification bar to the paper's KRR-RBF 0.230. Our higher KRR changes the local ratio from about 118× to about 50×. It cannot flip Falsified, which would need σ=10 MSE below 0.5.

## C7. Bigaussian arm — WORDING-FIX

Paired `[2:]` σ=10 Transformer MSE is 0.508557, which rounds to 0.51. σ=1 is 3.5219×10⁻⁵. This is an extra run. "Consistent with Table 7" is only a qualitative description.

The saved gaussian config, quoted in `checkpoints.log`, is `data=bigaussian` with bias 0 and scale 1 on both components, `train_steps` 500001. `tasks.py:487-491` and `samplers.py:125-135` draw a 50/50 mask of two Gaussians. With both scales equal to 1 and both biases equal to 0, that mixture is N(0, 1). The report's "N(0, 1) inputs and coefficients" is right for this config. Evaluation still draws Table 1 inputs and scales labels by σ (`eval_table1.py` does not switch the test law). The arm has 500,001 updates against the uniform arm's 500,000.

Rendered PDF p.19 Table 7 trains degree-1 models with inputs and coefficients from U(−a, a), a ∈ {1, 5, 10, 100}, and evaluates inputs from U(−1, 1) and coefficients from U(−σ, σ). The σ=10 column is U(−1, 1) 27.06, U(−5, 5) 1.61, U(−10, 10) 0.49, U(−100, 100) 2092.81. The σ=1 column of the U(−10, 10) row is 0.13.

Both this run and Table 7 change the training law of the inputs and of the coefficients together. The test protocol stays the Table 1 test law. The σ=10 error, 0.509, is far below the uniform-trained cliff (25.85 here, 27.06 in the U(−1, 1) row) and is numerically near the U(−10, 10) cell 0.49. The training law is a unit Gaussian, not that uniform box. At σ=1 the profiles diverge: this run is 3.52×10⁻⁵ and Table 7's U(−10, 10) row is 0.13. Table 7's U(−100, 100) row stays in the thousands at every σ, so "wider support" is not uniformly helpful in the paper either.

Accurate wording: Extra run, not a Table 1 or Table 7 cell. Training inputs and coefficients are N(0, 1). Test inputs stay U(−1, 1) and σ scales the coefficients. Paired σ=10 MSE is 0.509, far below the uniform arm's 25.85 and numerically close to Table 7's U(−10, 10) entry of 0.49, while σ=1 stays near 3.5×10⁻⁵ rather than that row's 0.13.

The uniform rubric is the wrong test for this arm, and the preregistration says so. For the record, paired `[2:]` fails both Falsified (0.509 is above 0.5) and Reproduced (σ=5 is 0.00169, and σ=10 is 0.509). Paired `[3:]` σ=10 is 0.449, which would trip the uniform Falsified bar if someone applied it anyway.

## C8. GPU re-eval — not run

Out of scope for grok. `VERIFY_ICL.md` reserves the one `eval_table1.py` re-run for lj-claude. This check did not launch that script and did not put `state.pt` on a GPU. The CPU load used `map_location=cpu` and read the step counter, the Adam flag, and tensor hashes.

## Verdicts

C1 CONFIRMED, with the eight differences above. C2 CONFIRMED; call the optimizer Adam. C3 CONFIRMED. C4 CONFIRMED. C5 WORDING-FIX: the mechanical tier is Reproduced, and the public sentence has to carry the 3.9× and 4.5% gaps. C6 WORDING-FIX: KRR is 2.10×–8.00× the paper, position 2 does not restore the paper's baseline rows, and the Transformer tier is unchanged. C7 WORDING-FIX: 0.509 at σ=10 is an extra N(0, 1) run, only qualitatively near Table 7. C8 not run.
