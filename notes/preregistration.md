# ICL Table 1 preregistration

Recorded before inspecting full checkpoint results. These verdicts apply to the **paper-uniform arm** trained on degree-one polynomials with inputs and coefficients from U(−1, 1). The released `bigaussian` arm is a separate comparison with broader training support. Report its metrics alongside the uniform arm without assigning it a Table 1 verdict.

## Primary protocol and sensitivity checks

Use the literal Appendix C slice `[2:]`, with zero-based query positions 2–40, and the default paired draws across σ. Evaluate 100 functions per seed, 64 prompts per function and 41 points per prompt for seeds `42`, `123`, `456`, `789` and `1011`. Report MSE and NMSE at every Table 1 scale. NMSE divides the sum of squared errors by the sum of squared targets over the same scored queries within each seed. Summarize seed-level values with the mean and population standard deviation (`ddof=0`).

Report `[3:]` alongside `[2:]` on the same predictions. Also report an unpaired sensitivity check with fresh functions and prompts per σ. The paper's baseline rows motivate the unpaired check, but its exact Table 1 RNG procedure is unspecified. A possible indexing difference motivates `[3:]`. Keep the primary verdict tied to `[2:]` and the default pairing, and flag any disagreement that changes the interpretation.

## Verdict tiers for the uniform arm

Compare the Transformer at σ=1, 5 and 10 with the published Table 1 MSE and Table 4 NMSE. The paper's Transformer reference MSEs are `9e-6`, `4.29` and `27.06`. Its NMSEs are `2.05e-5`, `0.37` and `0.65`. The paper's KRR-RBF MSEs at σ=5 and 10 are `0.057` and `0.230`. The `0.5` threshold at σ=10 is anchored to that published `0.230`, independent of our KRR implementation. [Paper v4, Tables 1, 3 and 4](https://arxiv.org/html/2502.03503v4)

| Verdict | Predeclared rule |
| --- | --- |
| **Reproduced** | MSE at σ=1 is at most `1e-4`. At σ=5 it exceeds the paper's NW-RBF `0.74`, and at σ=10 it exceeds `5`, well above the paper's NW-RBF `2.75`. NMSE rises from σ=1 through 5 to 10 and reaches at least `0.3`. The paper check gives roughly `15–45` as an expected σ=10 MSE range. |
| **Partial / gray zone** | Near-zero MSE at σ=1 with σ=10 MSE in `[0.5, 5]` is the explicit gray zone. Also use this tier for completed runs with mixed evidence, such as MSE below `0.5` at σ=10 alongside substantial error at σ=5, or high shifted MSE with weak NMSE growth. State which criteria held. |
| **Falsified** | MSE below `0.5` at σ=10 **and** σ=5 MSE within one order of magnitude of the paper's KRR-RBF value (`≤0.57`), or a converged uniform run with σ=1 MSE above `1e-4`. In either case report the NMSE profile and whether it supports the raw-MSE interpretation. |

Apply these rules to complete evaluation runs. If σ=1 MSE is high, check the training loss curve and completed updates for convergence before assigning the in-distribution falsification verdict. An interrupted or visibly undertrained checkpoint leaves that verdict pending.

The paper's `27.1 ± 2.3` at σ=10 describes evaluation-seed spread for one trained checkpoint. Our uniform arm likewise uses one training seed (`42`). Evaluation-seed spread measures sensitivity to held-out draws only. The paper reports σ=10 MSE between about `27` and `36` across degree-one runs or tables, so regard the stated ~`15–40` range as rough context. A single checkpoint cannot measure training-seed variability. [Independent full-paper check, section 4](../../../paper_debate/verify/icl_paper_agy.md)
