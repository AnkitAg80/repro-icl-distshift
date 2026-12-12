"""Read the static results without importing the model or training stack."""

import json
from math import ceil
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
METHODS = {
    "transformer": "Transformer",
    "least_squares": "Least squares",
    "krr_poly": "KRR (Poly)",
    "krr_rbf": "KRR (RBF)",
    "nw_rbf": "NW (RBF)",
}
GAUSSIAN = "extra run, not a paper claim"


def read_data(filename):
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def report(arm="uniform", sampling="paired"):
    return read_data(f"{arm}-{sampling}.json")


def score(result, method, scale, metric="mse", start=2):
    if metric == "mse":
        summary = result["summary"] if start == 2 else result["mse_from_3"]["summary"]
    else:
        summary = result["nmse" if start == 2 else "nmse_from_3"]["summary"]
    key = scale if scale in summary else str(scale)
    return summary[key][method]["mean"]


def published(paper, method, scale, metric="mse"):
    values = paper[metric].get(method)
    return None if values is None else values[paper["scales"].index(scale)]


def public_verdict(data_prefix="data"):
    paper = read_data("paper.json")
    paired = report()
    unpaired = report(sampling="unpaired")
    weights = read_data("weights.json")["uniform"]
    interval = paper["table3_sigma10"]
    m1, m10 = (score(paired, "transformer", s) for s in (1, 10))
    n1, n5, n10 = (score(paired, "transformer", s, "nmse") for s in (1, 5, 10))
    p1 = published(paper, "transformer", 1)

    def below(result):
        gaps = [100 * (1 - score(result, "transformer", s) / published(paper, "transformer", s)) for s in (2, 3, 5)]
        return f"{min(gaps):.0f}–{max(gaps):.0f}%"

    paper_nmse = ", ".join(f"{published(paper, 'transformer', s, 'nmse'):g}" for s in (1, 5, 10))
    return (
        f"**{read_data('verdict.json')['label']}**\n\n"
        f"One independently trained degree-one checkpoint (U(−1,1) training, "
        f"{weights['completed_updates']:,} updates, single training seed) has near-zero in-distribution "
        f"error (σ=1 MSE {m1:.2g}, about {m1 / p1:.0f}× the paper's {p1:g}). Error rises sharply with "
        f"σ to {m10:.2f} at σ=10, inside the paper's {interval['mean']:g} ± {interval['std']:g}. "
        f"NMSE rises {n1:.2g} → {n5:.2f} → {n10:.2f} at σ=1, 5, 10 (paper {paper_nmse}). "
        f"At σ=2, 3, and 5, MSE is {below(paired)} below the paper with paired draws and "
        f"{below(unpaired)} below with fresh per-σ draws. "
        f"[Paper Tables 1, 3 and 4]({paper['arxiv']})"
        + (f" · [Paired evaluation]({data_prefix}/uniform-paired.json) · "
           f"[Unpaired evaluation]({data_prefix}/uniform-unpaired.json)" if data_prefix else
           " · Source: the committed paired and unpaired evaluation JSONs.")
    )


def comparison_notes():
    paper = read_data("paper.json")
    uniform = report()
    krr = [
        score(uniform, method, s) / published(paper, method, s)
        for method in ("krr_poly", "krr_rbf") for s in paper["scales"]
    ]
    nw_gap = max(abs(score(uniform, "nw_rbf", s) / published(paper, "nw_rbf", s) - 1) for s in paper["scales"])
    anchor = published(paper, "krr_rbf", 10)
    ours = score(uniform, "transformer", 10) / anchor
    paper_ratio = published(paper, "transformer", 10) / anchor
    rbf_slice = score(uniform, "krr_rbf", 10, start=3) / anchor
    return (
        f"At σ=10 our Transformer MSE is about {ours:.0f}× the paper's published KRR-RBF "
        f"({anchor:.3f}). The paper's own ratio is about {paper_ratio:.0f}×. "
        f"[Paper Table 1]({paper['arxiv']}#S3.T1)\n\n"
        f"The paired KRR rows are roughly {min(krr):.0f}–{max(krr):.0f}× the paper's. "
        f"NW is within about {10 * ceil(10 * nw_gap)}%. The authors released no KRR or NW "
        "baseline code. Appendix C leaves the polynomial kernel formula, ridge normalization and "
        "bandwidth-grid size and seed unspecified. Dropping position 2 changes the baselines without "
        "reconciling all rows. At σ=10 KRR-Poly falls below the published value and KRR-RBF remains "
        f"about {rbf_slice:.1f}× the paper's. [Appendix C]({paper['arxiv']}#A3)"
    )


def gaussian_note():
    paper = read_data("paper.json")
    extra = report("gaussian")
    m1, m7, m10 = (score(extra, "transformer", s) for s in (1, 7, 10))
    wide = " and ".join(f"{value:g}" for value in paper["table7_sigma1"].values())
    return (
        f"**{GAUSSIAN.capitalize()}.** The released configuration trains inputs and coefficients "
        f"on N(0,1) instead of U(−1,1). On the same test protocol it stays accurate through σ=7 "
        f"(MSE {m7:.3f}) and reaches {m10:.2f} at σ=10. This points in the same direction as Appendix G.3 "
        "Table 7's finding that wider training support delays degradation. The comparison is not "
        "like-for-like because both training distributions change and unbounded Gaussian tails differ "
        f"from widening a uniform range. It keeps σ=1 accurate ({m1:.2g} versus Table 7's {wide}). "
        "σ > 10 was not tested, so this shows a later collapse, not immunity. "
        "Reproducing Table 1 requires replacing the released configuration with "
        f"U(−1,1). Table 7 is paper-reported, not reproduced by us. [Paper Table 7]({paper['arxiv']}#A7.T7)"
    )


def verification_note(report_dir="data/verification"):
    evidence = read_data("verification.json")
    checks = ", ".join(f"{name} ([{path}]({report_dir}/{path}))" for name, path in evidence["reports"].items())
    continuity = " → ".join(f"{step:,}" for step in evidence["uniform_continuity"])
    return (
        f"Three independent checkers from distinct model families confirmed the protocol and the "
        f"Reproduced tier. {checks}. The reports will also appear in the agent-trace dataset.\n\n"
        f"The seed-{evidence['gpu_recheck_seed']} paired GPU re-run was bit-identical across all stored metrics, "
        f"methods and positions. The training logs and Adam step counters confirm continuity across the three "
        f"sessions ({continuity} updates)."
    )


def comparison(result, metric):
    paper = read_data("paper.json")
    scales = result["config"]["scales"]
    headers = ["Source / method", *(f"σ={s}" for s in scales)]
    rows = []
    for method, name in METHODS.items():
        if method in paper[metric]:
            rows.append([f"Paper · {name}", *paper[metric][method]])
        if metric == "mse" or method == "transformer":
            rows.append([f"Uniform · {name}", *(score(result, method, s, metric) for s in scales)])
    return headers, rows


def markdown_table(headers, rows):
    def line(items):
        return "| " + " | ".join(f"{item:.5g}" if isinstance(item, float) else str(item) for item in items) + " |"

    return "\n".join((line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)))
