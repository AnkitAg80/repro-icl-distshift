"""Standalone Gradio Space for the ICL reproduction."""

import os

import gradio as gr
from matplotlib.figure import Figure

from results import GAUSSIAN, METHODS, comparison, comparison_notes, gaussian_note, public_verdict, read_data, report, score
from run_repro import quick_run


def mse_plot(uniform):
    paper = read_data("paper.json")["mse"]
    scales = uniform["config"]["scales"]
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    colors = {"transformer": "#3730a3", "krr_poly": "#b45309", "krr_rbf": "#0f766e", "nw_rbf": "#be185d"}
    for method, color in colors.items():
        label = METHODS[method]
        axes.plot(scales, [score(uniform, method, s) for s in scales], color=color, marker="o", label=f"Uniform · {label}")
        axes.plot(scales, paper[method], color=color, linestyle="--", alpha=0.75)
    axes.set(xlabel="Coefficient scale σ", ylabel="Mean squared error", yscale="log", xticks=scales)
    axes.grid(True, axis="y", alpha=0.22)
    axes.legend(ncols=2, loc="upper left", fontsize=9)
    return figure


def sensitivity_rows():
    rows = []
    for arm, label in (("uniform", "Uniform"), ("gaussian", f"bigaussian · {GAUSSIAN}")):
        for sampling in ("paired", "unpaired"):
            result = report(arm, sampling)
            for scale in result["config"]["scales"]:
                metrics = [f"{score(result, 'transformer', scale, metric, start):.5g}"
                           for start in (2, 3) for metric in ("mse", "nmse")]
                rows.append([label, sampling, scale, *metrics])
    return rows


def present(headers, rows):
    return gr.Dataframe(
        value=[[name, *(f"{value:.5g}" for value in values)] for name, *values in rows],
        headers=headers, datatype="str",
        interactive=False, wrap=True,
    )


def make_app():
    uniform = report()
    quick = read_data("quick.json")
    with gr.Blocks(title="ICL Table 1 reproduction", analytics_enabled=False) as demo:
        gr.Markdown("# ICL under coefficient shift\n\n" + public_verdict(data_prefix=None))
        with gr.Tab("Paper vs. reproduction"):
            gr.Markdown(
                "The uniform arm tests the paper's degree-one claim. The horizontal axis scales the test coefficients. "
                "Solid lines show our paired results, and dashed lines show the paper. "
                "Least squares is near numerical precision and appears in the MSE table."
            )
            gr.Plot(mse_plot(uniform), label="MSE across coefficient scales")
            gr.Markdown("### Table 1 · MSE")
            present(*comparison(uniform, "mse"))
            gr.Markdown("### Table 4 · Transformer NMSE")
            present(*comparison(uniform, "nmse"))
            gr.Markdown(comparison_notes())
        with gr.Tab("Sensitivity and extra arm"):
            gr.Markdown(
                "The primary slice starts at position 2. The alternate slice drops that position. "
                "The unpaired evaluation resamples functions and prompts across coefficient scales."
            )
            gr.Markdown(gaussian_note())
            gr.Dataframe(
                headers=["Training arm", "Draws", "σ", "MSE [2:]", "NMSE [2:]", "MSE [3:]", "NMSE [3:]"],
                value=sensitivity_rows(), datatype=["str", "str", "number", *(["str"] * 4)], interactive=False, wrap=True,
            )
        with gr.Tab("Re-run"):
            gr.Markdown(
                f"The CPU check evaluates {quick['functions']} functions with {quick['prompts']} prompts per "
                "function using the final uniform weights. It compares the fresh draw with the full committed run."
            )
            run = gr.Button("Run quick CPU evaluation", variant="primary")
            output = gr.Markdown()
            run.click(quick_run, outputs=output, api_name="quick", concurrency_limit=1)
    return demo


if __name__ == "__main__":
    host = "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"
    make_app().queue(max_size=4).launch(server_name=host, share=False, theme=gr.themes.Soft())
