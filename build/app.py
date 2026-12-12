"""Explore coefficient shift and inspect a prediction from the trained model."""

import os
from threading import Lock

import gradio as gr
from matplotlib.figure import Figure
import numpy as np

from cpu_model import uniform_model
from eval_table1 import baseline_predictions
from results import GAUSSIAN, METHODS, comparison_notes, gaussian_note, public_verdict, published, read_data, report, score


PAPER = read_data("paper.json")
RUNS = {arm: report(arm) for arm in ("uniform", "gaussian")}
SCALES = tuple(RUNS["uniform"]["config"]["scales"])
ARMS = [("Paper setup · uniform", "uniform"), (f"bigaussian · {GAUSSIAN}", "gaussian")]
COLORS = {
    "transformer": "#3730a3", "least_squares": "#475569", "krr_poly": "#b45309",
    "krr_rbf": "#0f766e", "nw_rbf": "#be185d",
}
HEADERS = ["Method", "Our MSE", "Paper MSE", "Our NMSE", "Paper NMSE"]
LIVE_LOCK = Lock()
CSS = """
.gradio-container { max-width: 1120px !important; margin: auto !important; }
#scale-ticks { display: grid; grid-template-columns: repeat(6, 1fr); text-align: center; }
#scale-ticks > span { color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
#coefficient-slider input[type="number"] { display: none; }
"""


def selected_scale(index):
    if not isinstance(index, (int, float)) or not 0 <= index < len(SCALES) or index != int(index):
        raise gr.Error("Choose one of the evaluated coefficient scales.")
    return SCALES[int(index)]


def format_value(value):
    return "—" if value is None else f"{value:.5g}"


def position_figure(result, scale):
    positions = result["positions"]
    series = result["per_position_mse"]["summary"][str(scale)]
    figure = Figure(figsize=(6.4, 4.1), layout="constrained")
    main, small = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for method, label in METHODS.items():
        axes = small if method == "least_squares" else main
        axes.plot(positions, series[method]["mean"], label=label, color=COLORS[method], linewidth=1.7)
    for axes in (main, small):
        axes.set_yscale("log")
        axes.grid(axis="y", alpha=0.2)
        axes.legend(loc="best", fontsize=8)
    main.set(ylabel="Query MSE")
    small.set(xlabel="Query position", ylabel="LS MSE")
    return figure


def explore(index, arm):
    scale = selected_scale(index)
    if arm not in RUNS:
        raise gr.Error("Choose one of the two training arms.")
    result = RUNS[arm]
    rows = [
        [label, *(format_value(value) for metric in ("mse", "nmse") for value in (
            score(result, method, scale, metric), published(PAPER, method, scale, metric),
        ))]
        for method, label in METHODS.items()
    ]
    training = "uniform" if arm == "uniform" else f"bigaussian · {GAUSSIAN}"
    return f"### σ = {scale} · {training}", rows, position_figure(result, scale)


def live_example(index):
    scale = selected_scale(index)
    config = RUNS["uniform"]["config"]
    rng = np.random.default_rng(config["seeds"][0])
    slope, intercept = scale * rng.uniform(-1, 1, 2)
    inputs = rng.uniform(-1, 1, (1, config["points_per_prompt"])).astype(np.float32)
    labels = slope * inputs.astype(np.float64) + intercept
    with LIVE_LOCK:
        predictions = uniform_model()(inputs, labels)[0, 2:]
        least_squares = baseline_predictions(inputs.astype(np.float64), labels)["least_squares"][0]
    figure = Figure(figsize=(6.4, 3.5), layout="constrained")
    axes = figure.subplots()
    domain = np.array([-1, 1])
    axes.plot(domain, slope * domain + intercept, color="#111827", label="True line")
    axes.scatter(inputs[0, 2:], least_squares, facecolors="none", edgecolors=COLORS["least_squares"], label="Least squares")
    axes.scatter(inputs[0, 2:], predictions, s=16, color=COLORS["transformer"], label="Transformer")
    axes.set(xlabel="Input x", ylabel="Prediction / target y", title=f"Uniform checkpoint · one fresh prompt at σ = {scale}")
    axes.legend(loc="best", fontsize=8)
    axes.grid(alpha=0.18)
    return figure


def make_app():
    uniform_model()
    initial, rows, figure = explore(0, "uniform")
    with gr.Blocks(title="ICL coefficient shift explainer", analytics_enabled=False) as demo:
        gr.Markdown(
            "# In-context learning under coefficient shift\n\n"
            "Each prompt gives examples from a line. Move σ to widen the range of possible slopes and "
            "intercepts. The inputs stay in the same range. NMSE measures error relative to the target energy."
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                arm = gr.Radio(ARMS, value="uniform", label="Training arm")
                index = gr.Slider(0, len(SCALES) - 1, value=0, step=1, label="Coefficient scale σ", elem_id="coefficient-slider")
                gr.HTML('<div id="scale-ticks">' + "".join(f"<span>{value}</span>" for value in SCALES) + "</div>")
                selection = gr.Markdown(initial)
                scores = gr.Dataframe(headers=HEADERS, value=rows, datatype="str", interactive=False, wrap=True)
                gr.Markdown("Paper columns refer to the uniform experiment. A dash marks an unpublished cell.")
            with gr.Column(scale=1, min_width=320):
                curve = gr.Plot(figure, label="Error by query position")
        gr.on([index.change, arm.change], explore, [index, arm], [selection, scores, curve], api_name="explore")
        with gr.Accordion("Try a live prompt", open=False):
            gr.Markdown("This example uses the uniform checkpoint. At each query, least squares and the Transformer see only the earlier examples.")
            button = gr.Button("Draw a prompt at this scale", variant="primary")
            prediction_plot = gr.Plot(label="Predictions on one line")
            button.click(live_example, index, prediction_plot, api_name="live", queue=False)
        with gr.Accordion("What the reproduction shows", open=False):
            gr.Markdown(public_verdict(data_prefix=None) + "\n\n" + comparison_notes() + "\n\n" + gaussian_note())
    return demo


if __name__ == "__main__":
    host = "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"
    make_app().queue(max_size=8).launch(server_name=host, share=False, theme=gr.themes.Soft(), css=CSS)
