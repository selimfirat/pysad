"""Gradio lab for PySAD that discovers detectors, calibrators, and drift monitors at startup."""

from __future__ import annotations

from typing import Any

import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import pysad

try:
    from spaces.studio import engine
except ImportError:
    import engine  # Deployed standalone at Hugging Face Space root.

_GRADIO_MAJOR = int(gr.__version__.split(".", 1)[0])
_DETECTOR_COLORS = ("#00757a", "#5c6bc0", "#c26d1f")

CUSTOM_CSS = """
.pysad-header {
  padding: 1rem 1.25rem;
  border-bottom: 1px solid #b8c7c7;
  background: #f2f4f2;
  margin-bottom: 0.75rem;
}
.pysad-header h1 { margin: 0 0 0.25rem 0; color: #0d1b22; font-size: 1.35rem; font-weight: 700; }
.pysad-header p { margin: 0; color: #475a63; font-size: 0.9rem; }
.pysad-links { margin-top: 0.5rem; font-size: 0.85rem; }
.pysad-links a { color: #00757a; font-weight: 600; text-decoration: none; margin-right: 1rem; }
"""


def _read_csv_upload(csv_file: Any) -> bytes | None:
    if isinstance(csv_file, (bytes, bytearray)):
        return bytes(csv_file)
    return None


def _fmt(v: float | None) -> str:
    return f"{v:.3f}" if v is not None else "n/a"


def evaluate_comparison(
    stream_name: str,
    csv_file: Any,
    num_points: int,
    detectors: list[str],
    calibrator_name: str,
    threshold: float,
    calibrator_window: int,
    primary_feature: str | None,
) -> tuple[str, list[list[Any]], go.Figure, str]:
    """Run selected detectors and build metrics table, Plotly chart, and pipeline code."""
    csv_bytes = _read_csv_upload(csv_file) if stream_name == engine.STREAM_CSV else None
    if stream_name == engine.STREAM_CSV and csv_bytes is None:
        return "Upload a CSV file to run.", [], go.Figure(), "# Upload a CSV file."
    res = engine.run_comparison(
        stream_name=stream_name,
        detectors=detectors or engine.DEFAULT_DETECTORS,
        calibrator_name=calibrator_name,
        threshold=float(threshold),
        calibrator_window=int(calibrator_window),
        max_points=int(num_points),
        csv_data=csv_bytes,
        primary_feature_name=primary_feature,
    )
    rows = [
        [
            tr.display_name,
            _fmt(tr.auroc),
            _fmt(tr.aupr),
            int(tr.alerts.sum()),
            _fmt(tr.precision),
            _fmt(tr.recall),
            f"{tr.us_per_point:,.1f}",
            f"{tr.points_per_second:,.0f}",
        ]
        for tr in res.traces
    ]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.55, 0.45]
    )
    x_axis = (
        res.stream.timestamps
        if res.stream.timestamps is not None
        else list(range(res.stream.num_points))
    )
    for i in range(min(4, res.stream.num_features)):
        fig.add_trace(
            go.Scatter(
                x=x_axis, y=res.stream.X[:, i], mode="lines", name=res.stream.feature_names[i]
            ),
            row=1,
            col=1,
        )
    for idx, tr in enumerate(res.traces):
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=tr.calibrated_scores,
                mode="lines",
                name=tr.display_name,
                line={"color": _DETECTOR_COLORS[idx % len(_DETECTOR_COLORS)], "width": 2},
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=res.threshold, line_dash="dash", line_color="#e63946", row=2, col=1)
    fig.update_layout(
        template="plotly_white", height=540, margin={"l": 45, "r": 20, "t": 30, "b": 35}
    )
    return res.status_note, rows, fig, res.pipeline_code


def apply_domain_preset(
    preset_id: str,
) -> tuple[str, int, list[str], str, float, int, str, list[list[Any]], go.Figure, str]:
    """Load a 1-click real-world domain preset and immediately run comparison evaluation."""
    preset = engine.DOMAIN_PRESETS_BY_ID[preset_id]
    status, rows, fig, code = evaluate_comparison(
        stream_name=preset["stream_name"],
        csv_file=None,
        num_points=int(preset["max_points"]),
        detectors=list(preset["detectors"]),
        calibrator_name=preset["calibrator"],
        threshold=float(preset["threshold"]),
        calibrator_window=int(preset["calibrator_window"]),
        primary_feature=preset["primary_feature"],
    )
    return (
        preset["stream_name"],
        int(preset["max_points"]),
        list(preset["detectors"]),
        preset["calibrator"],
        float(preset["threshold"]),
        int(preset["calibrator_window"]),
        status,
        rows,
        fig,
        code,
    )


def evaluate_explain(
    detector_name: str, stream_name: str, inspect_step: int
) -> tuple[str, go.Figure]:
    """Run `explain_partial` on the selected detector and plot feature contributions."""
    out = engine.run_explainability(
        detector_name=detector_name,
        stream_name=stream_name,
        inspect_step=int(inspect_step),
    )
    fig = go.Figure(
        go.Bar(
            x=out["contributions"],
            y=out["feature_names"],
            orientation="h",
            marker_color="#00757a",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title=f"{out['detector']}.explain_partial() at step {out['step']} (raw score {out['raw_score']:.3f})",
        height=380,
        margin={"l": 110, "r": 20, "t": 45, "b": 35},
    )
    return f"Top contributing feature at step {out['step']}: **{out['top_feature']}**.", fig


def evaluate_drift(
    meter_name: str, base_detector: str, num_points: int
) -> tuple[str, go.Figure, str]:
    """Run DriftAdaptiveDetector with the chosen drift meter against a static baseline."""
    out = engine.run_drift_experiment(
        meter_name=meter_name,
        base_detector_name=base_detector,
        num_points=int(num_points),
    )
    x_axis = list(range(out["stream"].num_points))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x_axis, y=out["static_scores"], mode="lines", name=f"Static {base_detector}")
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=out["adaptive_scores"],
            mode="lines",
            name=f"DriftAdaptiveDetector ({meter_name})",
            line={"color": "#00757a"},
        )
    )
    for step in out["drift_steps"][:15]:
        fig.add_vline(x=step, line_dash="dot", line_color="#e63946")
    fig.update_layout(
        template="plotly_white", height=400, margin={"l": 45, "r": 20, "t": 35, "b": 35}
    )
    summary = (
        f"Static {base_detector} AUROC: **{out['static_auroc']:.3f}** | "
        f"DriftAdaptiveDetector ({meter_name}) AUROC: **{out['adaptive_auroc']:.3f}** | "
        f"Drifts signaled: {len(out['drift_steps'])}"
    )
    return summary, fig, out["code"]


def _build_theme() -> gr.themes.Base:
    return gr.themes.Default(
        primary_hue="teal", neutral_hue="slate", radius_size=gr.themes.sizes.radius_none
    )


def build_demo() -> gr.Blocks:
    """Build the Gradio interface for PySAD Studio."""
    blocks_kwargs: dict[str, Any] = {"title": "PySAD Gradio Lab"}
    if _GRADIO_MAJOR < 6:
        blocks_kwargs["theme"] = _build_theme()
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            f"""
            <div class="pysad-header">
              <h1>PySAD Studio &amp; Live SSE Lab (v{pysad.__version__})</h1>
              <p>Discovers {len(engine.ALL_DETECTORS)} streaming detectors, {len(engine.ALL_CALIBRATORS)} calibrators, {len(engine.EXPLAINABLE_DETECTORS)} explainable detectors, and {len(engine.ALL_DRIFT_METERS)} drift monitors from PySAD.</p>
              <div class="pysad-links">
                <a href="https://github.com/selimfirat/pysad" target="_blank">GitHub</a>
                <a href="https://pysad.readthedocs.io/en/stable/" target="_blank">Documentation</a>
                <a href="https://huggingface.co/spaces/selimfirat/pysad-space" target="_blank">PySAD Space</a>
                <a href="https://selimfirat-pysad-space.static.hf.space/?tab=selector" target="_blank">Choosing Anomaly Detector</a>
                <a href="https://selimfirat-pysad-space.static.hf.space/?tab=datasets" target="_blank">Datasets</a>
                <a href="./live" target="_blank">Live SSE Dashboard</a>
                <a href="https://huggingface.co/spaces/selimfirat/pysad-mcp" target="_blank">MCP Server</a>
              </div>
            </div>
            """,
            padding=True,
        )

        with gr.Tabs():
            with gr.Tab("Detector Comparison & Calibration"):
                gr.Markdown(
                    "**1-click real-world presets:** load realistic telemetry, recommended detectors, calibration, and a copyable Python pipeline."
                )
                preset_buttons: list[tuple[str, gr.Button]] = []
                with gr.Row():
                    for preset in engine.DOMAIN_PRESETS:
                        preset_buttons.append((preset["id"], gr.Button(preset["title"], size="sm")))
                with gr.Row():
                    with gr.Column(scale=4):
                        stream_dd = gr.Dropdown(
                            label="Stream",
                            choices=engine.STREAM_CHOICES,
                            value=engine.STREAM_SYNTHETIC,
                        )
                        csv_file = gr.File(
                            label="Upload CSV (optional)", file_types=[".csv"], type="binary"
                        )
                        num_points = gr.Slider(
                            label="Stream points", minimum=400, maximum=3000, step=100, value=1200
                        )
                        detectors_dd = gr.Dropdown(
                            label="Detectors (select 1 to 3 from all PySAD models)",
                            choices=engine.ALL_DETECTORS,
                            value=engine.DEFAULT_DETECTORS,
                            multiselect=True,
                        )
                        cal_dd = gr.Dropdown(
                            label="Probability Calibrator",
                            choices=engine.ALL_CALIBRATORS,
                            value="ConformalProbabilityCalibrator",
                        )
                        threshold_sl = gr.Slider(
                            label="Alert threshold",
                            minimum=0.90,
                            maximum=0.999,
                            step=0.001,
                            value=0.985,
                        )
                        cal_win_sl = gr.Slider(
                            label="Calibrator window", minimum=100, maximum=1000, step=50, value=350
                        )
                        run_btn = gr.Button("Run Evaluation", variant="primary")
                    with gr.Column(scale=8):
                        status_md = gr.Markdown("Ready.")
                        metrics_df = gr.Dataframe(
                            row_count=1,
                            headers=[
                                "Detector",
                                "AUROC",
                                "AUPR",
                                "Alerts",
                                "Precision",
                                "Recall",
                                "us / pt",
                                "pts / s",
                            ],
                            interactive=False,
                        )
                        stream_plot = gr.Plot(label="Stream & Calibrated Scores")
                        code_box = gr.Code(label="Reproducible PySAD Pipeline", language="python")

                run_btn.click(
                    fn=evaluate_comparison,
                    inputs=[
                        stream_dd,
                        csv_file,
                        num_points,
                        detectors_dd,
                        cal_dd,
                        threshold_sl,
                        cal_win_sl,
                        gr.State(None),
                    ],
                    outputs=[status_md, metrics_df, stream_plot, code_box],
                )
                for preset_id, preset_btn in preset_buttons:
                    preset_btn.click(
                        fn=lambda pid=preset_id: apply_domain_preset(pid),
                        inputs=[],
                        outputs=[
                            stream_dd,
                            num_points,
                            detectors_dd,
                            cal_dd,
                            threshold_sl,
                            cal_win_sl,
                            status_md,
                            metrics_df,
                            stream_plot,
                            code_box,
                        ],
                    )
                demo.load(
                    fn=evaluate_comparison,
                    inputs=[
                        stream_dd,
                        csv_file,
                        num_points,
                        detectors_dd,
                        cal_dd,
                        threshold_sl,
                        cal_win_sl,
                        gr.State(None),
                    ],
                    outputs=[status_md, metrics_df, stream_plot, code_box],
                )

            with gr.Tab("Feature Attribution"):
                with gr.Row():
                    exp_det = gr.Dropdown(
                        label="Explainable Detector",
                        choices=engine.EXPLAINABLE_DETECTORS,
                        value="LODA",
                    )
                    exp_stream = gr.Dropdown(
                        label="Multivariate Stream",
                        choices=[
                            engine.STREAM_SYNTHETIC,
                            engine.STREAM_SPACECRAFT,
                            engine.STREAM_FRAUD,
                            engine.STREAM_AIOPS,
                            engine.STREAM_IOT,
                            engine.STREAM_ARRHYTHMIA,
                            engine.STREAM_CREDITCARD,
                        ],
                        value=engine.STREAM_SYNTHETIC,
                    )
                    exp_step = gr.Slider(
                        label="Inspect step t", minimum=50, maximum=1000, step=1, value=288
                    )
                    exp_btn = gr.Button("Compute Attribution", variant="primary")
                exp_md = gr.Markdown("")
                exp_plot = gr.Plot(label="Feature Attribution")
                exp_btn.click(
                    fn=evaluate_explain,
                    inputs=[exp_det, exp_stream, exp_step],
                    outputs=[exp_md, exp_plot],
                )

            with gr.Tab("Concept Drift Monitoring"):
                with gr.Row():
                    meter_dd = gr.Dropdown(
                        label="Drift Monitor", choices=engine.ALL_DRIFT_METERS, value="ADWINMeter"
                    )
                    drift_det_dd = gr.Dropdown(
                        label="Base Detector",
                        choices=["LODA", "HalfSpaceTrees", "RSHash"],
                        value="LODA",
                    )
                    drift_pts = gr.Slider(
                        label="Stream points", minimum=600, maximum=2400, step=100, value=1200
                    )
                    drift_btn = gr.Button("Run Drift Comparison", variant="primary")
                drift_md = gr.Markdown("")
                drift_plot = gr.Plot(label="Static vs. DriftAdaptiveDetector")
                drift_code = gr.Code(label="Reproducible Drift Pipeline", language="python")
                drift_btn.click(
                    fn=evaluate_drift,
                    inputs=[meter_dd, drift_det_dd, drift_pts],
                    outputs=[drift_md, drift_plot, drift_code],
                )

            with gr.Tab("Live SSE Stream"):
                gr.Markdown(
                    "Stream prequential scores point by point over Server-Sent Events (SSE), inject `+6 sigma` spikes mid-stream, and copy the matching `pysad-live` CLI flags. "
                    "[Open Live SSE Dashboard in a full tab](./live)."
                )
                gr.HTML(
                    '<iframe src="./live" title="PySAD Live Streaming Dashboard" '
                    'style="width:100%;height:780px;border:1px solid #b8c7c7;border-radius:8px;"></iframe>',
                    padding=True,
                )

    return demo


if __name__ == "__main__":
    launch_kwargs: dict[str, Any] = {}
    if _GRADIO_MAJOR >= 6:
        launch_kwargs["theme"] = _build_theme()
        launch_kwargs["css"] = CUSTOM_CSS
    build_demo().launch(**launch_kwargs)
