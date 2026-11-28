"""Tests for the PySAD Full Gradio Lab Space (spaces/studio)."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import pysad.models
from spaces.studio import engine

SPACE_DIR = Path(__file__).resolve().parents[1] / "spaces" / "studio"


def test_studio_auto_discovers_detectors_calibrators_and_drift_meters():
    """Studio engine auto-discovers all streaming detectors, calibrators, and all 10 drift meters."""
    expected_detectors = {
        name
        for name in pysad.models.__all__
        if getattr(getattr(pysad.models, name), "_is_detector", True)
        and name != "ZeroShotEmbeddingDetector"
    }
    assert set(engine.ALL_DETECTORS) == expected_detectors
    assert "ConformalProbabilityCalibrator" in engine.ALL_CALIBRATORS
    assert len(engine.ALL_DRIFT_METERS) == 10
    assert "LODA" in engine.EXPLAINABLE_DETECTORS


def test_studio_comparison_explainability_and_drift_experiments():
    """Comparison, graph-edge MIDAS, explainability, and drift experiments run cleanly."""
    comp = engine.run_comparison(
        stream_name=engine.STREAM_SYNTHETIC,
        detectors=["LocalOutlierProbability", "SDOstream", "LODA"],
        calibrator_name="ConformalProbabilityCalibrator",
        max_points=300,
    )
    assert len(comp.traces) == 3
    for tr in comp.traces:
        assert np.all(np.isfinite(tr.calibrated_scores))
    ast.parse(comp.pipeline_code)

    edge_res = engine.run_comparison(
        stream_name=engine.STREAM_GRAPH_EDGES,
        detectors=["MIDAS"],
        max_points=300,
    )
    assert len(edge_res.traces) == 1
    assert np.all(np.isfinite(edge_res.traces[0].calibrated_scores))

    exp = engine.run_explainability(detector_name="LODA", max_points=300, inspect_step=200)
    assert len(exp["contributions"]) == 4

    for meter in ("ADWINMeter", "PageHinkleyMeter", "DDMMeter"):
        drift = engine.run_drift_experiment(
            meter_name=meter, base_detector_name="LODA", num_points=400
        )
        assert 0.0 <= drift["adaptive_auroc"] <= 1.0
        ast.parse(drift["code"])


def test_studio_metadata_and_no_em_en_dashes():
    """Studio Space README declares sdk: gradio and files avoid em/en dashes."""
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert "sdk: gradio" in readme
    assert "app_file: app.py" in readme
    forbidden = ("\u2014", "&mdash;", "\u2013", "&ndash;")
    for filename in ("README.md", "engine.py", "app.py"):
        text = (SPACE_DIR / filename).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in text, f"Found {tok!r} in {filename}"


def test_studio_gradio_app_builds_and_evaluates_if_installed():
    """When Gradio/Plotly are installed, Studio build_demo() and callbacks run cleanly."""
    if importlib.util.find_spec("gradio") is None or importlib.util.find_spec("plotly") is None:
        pytest.skip("gradio/plotly not installed")

    from spaces.studio import app

    demo = app.build_demo()
    assert demo is not None
    status, rows, fig, code = app.evaluate_comparison(
        stream_name=engine.STREAM_SYNTHETIC,
        csv_file=None,
        num_points=300,
        detectors=["LODA", "SDOstream"],
        calibrator_name="ConformalProbabilityCalibrator",
        threshold=0.985,
        calibrator_window=150,
        primary_feature=None,
    )
    assert len(rows) == 2
    assert len(fig.data) >= 4
    ast.parse(code)
