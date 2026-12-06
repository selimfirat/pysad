"""Tests for the unified PySAD Studio & Live SSE Lab Space (spaces/studio)."""

from __future__ import annotations

import ast
import importlib.util
import json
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


def test_studio_live_sse_health_catalog_and_stream():
    """Unified Studio FastAPI server serves Gradio root, /live, health, catalog, upload, and SSE."""
    pytest.importorskip("fastapi")
    pytest.importorskip("gradio")
    from fastapi.testclient import TestClient

    from spaces.studio import server

    client = TestClient(server.app)

    root = client.get("/")
    assert root.status_code == 200

    live_page = client.get("/live")
    assert live_page.status_code == 200
    assert "PySAD Live Streaming Dashboard" in live_page.text

    health = client.get("/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["detectors"] >= 50
    assert h_json["calibrators"] >= 6

    cat = client.get("/api/catalog").json()
    det_names = {d["name"] for d in cat["detectors"]}
    assert {"LODA", "SDOstream", "RSHash"}.issubset(det_names)
    preset_ids = {p["id"] for p in cat["presets"]}
    assert preset_ids == {"spacecraft", "fraud", "aiops", "iot"}

    sc_events = []
    with client.stream(
        "GET",
        "/api/stream?source=spacecraft&detector=HalfSpaceTrees&max_points=120&rate=120",
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: "):
                sc_events.append(json.loads(line[6:]))
                if sc_events[-1]["type"] == "done" or len(sc_events) >= 6:
                    break
    assert sc_events[0]["type"] == "meta"
    assert sc_events[0]["feature_names"][0] == "bus_voltage"

    csv_body = b"cpu,mem,label\n" + b"0.1,0.2,0\n" * 105 + b"9.5,9.8,1\n" * 5
    up = client.post("/api/upload", files={"file": ("sample.csv", csv_body, "text/csv")})
    assert up.status_code == 200
    upload_id = up.json()["upload_id"]

    events = []
    with client.stream(
        "GET",
        f"/api/stream?source=csv&upload_id={upload_id}&detector=LODA&max_points=105&rate=120",
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
                if events[-1]["type"] == "done" or len(events) >= 12:
                    break

    assert events[0]["type"] == "meta"
    point_events = [e for e in events if e["type"] == "point"]
    assert len(point_events) >= 5
    assert 0.0 <= point_events[0]["calibrated_score"] <= 1.0


def test_studio_docker_metadata_cross_links_and_no_em_en_dashes():
    """Studio Space Dockerfile, README, live.html, and Python files follow conventions."""
    dockerfile = (SPACE_DIR / "Dockerfile").read_text(encoding="utf-8")
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    app_py = (SPACE_DIR / "app.py").read_text(encoding="utf-8")
    live_html = (SPACE_DIR / "live.html").read_text(encoding="utf-8")

    assert "useradd -m -u 1000 user" in dockerfile
    assert "7860" in dockerfile
    assert "sdk: docker" in readme
    assert "app_port: 7860" in readme

    for text in (readme, app_py, live_html):
        assert "selimfirat/pysad-space" in text
        assert "selimfirat/pysad-mcp" in text
        for stale in (
            "pysad-benchmark",
            "pysad-playground",
            "huggingface.co/spaces/selimfirat/pysad-live",
        ):
            assert stale not in text

    forbidden = ("\u2014", "&mdash;", "\u2013", "&ndash;")
    for filename in ("README.md", "engine.py", "app.py", "server.py", "live.html"):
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
    _, rows, fig, code = app.evaluate_comparison(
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

    for preset in engine.DOMAIN_PRESETS:
        stream_name, n_pts, dets, cal_name, thresh, cal_win, _, p_rows, p_fig, p_code = (
            app.apply_domain_preset(preset["id"])
        )
        assert stream_name == preset["stream_name"]
        assert n_pts == preset["max_points"]
        assert dets == list(preset["detectors"])
        assert cal_name == preset["calibrator"]
        assert thresh == preset["threshold"]
        assert cal_win == preset["calibrator_window"]
        assert len(p_rows) == len(preset["detectors"])
        assert len(p_fig.data) >= 4
        ast.parse(p_code)
