"""Tests for the Server-Side Live Streaming Dashboard Space (spaces/live)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from spaces.live import server  # noqa: E402

SPACE_DIR = Path(__file__).resolve().parents[1] / "spaces" / "live"


def test_live_space_health_catalog_and_sse_stream():
    """FastAPI server serves health, auto-discovered catalog, SSE frames, and CSV upload."""
    client = TestClient(server.app)

    health = client.get("/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["detectors"] >= 50
    assert h_json["calibrators"] >= 6

    cat = client.get("/api/catalog").json()
    det_names = {d["name"] for d in cat["detectors"]}
    assert {"LODA", "SDOstream", "RSHash"}.issubset(det_names)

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


def test_live_space_docker_and_cross_links():
    """Live Space Dockerfile and metadata follow Hugging Face Docker conventions and link ecosystem."""
    dockerfile = (SPACE_DIR / "Dockerfile").read_text(encoding="utf-8")
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    html = (SPACE_DIR / "index.html").read_text(encoding="utf-8")
    assert "useradd -m -u 1000 user" in dockerfile
    assert "7860" in dockerfile
    assert "sdk: docker" in readme
    assert "https://github.com/selimfirat/pysad" in html
    assert "selimfirat/pysad-benchmark" in html
    assert "selimfirat/pysad-playground" in html
