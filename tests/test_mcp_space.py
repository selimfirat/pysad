"""Tests for the Hosted Remote MCP Server Space (spaces/mcp)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("mcp.server.mcpserver")
pytest.importorskip("starlette")

from starlette.testclient import TestClient

from spaces.mcp import server

SPACE_DIR = Path(__file__).resolve().parents[1] / "spaces" / "mcp"


def test_mcp_space_health_tools_try_and_streamable_http():
    """Hosted MCP Space exposes health, auto-discovered tools, /api/try, and /mcp Streamable HTTP."""
    with TestClient(server.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h = health.json()
        assert h["status"] == "ok"
        assert h["detector_count"] >= 50
        assert h["statistic_count"] >= 10

        tools_resp = client.get("/api/tools").json()
        names = {t["name"] for t in tools_resp["tools"]}
        assert {"pysad_loda", "pysad_adwinmeter", "pysad_explain", "initialize_stream"}.issubset(
            names
        )

        try_res = client.post(
            "/api/try",
            json={
                "name": "pysad_loda",
                "arguments": {"data": [[0.1, 0.2], [0.0, 0.1], [8.0, 9.0]], "fit": True},
            },
        )
        assert try_res.status_code == 200

        blocked_csv = client.post(
            "/api/try",
            json={"name": "initialize_stream", "arguments": {"source": "/etc/passwd.csv"}},
        )
        assert blocked_csv.status_code == 200
        assert blocked_csv.json()["result"]["success"] is False

        # Verify Streamable HTTP /mcp works with the Hugging Face Space Host header.
        mcp_resp = client.post(
            "/mcp",
            headers={
                "Host": "selimfirat-pysad-mcp.hf.space",
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
        )
        assert mcp_resp.status_code == 200
        assert "serverInfo" in mcp_resp.text


def test_mcp_space_docker_and_cross_links():
    """MCP Space Dockerfile, README, and HTML contain HF Docker conventions and ecosystem links."""
    dockerfile = (SPACE_DIR / "Dockerfile").read_text(encoding="utf-8")
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    html = (SPACE_DIR / "index.html").read_text(encoding="utf-8")
    assert "useradd -m -u 1000 user" in dockerfile
    assert "7860" in dockerfile
    assert "sdk: docker" in readme
    assert "https://selimfirat-pysad-mcp.hf.space/mcp" in html
    assert "https://github.com/selimfirat/pysad" in html
    assert "selimfirat/pysad-space" in html
    assert "selimfirat/pysad-studio" in html
    for text in (readme, html):
        for stale in ("pysad-benchmark", "pysad-playground", "pysad-live"):
            assert stale not in text
    forbidden = ("\u2014", "&mdash;", "\u2013", "&ndash;")
    for filename in ("README.md", "index.html", "server.py"):
        content = (SPACE_DIR / filename).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in content, f"Found {tok!r} in {filename}"
