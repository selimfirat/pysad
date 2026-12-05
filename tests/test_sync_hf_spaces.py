"""Tests for the unified Hugging Face Spaces staging script."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import sync_hf_spaces


def test_stage_all_spaces_creates_complete_bundles(tmp_path: Path):
    """Staging all 3 Spaces produces valid assets, JSON manifests, and wheels."""
    staged = sync_hf_spaces.stage_spaces(
        ["space", "studio", "mcp"],
        tmp_path,
        skip_jupyterlite=True,
    )
    assert set(staged.keys()) == {"space", "studio", "mcp"}

    bench_data = json.loads((staged["space"] / "benchmark_data.json").read_text(encoding="utf-8"))
    assert len(bench_data["detectors"]) >= 50
    expected_nbs = sorted(p.name for p in (sync_hf_spaces.REPO_ROOT / "examples").glob("*.ipynb"))
    assert sorted(nb["path"] for nb in bench_data["notebooks"]) == expected_nbs
    assert (staged["space"] / "index.html").is_file()

    space_manifest = json.loads((staged["space"] / "manifest.json").read_text(encoding="utf-8"))
    assert (staged["space"] / space_manifest["wheel"]).is_file()
    sw_js = (staged["space"] / "sw.js").read_text(encoding="utf-8")
    assert "__CACHE_VERSION__" not in sw_js
    assert "pysad-space-v1" not in sw_js
    assert Path(space_manifest["wheel"]).stem in sw_js
    assert (staged["space"] / "initial_snapshot.json").is_file()
    assert (staged["space"] / "data" / "arrhythmia.mat").is_file()
    lab_redirect = staged["space"] / "lab" / "index.html"
    assert lab_redirect.is_file()
    assert "../notebooks/lab/index.html" in lab_redirect.read_text(encoding="utf-8")

    studio_reqs = (staged["studio"] / "requirements.txt").read_text(encoding="utf-8")
    assert "gradio" in studio_reqs
    assert "--hash=sha256:" in studio_reqs
    assert "./wheels/pysad-" in studio_reqs
    assert (staged["studio"] / "live.html").is_file()
    assert (staged["studio"] / "server.py").is_file()

    assert (staged["studio"] / "Dockerfile").is_file()
    assert list((staged["studio"] / "wheels").glob("pysad-*.whl"))
    assert (staged["mcp"] / "Dockerfile").is_file()
    assert list((staged["mcp"] / "wheels").glob("pysad-*.whl"))
    mcp_reqs = (staged["mcp"] / "requirements.txt").read_text(encoding="utf-8")
    assert "--hash=sha256:" in mcp_reqs
    assert "./wheels/pysad-" in mcp_reqs

    for space_name, folder in staged.items():
        readme = (folder / "README.md").read_text(encoding="utf-8")
        for line in readme.splitlines():
            if line.startswith("short_description:"):
                desc = line.split(":", 1)[1].strip()
                assert len(desc) <= 60, f"{space_name} short_description too long: {len(desc)}"
