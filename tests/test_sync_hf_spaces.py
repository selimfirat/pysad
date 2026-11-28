"""Tests for the unified Hugging Face Spaces staging script."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import sync_hf_spaces


def test_stage_all_spaces_creates_complete_bundles(tmp_path: Path):
    """Staging all 5 Spaces produces valid assets, JSON manifests, and wheels."""
    staged = sync_hf_spaces.stage_spaces(
        ["benchmark", "playground", "studio", "live", "mcp"],
        tmp_path,
        skip_jupyterlite=True,
    )
    assert set(staged.keys()) == {"benchmark", "playground", "studio", "live", "mcp"}

    bench_data = json.loads(
        (staged["benchmark"] / "benchmark_data.json").read_text(encoding="utf-8")
    )
    assert len(bench_data["detectors"]) >= 50
    assert (staged["benchmark"] / "index.html").is_file()

    pg_manifest = json.loads((staged["playground"] / "manifest.json").read_text(encoding="utf-8"))
    assert (staged["playground"] / pg_manifest["wheel"]).is_file()
    assert (staged["playground"] / "initial_snapshot.json").is_file()
    assert (staged["playground"] / "data" / "arrhythmia.mat").is_file()
    lab_redirect = staged["playground"] / "lab" / "index.html"
    assert lab_redirect.is_file()
    assert "../notebooks/lab/index.html" in lab_redirect.read_text(encoding="utf-8")

    studio_reqs = (staged["studio"] / "requirements.txt").read_text(encoding="utf-8")
    assert "./pysad-" in studio_reqs
    assert list(staged["studio"].glob("pysad-*.whl"))

    for docker_space in ("live", "mcp"):
        assert (staged[docker_space] / "Dockerfile").is_file()
        assert list((staged[docker_space] / "wheels").glob("pysad-*.whl"))

    for space_name, folder in staged.items():
        readme = (folder / "README.md").read_text(encoding="utf-8")
        for line in readme.splitlines():
            if line.startswith("short_description:"):
                desc = line.split(":", 1)[1].strip()
                assert len(desc) <= 60, f"{space_name} short_description too long: {len(desc)}"
