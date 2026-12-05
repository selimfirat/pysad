"""Tests for caching and one-way benchmark.py reuse in benchmarks/compare.py."""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

_BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
if str(_BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(_BENCHMARKS))
_SPEC = spec_from_file_location("compare_harness", _BENCHMARKS / "compare.py")
assert _SPEC is not None and _SPEC.loader is not None
compare = module_from_spec(_SPEC)
sys.modules["compare_harness"] = compare
_SPEC.loader.exec_module(compare)

benchmark = compare.benchmark


@pytest.fixture
def compare_env(tmp_path, monkeypatch):
    """Set up an isolated compare.py + benchmark.py test environment."""
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    compare_cache = tmp_path / "compare_cache"
    bench_cache = tmp_path / "bench_cache"
    runtime = {
        "platform": "TestOS",
        "python": "3.13.0",
        "numpy": "2.4.6",
        "scipy": "1.17.1",
        "scikit-learn": "1.9.1",
    }
    lib_versions = {"PySAD": "0.8.0", "River": "0.27.0"}

    monkeypatch.setattr(benchmark, "OUT", out_dir)
    monkeypatch.setattr(benchmark, "DATASETS", ["arrhythmia"])
    monkeypatch.setattr(benchmark, "commit", lambda: "clean123")
    monkeypatch.setattr(benchmark, "_runtime_info", lambda: dict(runtime))
    monkeypatch.setattr(benchmark.Data, "get_data", lambda self, name: (np.zeros((10, 2)), np.zeros(10)))
    monkeypatch.setattr(
        benchmark.Data,
        "metadata",
        staticmethod(lambda name: {"checksum": f"chk-{name}"}),
    )
    monkeypatch.setattr(compare, "installed", lambda: ["PySAD", "River"])
    monkeypatch.setattr(
        compare,
        "LIBRARIES",
        {
            "PySAD": ("pysad", "pysad.models", lambda: {"LODA": lambda X, s: None}),
            "River": ("river", "river.anomaly", lambda: {"LODA": lambda X, s: None}),
        },
    )
    monkeypatch.setattr(compare, "version", lambda dist: {"pysad": lib_versions["PySAD"], "river": lib_versions["River"]}[dist])
    monkeypatch.setattr(compare, "ProcessPoolExecutor", lambda *args, **kwargs: ThreadPoolExecutor(max_workers=1))

    calls: list[tuple[str, str, str]] = []

    def fake_run(job):
        calls.append(job)
        return {
            "key": job,
            "auroc": 0.8 if job[0] == "PySAD" else 0.7,
            "aupr": 0.5,
            "ms_per_point": 0.1 if job[0] == "PySAD" else 0.2,
        }

    monkeypatch.setattr(compare, "run", fake_run)

    def invoke(*extra_args: str) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare.py",
                "--jobs",
                "1",
                "--cache-dir",
                str(compare_cache),
                "--benchmark-cache-dir",
                str(bench_cache),
                *extra_args,
            ],
        )
        compare.main()

    return {
        "out_dir": out_dir,
        "compare_cache": compare_cache,
        "bench_cache": bench_cache,
        "runtime": runtime,
        "lib_versions": lib_versions,
        "calls": calls,
        "invoke": invoke,
    }


def test_compare_cache_hits_and_invalidates_by_library_version_and_runtime(compare_env):
    calls = compare_env["calls"]
    invoke = compare_env["invoke"]
    out_dir = compare_env["out_dir"]

    # First run executes both PySAD and River and populates compare_cache.
    invoke()
    assert sorted(calls) == [("PySAD", "LODA", "arrhythmia"), ("River", "LODA", "arrhythmia")]
    assert not any(compare_env["bench_cache"].glob("*.json"))
    expected_csv = (out_dir / "comparison_river.csv").read_text(encoding="utf-8")

    # Second run hits compare_cache without running any detector.
    calls.clear()
    invoke()
    assert calls == []
    assert (out_dir / "comparison_river.csv").read_text(encoding="utf-8") == expected_csv

    # Bumping River version invalidates only River, keeping PySAD cached.
    compare_env["lib_versions"]["River"] = "0.28.0"
    calls.clear()
    invoke()
    assert calls == [("River", "LODA", "arrhythmia")]

    # Changing NumPy runtime invalidates both.
    compare_env["runtime"]["numpy"] = "2.5.0"
    calls.clear()
    invoke()
    assert sorted(calls) == [("PySAD", "LODA", "arrhythmia"), ("River", "LODA", "arrhythmia")]

    # --no-cache runs everything even when cached.
    calls.clear()
    invoke("--no-cache")
    assert sorted(calls) == [("PySAD", "LODA", "arrhythmia"), ("River", "LODA", "arrhythmia")]


def test_compare_reuses_benchmark_pair_cache_one_way(compare_env):
    bench_cache = compare_env["bench_cache"]
    bench_job = ("arrhythmia", "LODA", compare.SEED, None, False)
    bench_path = benchmark._result_cache_paths([bench_job], bench_cache)[bench_job]
    benchmark._write_cached_result(
        bench_path,
        {
            "dataset": "arrhythmia",
            "detector": "LODA",
            "seed": compare.SEED,
            "auroc": 0.912,
            "aupr": 0.654,
            "ms_per_point": 0.045,
            "commit": "clean123",
        },
    )
    before_files = set(bench_cache.iterdir())

    compare_env["invoke"]()
    # Only River ran; PySAD came from benchmark.py's pair cache.
    assert compare_env["calls"] == [("River", "LODA", "arrhythmia")]
    # One-way: compare.py never writes into benchmark.py's pair cache.
    assert set(bench_cache.iterdir()) == before_files

    with (compare_env["out_dir"] / "comparison_river.csv").open(newline="", encoding="utf-8") as f:
        rows = {row["Detector"]: row for row in csv.DictReader(f)}
    assert rows[":class:`~pysad.models.LODA`"]["Mean AUROC"] == "0.912"
    assert rows[":class:`~pysad.models.LODA`"]["Time per point (ms)"] == "0.04"


def test_compare_reuses_results_csv_only_when_runtime_and_clean_commit_match(compare_env, monkeypatch):
    out_dir = compare_env["out_dir"]
    benchmark.write_csv(
        benchmark._RESULTS_CSV,
        benchmark.RESULT_FIELDS,
        [["arrhythmia", "LODA", "0", "0.888", "0.611", "0.05", "", "clean123"]],
    )
    meta_path = out_dir / "benchmark_meta.json"
    meta_path.write_text(json.dumps({"runtime": dict(compare_env["runtime"])}), encoding="utf-8")

    # Matching runtime and clean commit -> PySAD reuses results.csv; only River runs.
    compare_env["invoke"]()
    assert compare_env["calls"] == [("River", "LODA", "arrhythmia")]
    with (out_dir / "comparison_river.csv").open(newline="", encoding="utf-8") as f:
        rows = {row["Detector"]: row for row in csv.DictReader(f)}
    assert rows[":class:`~pysad.models.LODA`"]["Mean AUROC"] == "0.888"

    # Different runtime (e.g. NumPy 1 vs NumPy 2) -> must NOT reuse results.csv.
    compare_env["runtime"]["numpy"] = "1.26.4"
    compare_env["calls"].clear()
    compare_env["invoke"]()
    assert sorted(compare_env["calls"]) == [
        ("PySAD", "LODA", "arrhythmia"),
        ("River", "LODA", "arrhythmia"),
    ]

    # Dirty commit -> must NOT reuse results.csv even with matching runtime.
    compare_env["runtime"]["numpy"] = json.loads(meta_path.read_text(encoding="utf-8"))["runtime"]["numpy"]
    monkeypatch.setattr(benchmark, "commit", lambda: "clean123-dirty")
    compare_env["calls"].clear()
    compare_env["invoke"]()
    assert ("PySAD", "LODA", "arrhythmia") in compare_env["calls"]


def test_benchmark_pair_cache_separates_runtime_and_ignores_compare_cache(tmp_path, monkeypatch):
    job = ("arrhythmia", "LODA", 0, None, False)
    runtime = {"platform": "TestOS", "python": "3.13.0", "numpy": "2.2.6", "scipy": "1.18.1", "scikit-learn": "1.7.2"}
    monkeypatch.setattr(benchmark, "_runtime_info", lambda: dict(runtime))
    path_a = benchmark._result_cache_paths([job], tmp_path)[job]

    runtime["numpy"] = "2.4.6"
    path_b = benchmark._result_cache_paths([job], tmp_path)[job]
    assert path_a != path_b
    assert str(compare.CACHE_DIR) not in Path(benchmark.__file__).read_text(encoding="utf-8")
