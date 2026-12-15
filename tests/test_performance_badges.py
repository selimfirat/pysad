"""Performance badges report measurements and detector input types."""

import json

from scripts import generate_performance_badges as badges


def test_badges_report_median_throughput_and_separate_detector_counts(tmp_path, monkeypatch):
    results = tmp_path / "results.csv"
    results.write_text("ms_per_point\n1\n2\n4\n", encoding="utf-8")
    memory = tmp_path / "memory.csv"
    memory.write_text("growth_kb\n0.2\n0.7\n0.3\n", encoding="utf-8")
    monkeypatch.setattr(badges, "MEMORY_RESULTS", memory)
    monkeypatch.setattr(badges, "RESULTS", results)
    monkeypatch.setattr(badges, "OUT_DIR", tmp_path / "badges")
    monkeypatch.setattr(
        badges.models,
        "__all__",
        [
            "ChangeFinder",
            "HTM",
            "LODA",
            "MIDAS",
            "ModelEnsemble",
            "NullModel",
            "PerfectModel",
            "RandomModel",
            "StreamPipeline",
        ],
    )

    badges.main()

    generated = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in badges.OUT_DIR.glob("*.json")
    }
    assert set(generated) == {
        "throughput.json",
        "memory.json",
        "univariate_detectors.json",
        "multivariate_detectors.json",
    }
    assert generated["throughput.json"]["label"] == "median throughput"
    assert generated["throughput.json"]["message"] == "500 points/s"
    assert generated["univariate_detectors.json"]["label"] == "univariate detectors"
    assert generated["univariate_detectors.json"]["message"] == "2"
    assert generated["multivariate_detectors.json"]["label"] == "multivariate detectors"
    assert generated["multivariate_detectors.json"]["message"] == "2"

    assert generated["memory.json"]["label"] == "max memory growth"
    assert generated["memory.json"]["message"] == "0.7 KiB"


def test_memory_growth_formatting_precision() -> None:
    assert badges._format_memory_growth(0.046875) == "0.05 KiB"
    assert badges._format_memory_growth(0.0042) == "0.004 KiB"
    assert badges._format_memory_growth(0.0) == "0.0 KiB"
    assert badges._format_memory_growth(0.3) == "0.3 KiB"
