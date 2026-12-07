import json

import pytest

from pysad.evaluation import export_report


def _write_and_read(tmp_path, format):
    path = tmp_path / f"report.{format}"
    results = {"AUROC": 0.95, "AUPR": 0.49, "Undefined": None}
    export_report(
        results=results,
        path=path,
        format=format,
        model="LODA",
        postprocessor="ConformalProbabilityCalibrator",
        dataset="cardio",
    )
    return path.read_text(encoding="utf-8")


def test_export_report_json(tmp_path):
    text = _write_and_read(tmp_path, "json")
    document = json.loads(text)
    assert document == {
        "metadata": {
            "model": "LODA",
            "postprocessor": "ConformalProbabilityCalibrator",
            "dataset": "cardio",
        },
        "results": {"AUROC": 0.95, "AUPR": 0.49, "Undefined": None},
    }


def test_export_report_csv(tmp_path):
    text = _write_and_read(tmp_path, "csv")
    lines = text.strip().splitlines()
    assert lines[0] == "model,postprocessor,dataset,metric,value"
    assert "LODA,ConformalProbabilityCalibrator,cardio,AUROC,0.95" in lines
    assert "LODA,ConformalProbabilityCalibrator,cardio,AUPR,0.49" in lines
    assert "LODA,ConformalProbabilityCalibrator,cardio,Undefined," in lines


def test_export_report_markdown(tmp_path):
    text = _write_and_read(tmp_path, "markdown")
    assert "# Evaluation Report" in text
    assert "| Metric | Value |" in text
    assert "| AUROC | 0.95 |" in text
    assert "| Undefined |  |" in text
    assert "| model | LODA |" in text


def test_export_report_creates_parent_directories(tmp_path):
    path = tmp_path / "sub" / "dir" / "report.json"
    export_report(results={"AUROC": 0.5}, path=path)
    assert path.exists()


def test_export_report_rejects_unknown_format(tmp_path):
    with pytest.raises(ValueError):
        export_report(results={"AUROC": 0.5}, path=tmp_path / "r.txt", format="xml")


@pytest.mark.parametrize(
    ("suffix", "format"),
    [
        (".json", "json"),
        (".csv", "csv"),
        (".md", "markdown"),
        (".markdown", "markdown"),
        (".MD", "markdown"),
    ],
)
def test_export_report_auto_matches_explicit_format(tmp_path, suffix, format):
    results = {"AUROC": 0.5}
    auto_path = tmp_path / f"auto{suffix}"
    explicit_path = tmp_path / f"explicit{suffix}"
    export_report(results=results, path=auto_path, format="auto")
    export_report(results=results, path=explicit_path, format=format)
    assert auto_path.read_text(encoding="utf-8") == explicit_path.read_text(encoding="utf-8")


def test_export_report_auto_rejects_unknown_suffix(tmp_path):
    path = tmp_path / "sub" / "report.txt"
    with pytest.raises(ValueError, match="suffix"):
        export_report(results={"AUROC": 0.5}, path=path, format="auto")
    assert not path.parent.exists()


def test_export_report_explicit_format_ignores_suffix(tmp_path):
    path = tmp_path / "report.csv"
    export_report(results={"AUROC": 0.5}, path=path, format="json")
    assert json.loads(path.read_text(encoding="utf-8"))["results"] == {"AUROC": 0.5}
