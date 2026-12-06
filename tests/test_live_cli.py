import json

import pytest

from pysad.live.cli import build_parser, main
from pysad.live.terminal import available_calibrators, available_detectors
from pysad.version import __version__


def test_build_parser_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["--source", "synthetic"])
    assert args.source == "synthetic"
    assert args.max_points is None
    assert args.web is False
    assert args.json_output is False
    assert args.detector == "loda"
    assert args.calibrator == "conformal"
    assert args.list_calibrators is False
    assert args.threshold == 0.95
    assert args.port == 8080
    assert args.host == "127.0.0.1"


def test_main_version_prints_package_version(capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])

    assert exc_info.value.code == 0
    assert capsys.readouterr().out == f"{__version__}\n"


def test_main_list_detectors_prints_detector_names(capsys) -> None:
    assert main(["--list-detectors"]) == 0

    detector_names = capsys.readouterr().out.splitlines()
    assert detector_names == available_detectors()
    assert "LODA" in detector_names
    assert "HalfSpaceTrees" in detector_names


def test_main_list_calibrators_prints_calibrator_names(capsys) -> None:
    assert main(["--list-calibrators"]) == 0

    calibrator_names = capsys.readouterr().out.splitlines()
    assert calibrator_names == available_calibrators()
    assert "ConformalProbabilityCalibrator" in calibrator_names
    assert "SPOTProbabilityCalibrator" in calibrator_names


def test_main_json_output_emits_one_valid_line_per_point(tmp_path, capsys) -> None:
    path = tmp_path / "stream.csv"
    path.write_text("f1,f2\n1.0,2.0\n3.0,4.0\n5.0,6.0\n", encoding="utf-8")
    argv = [
        "--source",
        str(path),
        "--max-points",
        "3",
        "--detector",
        "loda",
        "--calibrator",
        "conformal",
        "--json-output",
    ]
    assert main(argv) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 3
    for index, line in enumerate(lines):
        payload = json.loads(line)
        assert payload["step"] == index
        assert {
            "step",
            "features",
            "score",
            "calibrated_score",
            "lower_bound",
            "upper_bound",
            "alert",
            "label",
        } <= set(payload)
        assert isinstance(payload["features"], list)
        assert isinstance(payload["alert"], bool)


def test_main_json_output_half_space_trees_with_target(tmp_path, capsys):
    path = tmp_path / "labeled.csv"
    path.write_text("a,b,y\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")
    argv = [
        "--source",
        str(path),
        "--csv-target",
        "y",
        "--detector",
        "half_space_trees",
        "--calibrator",
        "spot",
        "--json-output",
    ]
    assert main(argv) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["features"] == [1.0, 2.0] and first["label"] == 0
    assert second["features"] == [3.0, 4.0] and second["label"] == 1
    assert {"step", "features", "score", "calibrated_score", "alert", "label"} <= set(second)


def test_main_json_output_csv_timestamp_and_numeric_target(tmp_path, capsys):
    path = tmp_path / "timed.csv"
    path.write_text(
        "ts,f1,f2,target\n2026-01-01T00:00:00Z,1.0,2.0,0\n2026-01-01T00:01:00Z,3.0,4.0,1\n",
        encoding="utf-8",
    )
    argv = [
        "--source",
        str(path),
        "--csv-target",
        "3",
        "--csv-timestamp",
        "ts",
        "--detector",
        "loda",
        "--json-output",
    ]
    assert main(argv) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2
    payload = json.loads(lines[1])
    assert payload["features"] == [3.0, 4.0]
    assert payload["label"] == 1


def test_main_terminal_dashboard_with_log_file(tmp_path):
    csv_path = tmp_path / "stream.csv"
    csv_path.write_text("f1,f2\n1.0,2.0\n3.0,4.0\n", encoding="utf-8")
    log_path = tmp_path / "alerts.jsonl"

    rc = main(
        [
            "--source",
            str(csv_path),
            "--detector",
            "half_space_trees",
            "--refresh-rate",
            "0",
            "--log-file",
            str(log_path),
        ]
    )
    assert rc == 0
    entries = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln]
    assert len(entries) == 2
    assert {"step", "features", "score", "calibrated_score", "alert"} <= set(entries[0])


def test_main_web_dispatches_to_run_server(monkeypatch):
    from pysad.live import server

    called = {}
    monkeypatch.setattr(
        server,
        "run_server",
        lambda args: called.update({"port": args.port, "host": args.host}) or 0,
    )
    assert main(["--web", "--port", "9191", "--host", "0.0.0.0"]) == 0
    assert called == {"port": 9191, "host": "0.0.0.0"}
