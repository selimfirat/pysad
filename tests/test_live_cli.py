import builtins
import json
import signal
import sys
import time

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


def test_detector_help_lists_every_discovered_detector() -> None:
    help_text = build_parser().format_help()

    for detector_name in available_detectors():
        assert detector_name in help_text
    assert "pysad-live --list-detectors" in help_text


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


def _run_terminal_csv(tmp_path, csv_text: str, *extra_args: str) -> tuple[int, list[dict]]:
    csv_path = tmp_path / "stream.csv"
    csv_path.write_text(csv_text, encoding="utf-8")
    log_path = tmp_path / "alerts.jsonl"
    prev_sigint, prev_sigterm = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    try:
        argv = ["--source", str(csv_path), "--refresh-rate", "0", "--log-file", str(log_path)]
        rc = main([*argv, *extra_args])
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
    entries = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln]
    return rc, entries


def test_main_terminal_dashboard_csv_target_and_timestamp(tmp_path) -> None:
    csv_text = "ts,f1,f2,target\n2026-01-01T00:00:00Z,1.0,2.0,0\n2026-01-01T00:01:00Z,3.0,4.0,1\n"
    rc, entries = _run_terminal_csv(
        tmp_path, csv_text, "--csv-target", "target", "--csv-timestamp", "ts", "--detector", "loda"
    )
    assert rc == 0
    assert len(entries) == 2
    assert entries[0]["features"] == [1.0, 2.0] and entries[0]["label"] == 0
    assert entries[1]["features"] == [3.0, 4.0] and entries[1]["label"] == 1
    assert "timestamp" in entries[0]


def test_main_terminal_dashboard_keyboard_interrupt_flushes_and_closes_log(
    tmp_path, monkeypatch
) -> None:
    log_path = tmp_path / "alerts.jsonl"
    real_open = builtins.open
    opened_handles = []

    def tracking_open(file, *args, **kwargs):
        handle = real_open(file, *args, **kwargs)
        if str(file) == str(log_path):
            opened_handles.append(handle)
        return handle

    monkeypatch.setattr(builtins, "open", tracking_open)
    monkeypatch.setattr(time, "sleep", lambda _s: (_ for _ in ()).throw(KeyboardInterrupt))

    rc, entries = _run_terminal_csv(
        tmp_path, "f1,f2\n1.0,2.0\n3.0,4.0\n5.0,6.0\n", "--detector", "loda"
    )
    assert rc == 0
    assert len(opened_handles) == 1
    assert opened_handles[0].closed and opened_handles[0].encoding.lower() == "utf-8"
    assert len(entries) == 1 and entries[0]["features"] == [1.0, 2.0]


def test_main_terminal_dashboard_signal_stops_stream(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda _s: signal.raise_signal(signal.SIGTERM))
    rc, entries = _run_terminal_csv(
        tmp_path, "f1,f2\n1.0,2.0\n3.0,4.0\n5.0,6.0\n", "--detector", "loda"
    )
    assert rc == 0
    assert len(entries) == 1 and entries[0]["features"] == [1.0, 2.0]


def test_main_web_returns_error_when_server_import_fails(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "pysad.live.server", None)
    assert main(["--web"]) == 1
    assert "Web dashboard requires additional dependencies" in capsys.readouterr().err


@pytest.mark.parametrize("attr", ["detector_kwargs", "calibrator_kwargs"])
def test_kwargs_default_to_empty_dict(attr: str) -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert getattr(args, attr) == {}


@pytest.mark.parametrize(
    ("flag", "attr", "raw", "expected"),
    [
        ("--detector-kwargs", "detector_kwargs", '{"num_bins": 20}', {"num_bins": 20}),
        ("--calibrator-kwargs", "calibrator_kwargs", '{"window_size": 50}', {"window_size": 50}),
    ],
)
def test_kwargs_accept_valid_json_objects(
    flag: str, attr: str, raw: str, expected: dict[str, object]
) -> None:
    parser = build_parser()
    args = parser.parse_args([flag, raw])
    parsed = getattr(args, attr)
    assert isinstance(parsed, dict)
    assert parsed == expected


@pytest.mark.parametrize("flag", ["--detector-kwargs", "--calibrator-kwargs"])
@pytest.mark.parametrize("raw", ["{not-json", ""])
def test_kwargs_reject_malformed_json(flag: str, raw: str, capsys) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([flag, raw])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert flag in err
    assert "Invalid JSON object" in err


@pytest.mark.parametrize("flag", ["--detector-kwargs", "--calibrator-kwargs"])
@pytest.mark.parametrize("raw", ["[]", '"string"', "123", "true", "null"])
def test_kwargs_reject_non_object_json(flag: str, raw: str, capsys) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([flag, raw])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert flag in err
    assert "Expected a JSON object" in err


@pytest.mark.parametrize("flag", ["--detector-kwargs", "--calibrator-kwargs"])
@pytest.mark.parametrize("raw", ['{"value": NaN}', '{"value": Infinity}', '{"value": -Infinity}'])
def test_kwargs_reject_non_standard_json_constants(flag: str, raw: str, capsys) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([flag, raw])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert flag in err
    assert "non-standard constant" in err


def test_main_json_output_accepts_detector_and_calibrator_kwargs(tmp_path, capsys) -> None:
    path = tmp_path / "stream.csv"
    path.write_text("f1,f2\n1.0,2.0\n3.0,4.0\n", encoding="utf-8")
    argv = [
        "--source",
        str(path),
        "--detector",
        "loda",
        "--detector-kwargs",
        '{"num_bins": 5}',
        "--calibrator",
        "conformal",
        "--calibrator-kwargs",
        '{"window_size": 10}',
        "--json-output",
    ]
    assert main(argv) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2


def test_main_json_output_reads_stdin(monkeypatch, capsys) -> None:
    import io

    raw = (
        '{"host": "api-1", "cpu": 0.3, "lat": 12.0}\n{"host": "api-1", "cpu": 0.9, "lat": 250.0}\n'
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(raw))
    assert main(["--source", "-", "--detector", "loda", "--json-output"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["features"] == [0.3, 12.0]
    assert lines[1]["features"] == [0.9, 250.0]


def test_main_stdin_bounded_detector_requires_explicit_bounds(monkeypatch) -> None:
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO("0.1,0.2\n0.3,0.4\n"))
    with pytest.raises(ValueError, match="cannot pre-scan stdin"):
        main(["--source", "-", "--detector", "half_space_trees", "--json-output"])


def test_main_stdin_bounded_detector_accepts_explicit_bounds(monkeypatch, capsys) -> None:
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO("0.1,0.2\n0.3,0.4\n"))
    rc = main(
        [
            "--source",
            "-",
            "--detector",
            "half_space_trees",
            "--detector-kwargs",
            '{"feature_mins": [0.0, 0.0], "feature_maxes": [1.0, 1.0]}',
            "--json-output",
        ]
    )
    assert rc == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2
