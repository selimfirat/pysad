import re
from io import StringIO

import numpy as np
import pytest

from pysad.live.terminal import (
    TerminalConfig,
    TerminalDashboard,
    compute_conformal_bounds,
    compute_feature_bounds,
    create_data_stream,
    get_calibrator,
    get_detector,
)
from pysad.transform.probability_calibration import (
    ConformalProbabilityCalibrator,
    ConformalTSFMCalibrator,
    SPOTProbabilityCalibrator,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _render_single_step(
    *,
    width: int = 100,
    detector_name: str = "LODA",
    calibrator_name: str = "Conformal",
    calibrated_score: float = 0.42,
    threshold: float = 0.95,
) -> str:
    buf = StringIO()
    dashboard = TerminalDashboard(config=TerminalConfig(width=width), output=buf)
    dashboard.state.detector_name = detector_name
    dashboard.state.calibrator_name = calibrator_name
    dashboard.state.threshold = threshold
    dashboard.update(
        feature_vector=np.array([0.1, -0.2]),
        score=1.0,
        calibrated_score=calibrated_score,
        alert=calibrated_score > threshold,
    )
    dashboard.render()
    return _ANSI_RE.sub("", buf.getvalue())


def test_render_shows_score_line_when_not_alert() -> None:
    rendered = _render_single_step(calibrated_score=0.42, threshold=0.95)
    assert "Score:" in rendered
    assert "0.4200" in rendered
    assert "ALERT" not in rendered


def test_render_shows_alert_badge_when_above_threshold() -> None:
    rendered = _render_single_step(calibrated_score=0.98, threshold=0.95)
    assert "Score:" in rendered
    assert "0.9800" in rendered
    assert "ALERT" in rendered


@pytest.mark.parametrize(
    ("width", "detector_name"),
    [(120, "LODA"), (60, "OnlineIsolationForest")],
)
def test_render_header_box_aligned(width: int, detector_name: str) -> None:
    rendered = _render_single_step(width=width, detector_name=detector_name)
    header_lines = rendered.splitlines()[:3]
    assert len(header_lines) == 3
    assert header_lines[0].startswith("╔") and header_lines[0].endswith("╗")
    assert header_lines[1].startswith("║") and header_lines[1].endswith("║")
    assert header_lines[2].startswith("╚") and header_lines[2].endswith("╝")
    lengths = {len(line) for line in header_lines}
    assert len(lengths) == 1
    assert next(iter(lengths)) >= width
    if width == 120:
        assert len(header_lines[0]) == 120


def test_csv_stream_uses_custom_delimiter_and_no_header(tmp_path):
    path = tmp_path / "stream.csv"
    path.write_text("1;2;3\n4;5;6\n", encoding="utf-8")

    rows = list(create_data_stream(str(path), delimiter=";", has_header=False))

    assert [list(x) for x, _ in rows] == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def test_csv_stream_skips_header_row_by_default(tmp_path):
    path = tmp_path / "stream.csv"
    path.write_text("a,b,c\n1,2,3\n4,5,6\n", encoding="utf-8")

    rows = list(create_data_stream(str(path)))

    assert [list(x) for x, _ in rows] == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def test_csv_stream_respects_max_points(tmp_path):
    path = tmp_path / "stream.csv"
    path.write_text("h1,h2\n1,2\n3,4\n5,6\n", encoding="utf-8")

    rows = list(create_data_stream(str(path), max_points=2))

    assert [list(x) for x, _ in rows] == [[1.0, 2.0], [3.0, 4.0]]


def test_terminal_dashboard_ribbon_labels_trimming_and_cleanup():
    buf = StringIO()
    cfg = TerminalConfig(width=60, history_length=3, show_labels=True, show_ribbon=True)
    dash = TerminalDashboard(config=cfg, output=buf)
    dash.start_timer()
    dash.set_metadata("LODA", "Conformal", threshold=0.8, feature_names=["cpu", "mem"])
    for step in range(5):
        dash.update(
            feature_vector=np.array([0.1 * step, 1.0 - 0.1 * step]),
            score=float(step),
            calibrated_score=min(0.99, 0.2 * step),
            lower_bound=0.1 * step,
            upper_bound=min(1.0, 0.2 * step + 0.3),
            alert=step == 4,
            label=1 if step == 4 else 0,
        )
    dash.cleanup()

    cleaned = _ANSI_RE.sub("", buf.getvalue())
    assert len(dash.state.scores) == 3
    assert "Ribbon:" in cleaned
    assert "Labels:" in cleaned
    assert "cpu" in cleaned


def test_terminal_sparkline_and_conformal_bounds_variants():
    buf = StringIO()
    dash = TerminalDashboard(config=TerminalConfig(width=40), output=buf)
    assert dash._render_sparkline([], 5) == "     "

    dash.update(feature_vector=np.array([2.0]), score=0.2, calibrated_score=0.2)
    assert "●" in _ANSI_RE.sub("", buf.getvalue())

    dash.update(feature_vector=np.array([2.0]), score=0.2, calibrated_score=0.2)
    dash.update(feature_vector=np.array([3.0]), score=0.5, calibrated_score=0.5)
    dash.update(feature_vector=np.array([1.0]), score=0.1, calibrated_score=0.1)
    assert "▄" in _ANSI_RE.sub("", buf.getvalue())

    conformal = ConformalProbabilityCalibrator(window_size=20)
    assert compute_conformal_bounds(conformal, 1.0) == (0.0, 1.0)
    for v in range(1, 15):
        conformal.fit_transform_partial(float(v))
    lo, hi = compute_conformal_bounds(conformal, 5.0)
    assert lo <= hi

    spot = SPOTProbabilityCalibrator(num_init=3, depth=5)
    assert compute_conformal_bounds(spot, 1.0) == (0.0, 1.0)
    for v in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        spot.fit_transform_partial(v)
    s_lo, s_hi = compute_conformal_bounds(spot, 0.3)
    assert s_lo <= s_hi

    tsfm = ConformalTSFMCalibrator(alpha=0.1, gamma=0.05, window_size=10)
    tsfm.fit_transform_partial(0.5)
    t_lo, t_hi = compute_conformal_bounds(tsfm, 0.5)
    assert t_lo <= t_hi

    from types import SimpleNamespace

    assert compute_conformal_bounds(SimpleNamespace(threshold_=0.75), 0.5) == (0.0, 0.75)
    assert compute_conformal_bounds(object(), 0.5) == (0.0, 1.0)


def test_terminal_stream_bounds_and_factories(tmp_path):
    csv_path = tmp_path / "labeled.csv"
    csv_path.write_text("f1,f2,label\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")
    rows = list(create_data_stream(str(csv_path), label_column=2))
    assert rows[0][1] == 0 and rows[1][1] == 1

    fmins, fmaxs = compute_feature_bounds(str(csv_path), label_column=2)
    np.testing.assert_allclose(fmins, [1.0, 2.0])
    np.testing.assert_allclose(fmaxs, [3.0, 4.0])

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("f1,f2\n", encoding="utf-8")
    efmins, efmaxs = compute_feature_bounds(str(empty_csv))
    np.testing.assert_allclose(efmins, [-10.0])
    np.testing.assert_allclose(efmaxs, [10.0])

    with pytest.raises(ValueError, match="Unknown data source"):
        list(create_data_stream("nonexistent_source"))

    det = get_detector("half_space_trees", feature_mins=fmins, feature_maxes=fmaxs, random_state=0)
    assert det.__class__.__name__ == "HalfSpaceTrees"
    with pytest.raises(ValueError, match="Unknown detector"):
        get_detector("unknown_detector")

    cal = get_calibrator("conformal", window_size=10)
    assert cal.__class__.__name__ == "ConformalProbabilityCalibrator"
    with pytest.raises(ValueError, match="Unknown calibrator"):
        get_calibrator("unknown_calibrator")


def test_create_data_stream_resolves_target_and_timestamp_columns(tmp_path):
    csv_path = tmp_path / "telemetry.csv"
    csv_path.write_text(
        "ts,f1,f2,target\n2026-01-01T00:00:00Z,1.0,2.0,0\n2026-01-01T00:01:00Z,3.0,4.0,1\n",
        encoding="utf-8",
    )
    rows = list(create_data_stream(str(csv_path), target_column="target", timestamp_column="ts"))
    assert len(rows) == 2
    np.testing.assert_allclose(rows[0][0], [1.0, 2.0])
    assert rows[0][1] == 0
    np.testing.assert_allclose(rows[1][0], [3.0, 4.0])
    assert rows[1][1] == 1

    with pytest.raises(ValueError, match="Unknown CSV column"):
        create_data_stream(str(csv_path), target_column="missing")

    no_hdr = tmp_path / "no_header.csv"
    no_hdr.write_text("100,1.5,2.5,1\n", encoding="utf-8")
    no_hdr_rows = list(
        create_data_stream(str(no_hdr), has_header=False, target_column="3", timestamp_column="0")
    )
    np.testing.assert_allclose(no_hdr_rows[0][0], [1.5, 2.5])
    assert no_hdr_rows[0][1] == 1

    with pytest.raises(ValueError, match="requires has_header=True"):
        create_data_stream(str(no_hdr), has_header=False, target_column="label")


def test_dashboard_accepts_update_and_metadata_objects():
    from pysad.live.terminal import DashboardMetadata, DashboardUpdate

    buf = StringIO()
    dash = TerminalDashboard(config=TerminalConfig(history_length=2, max_features=1), output=buf)
    dash.set_metadata(DashboardMetadata("Detector", "Calibrator", 0.5, ["cpu", "mem"]))
    for value in [0.25, 0.5, 0.75]:
        dash.update(
            DashboardUpdate(
                feature_vector=np.array([value, -value]),
                score=value * 2,
                calibrated_score=value,
                lower_bound=value,
                upper_bound=value,
                alert=value > 0.5,
                label=int(value > 0.5),
            )
        )
    rendered = _ANSI_RE.sub("", buf.getvalue())
    assert "Detector + Calibrator" in rendered
    assert "Threshold: 0.500" in rendered
    assert "cpu" in rendered
    assert "mem" not in rendered
    assert dash.state.step == 3
    assert dash.state.feature_values == [[0.5, -0.5], [0.75, -0.75]]
    assert dash.state.scores == [1.0, 1.5]
    assert dash.state.calibrated_scores == [0.5, 0.75]
    assert dash.state.lower_bounds == [0.5, 0.75]
    assert dash.state.upper_bounds == [0.5, 0.75]
    assert dash.state.alerts == [False, True]
    assert dash.state.labels == [0, 1]


def test_dashboard_hides_optional_sections_and_restores_cursor():
    from pysad.live.terminal import HIDE_CURSOR, SHOW_CURSOR

    buf = StringIO()
    dash = TerminalDashboard(
        config=TerminalConfig(show_labels=False, show_ribbon=False), output=buf
    )
    dash.render()
    empty = _ANSI_RE.sub("", buf.getvalue())
    assert "Score:" not in empty
    assert "⚪" not in empty
    dash.set_metadata("Detector")
    for _ in range(2):
        dash.update(np.array([1.0]), lower_bound=0.0, upper_bound=1.0, label=1)
    dash.cleanup()
    rendered = _ANSI_RE.sub("", buf.getvalue())
    assert "Score:" in rendered
    assert "0.0000" in rendered
    assert "Labels:" not in rendered
    assert "Ribbon:" not in rendered
    assert buf.getvalue().count(HIDE_CURSOR) == 1
    assert buf.getvalue().endswith(SHOW_CURSOR + "\n")


def test_dashboard_history_strip_uses_last_twenty_labels():
    buf = StringIO()
    dash = TerminalDashboard(output=buf)
    for step in range(23):
        dash.update(np.array([1.0]), label=int(step < 3), alert=step < 3)
    rendered = _ANSI_RE.sub("", buf.getvalue())
    alert_line = [
        line for line in rendered.splitlines() if "Alerts:" in line and "Points:" not in line
    ][-1]
    label_line = [line for line in rendered.splitlines() if "Labels:" in line][-1]
    assert "(0/20)" in alert_line
    assert "(0/20)" in label_line
    assert alert_line.count("⚪") == 20
    assert label_line.count("⚪") == 20


def test_synthetic_stream_matches_seeded_generator():
    from pysad.utils import generate_stream

    rows = list(create_data_stream("synthetic", max_points=240, num_features=3, random_state=4))
    expected_X, expected_y = generate_stream(num_instances=240, num_features=3, random_state=4)
    np.testing.assert_array_equal(np.array([x for x, _ in rows]), expected_X)
    assert [label for _, label in rows] == expected_y.tolist()
    assert all(type(label) is int for _, label in rows)


@pytest.mark.parametrize("source", ["nyc_taxi", "arrhythmia", "creditcard"])
@pytest.mark.parametrize("labeled", [True, False])
@pytest.mark.parametrize("max_points", [None, 2])
def test_named_streams_load_features_and_labels(monkeypatch, source, labeled, max_points):
    from pysad.utils import Data

    features = np.array([[10.0, 1.0, 2.0], [20.0, 3.0, 4.0], [30.0, 5.0, 6.0]])
    labels = np.array([0, 1, 0]) if labeled else None
    paths = {
        "nyc_taxi": "nab/realKnownCause/nyc_taxi.csv",
        "arrhythmia": "arrhythmia.mat",
        "creditcard": "creditcard/creditcard.arff",
    }

    def load_data(self, name, download):
        assert name == paths[source]
        assert download is True
        return features, labels

    monkeypatch.setattr(Data, "get_data", load_data)
    rows = list(create_data_stream(source, max_points=max_points))
    expected = features[:, 1:] if source == "nyc_taxi" else features
    np.testing.assert_array_equal(np.array([x for x, _ in rows]), expected[:max_points])
    expected_labels = [0, 1, 0] if labeled else [None, None, None]
    assert [label for _, label in rows] == expected_labels[:max_points]


@pytest.mark.parametrize("column", [-1, 3, "3"])
def test_csv_rejects_columns_outside_row(tmp_path, column):
    path = tmp_path / "stream.csv"
    path.write_text("time,value,label\n0,1,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="out of range"):
        create_data_stream(str(path), target_column=column)


def test_csv_explicit_columns_override_target_and_timestamp(tmp_path):
    path = tmp_path / "stream.csv"
    path.write_text("time,a,b,label\n100,2,3,1\n", encoding="utf-8")
    rows = list(
        create_data_stream(
            str(path),
            feature_columns=(2,),
            label_column=3,
            target_column="unused",
            timestamp_column="time",
        )
    )
    np.testing.assert_array_equal(rows[0][0], [3.0])
    assert rows[0][1] == 1


def test_empty_csv_with_column_options_yields_no_rows(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    assert list(create_data_stream(str(path), timestamp_column=0, target_column=1)) == []


def test_feature_bounds_use_only_requested_sample(tmp_path):
    path = tmp_path / "stream.csv"
    path.write_text("a,b\n2,8\n4,6\n-100,100\n", encoding="utf-8")
    low, high = compute_feature_bounds(str(path), sample_size=2)
    np.testing.assert_array_equal(low, [2.0, 6.0])
    np.testing.assert_array_equal(high, [4.0, 8.0])


@pytest.mark.parametrize(
    "name",
    ["HTM", "IDKS", "LocalOutlierProbability", "HoltWinters", "KNNCAD", "SAND"],
)
def test_detector_factory_supplies_required_defaults(name):
    detector = get_detector(name, random_state=3)
    features = np.array([0.0, 0.5]) if name == "HTM" else np.array([0.5])
    score = detector.fit_score_partial(features)
    assert type(score) is float
    assert np.isfinite(score)


@pytest.mark.parametrize("name", ["HalfSpaceTrees", "half-space-trees", " half_space_trees "])
def test_detector_aliases_report_required_bounds(name):
    from pysad.live.terminal import detector_needs_bounds
    from pysad.models import HalfSpaceTrees

    assert detector_needs_bounds(name) is True
    assert isinstance(get_detector(name, random_state=3), HalfSpaceTrees)
    assert detector_needs_bounds("LODA") is False
    assert detector_needs_bounds("missing") is False


@pytest.mark.parametrize(
    "name", ["conformal", "ConformalProbabilityCalibrator", "conformal-probability-calibrator"]
)
def test_calibrator_aliases_and_window_override(name):
    from pysad.live.terminal import calibrator_window_kwargs

    kwargs = {"window_size": 7}
    assert calibrator_window_kwargs(name, 20, {}) == {"window_size": 20}
    assert calibrator_window_kwargs(name, 20, kwargs) == {"window_size": 7}
    assert kwargs == {"window_size": 7}
    assert isinstance(get_calibrator(name, **kwargs), ConformalProbabilityCalibrator)
    assert calibrator_window_kwargs("spot", 20, {}) == {}


@pytest.mark.parametrize("confidence, expected", [(0.5, (2.0, 7.0)), (1.0, (0.0, 9.0))])
def test_conformal_bounds_use_window_quantiles(confidence, expected):
    calibrator = ConformalProbabilityCalibrator(window_size=10)
    for score in range(10):
        calibrator.fit_partial(float(score))
    assert compute_conformal_bounds(calibrator, 5.0, confidence=confidence) == expected


def test_ribbon_chars_width_and_position_branches():
    from pysad.live.terminal import RESET, RIBBON_COLOR, TerminalDashboard

    upper_char = f"{RIBBON_COLOR}═{RESET}"
    # width <= 0 yields blank columns
    assert TerminalDashboard._ribbon_chars(0, 0, 0, 0) == (" ", " ")
    # lower position to the right of the upper position yields a blank lower char
    upper, lower = TerminalDashboard._ribbon_chars(5, 2, 3, 10)
    assert upper == upper_char
    assert lower == " "


def test_render_ribbon_returns_empty_without_bounds():
    from io import StringIO

    from pysad.live.terminal import TerminalConfig, TerminalDashboard

    dash = TerminalDashboard(config=TerminalConfig(show_ribbon=True), output=StringIO())
    assert dash._render_ribbon(50) == ""


def test_csv_stream_target_column_without_timestamp(tmp_path):
    path = tmp_path / "stream.csv"
    path.write_text("f1,f2,label\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")

    rows = list(create_data_stream(str(path), target_column="label"))

    assert rows[0][1] == 0
    assert rows[1][1] == 1
    np.testing.assert_allclose(rows[0][0], [1.0, 2.0])
    np.testing.assert_allclose(rows[1][0], [3.0, 4.0])


@pytest.mark.parametrize("name", ["flux_ev", "seasonal_esd", "mstream"])
def test_detector_factory_applies_special_defaults(name):
    detector = get_detector(name, random_state=3)
    features = np.array([0.5])
    score = detector.fit_score_partial(features)
    assert type(score) is float
    assert np.isfinite(score)


def test_available_detectors_returns_detector_names():
    from pysad.live.terminal import available_detectors

    names = available_detectors()
    assert isinstance(names, list)
    assert all(isinstance(name, str) for name in names)
    assert "HalfSpaceTrees" in names
    assert "LODA" in names


def test_footer_rate_is_zero_when_no_time_elapsed(monkeypatch):
    from pysad.live.terminal import TerminalConfig, TerminalDashboard

    monkeypatch.setattr("pysad.live.terminal.time.time", lambda: 100.0)
    buf = StringIO()
    dash = TerminalDashboard(config=TerminalConfig(width=80), output=buf)
    dash.update(np.array([0.5]))
    rendered = _ANSI_RE.sub("", buf.getvalue())
    assert "Rate: 0.0 pts/s" in rendered


def test_feature_lines_use_index_names_when_metadata_names_run_out():
    buf = StringIO()
    dash = TerminalDashboard(config=TerminalConfig(max_features=3), output=buf)
    dash.set_metadata("Detector", "Calibrator", feature_names=["cpu"])
    dash.update(np.array([0.1, 0.2, 0.3]))
    rendered = _ANSI_RE.sub("", buf.getvalue())
    assert "cpu" in rendered
    assert "feature_1" in rendered
    assert "feature_2" in rendered


def test_synthetic_stream_uses_one_thousand_points_by_default():
    rows = list(create_data_stream("synthetic", num_features=2, random_state=7))
    assert len(rows) == 1000


def test_stdin_stream_csv_with_header_target_and_timestamp():
    raw = "ts,cpu,mem,label\n2026-01-01T00:00:00Z,0.2,0.5,0\n\n2026-01-01T00:01:00Z,0.9,0.8,1\n"
    rows = list(
        create_data_stream(
            "-",
            input_stream=StringIO(raw),
            target_column="label",
            timestamp_column="ts",
        )
    )
    assert len(rows) == 2
    np.testing.assert_allclose(rows[0][0], [0.2, 0.5])
    assert rows[0][1] == 0
    np.testing.assert_allclose(rows[1][0], [0.9, 0.8])
    assert rows[1][1] == 1


@pytest.mark.parametrize("raw", ["1.0,2.0\n3.0,4.0\n", "1.0 2.0\n3.0\t4.0\n"])
def test_stdin_stream_numeric_lines_keep_first_row(raw):
    rows = list(create_data_stream("-", input_stream=StringIO(raw)))
    assert len(rows) == 2
    np.testing.assert_allclose(rows[0][0], [1.0, 2.0])
    np.testing.assert_allclose(rows[1][0], [3.0, 4.0])
    assert all(label is None for _, label in rows)


def test_stdin_stream_json_lines_dict_and_list():
    raw = (
        '{"ts": 1, "host": "api-1", "cpu": 0.4, "flag": true, "latency": 12.5, "y": 0}\n'
        '{"ts": 2, "host": "api-1", "cpu": 0.9, "flag": false, "latency": 220.0, "y": 1}\n'
    )
    rows = list(
        create_data_stream(
            "-",
            input_stream=StringIO(raw),
            target_column="y",
            timestamp_column="ts",
        )
    )
    assert len(rows) == 2
    np.testing.assert_allclose(rows[0][0], [0.4, 12.5])
    assert rows[0][1] == 0
    np.testing.assert_allclose(rows[1][0], [0.9, 220.0])
    assert rows[1][1] == 1

    array_raw = "[10, 1.5, 2.5, 1]\n[20, 3.5, 4.5, 0]\n"
    array_rows = list(
        create_data_stream(
            "-",
            input_stream=StringIO(array_raw),
            target_column=3,
            timestamp_column=0,
        )
    )
    assert len(array_rows) == 2
    np.testing.assert_allclose(array_rows[0][0], [1.5, 2.5])
    assert array_rows[0][1] == 1
    np.testing.assert_allclose(array_rows[1][0], [3.5, 4.5])
    assert array_rows[1][1] == 0


def test_stdin_stream_respects_max_points():
    raw = "1.0,2.0\n3.0,4.0\n5.0,6.0\n"
    rows = list(create_data_stream("-", input_stream=StringIO(raw), max_points=2))
    assert len(rows) == 2
    np.testing.assert_allclose(rows[1][0], [3.0, 4.0])
