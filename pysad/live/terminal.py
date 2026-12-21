"""Terminal dashboard for live streaming anomaly detection using ANSI escape codes."""

from __future__ import annotations

import csv
import importlib
import inspect
import json
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysad.utils import ArrayStreamer, Data, generate_stream
from pysad.utils._naming import calibrator_alias, snake_case

_MODELS_MODULE = "pysad.models"
_CALIBRATORS_MODULE = "pysad.transform.probability_calibration"

# ANSI escape codes
CSI = "\x1b["
RESET = f"{CSI}0m"
CLEAR_LINE = f"{CSI}2K"
CLEAR_SCREEN = f"{CSI}2J"
CURSOR_HOME = f"{CSI}H"
CURSOR_UP = f"{CSI}1A"
CURSOR_DOWN = f"{CSI}1B"
CURSOR_SAVE = f"{CSI}s"
CURSOR_RESTORE = f"{CSI}u"
HIDE_CURSOR = f"{CSI}?25l"
SHOW_CURSOR = f"{CSI}?25h"

# Colors
RED = f"{CSI}31m"
GREEN = f"{CSI}32m"
YELLOW = f"{CSI}33m"
BLUE = f"{CSI}34m"
MAGENTA = f"{CSI}35m"
CYAN = f"{CSI}36m"
WHITE = f"{CSI}37m"
BRIGHT_RED = f"{CSI}91m"
BRIGHT_GREEN = f"{CSI}92m"
BRIGHT_YELLOW = f"{CSI}93m"
BRIGHT_BLUE = f"{CSI}94m"
BRIGHT_MAGENTA = f"{CSI}95m"
BRIGHT_CYAN = f"{CSI}96m"
BRIGHT_WHITE = f"{CSI}97m"

# Background colors
BG_RED = f"{CSI}41m"
BG_GREEN = f"{CSI}42m"
BG_YELLOW = f"{CSI}43m"
BG_BLUE = f"{CSI}44m"

FEATURE_COLORS = (CYAN, BLUE, MAGENTA, YELLOW, GREEN, BRIGHT_CYAN)
SCORE_COLOR = GREEN
ALERT_COLOR = RED
THRESHOLD_COLOR = YELLOW
RIBBON_COLOR = BLUE
LABEL_COLOR = WHITE
DIM_COLOR = f"{CSI}90m"


@dataclass
class TerminalConfig:
    """Configuration for the terminal dashboard."""

    width: int = 80
    height: int = 24
    max_features: int = 4
    history_length: int = 100
    refresh_rate: float = 0.1  # seconds
    show_labels: bool = True
    show_ribbon: bool = True


@dataclass
class StreamState:
    """Current state of the streaming dashboard."""

    step: int = 0
    feature_values: list[list[float]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    calibrated_scores: list[float] = field(default_factory=list)
    lower_bounds: list[float] = field(default_factory=list)
    upper_bounds: list[float] = field(default_factory=list)
    alerts: list[bool] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)
    threshold: float = 0.95
    detector_name: str = "Detector"
    calibrator_name: str = "Calibrator"


@dataclass
class DashboardUpdate:
    """Data for a single dashboard update step."""

    feature_vector: NDArray[Any]
    score: float
    calibrated_score: float
    lower_bound: float | None = None
    upper_bound: float | None = None
    alert: bool = False
    label: int | None = None


@dataclass
class DashboardMetadata:
    """Metadata for the dashboard display."""

    detector_name: str
    calibrator_name: str
    threshold: float
    feature_names: list[str] | None = None


@dataclass
class CSVStreamConfig:
    """Configuration for CSV stream parsing."""

    delimiter: str = ","
    has_header: bool = True
    feature_columns: tuple[int, ...] | None = None
    label_column: int | None = None
    target_column: str | int | None = None
    timestamp_column: str | int | None = None


@dataclass
class CSVLayout:
    """CSV layout information from header row."""

    header: list[str] | None
    width: int | None
    has_header: bool


@dataclass
class CSVStreamParams:
    """Parameters for CSV streaming."""

    source: str
    max_points: int | None
    delimiter: str
    has_header: bool
    kwargs: dict[str, Any]


class TerminalDashboard:
    """Live terminal dashboard for streaming anomaly detection."""

    def __init__(self, config: TerminalConfig | None = None, output: Any = None) -> None:
        self.config = config or TerminalConfig()
        self.output = output or sys.stdout
        self.state = StreamState()
        self._first_render = True
        self._lines_rendered = 0

    def _write(self, text: str) -> None:
        self.output.write(text)
        self.output.flush()

    def _move_cursor_up(self, lines: int) -> None:
        if lines > 0:
            self._write(f"{CSI}{lines}A")

    def _clear_screen(self) -> None:
        self._write(CLEAR_SCREEN + CURSOR_HOME)

    def _hide_cursor(self) -> None:
        self._write(HIDE_CURSOR)

    def _show_cursor(self) -> None:
        self._write(SHOW_CURSOR)

    def _render_sparkline(
        self,
        values: list[float],
        width: int,
        *,
        color: str = WHITE,
        reference: float | None = None,
    ) -> str:
        """Render a sparkline (mini line chart) for the given values."""
        if not values:
            return " " * width

        recent = self._get_recent_values(values, width)
        if len(recent) < 2:
            return self._render_single_points(recent, width)

        min_val, max_val = self._get_value_range(recent)
        spark_str = self._build_spark_string(recent, min_val, max_val)

        # Reference parameter kept for API compatibility; not rendered inline
        _ = reference

        return f"{color}{spark_str}{RESET}"

    def _get_recent_values(self, values: list[float], width: int) -> list[float]:
        """Get the most recent values up to width."""
        return values[-width:]

    def _render_single_points(self, recent: list[float], width: int) -> str:
        """Render sparkline for 0 or 1 data points."""
        return " " * (width - len(recent)) + "●" * len(recent)

    def _get_value_range(self, values: list[float]) -> tuple[float, float]:
        """Get min and max values with a minimum span."""
        min_val = min(values)
        max_val = max(values)
        if max_val == min_val:
            max_val = min_val + 1e-6
        return min_val, max_val

    def _build_spark_string(self, values: list[float], min_val: float, max_val: float) -> str:
        """Build the sparkline string from normalized values."""
        sparks = " ▁▂▃▄▅▆▇█"
        num_levels = len(sparks) - 1
        span = max_val - min_val

        result = []
        for v in values:
            normalized = (v - min_val) / span
            level = int(normalized * num_levels)
            level = max(0, min(level, num_levels))
            result.append(sparks[level])

        return "".join(result)

    def _render_score_bar(self, score: float, threshold: float, width: int = 30) -> str:
        """Render a horizontal bar for the current score."""
        filled = int(score * width)
        filled = max(0, min(filled, width))
        thresh_pos = int(threshold * width)
        thresh_pos = max(0, min(thresh_pos, width))

        bar = []
        for i in range(width):
            if i < filled:
                if i == thresh_pos:
                    bar.append(f"{ALERT_COLOR}▓{RESET}")
                elif score > threshold:
                    bar.append(f"{ALERT_COLOR}█{RESET}")
                else:
                    bar.append(f"{SCORE_COLOR}█{RESET}")
            elif i == thresh_pos:
                bar.append(f"{THRESHOLD_COLOR}▁{RESET}")
            else:
                bar.append(f"{DIM_COLOR}░{RESET}")

        return "".join(bar)

    @staticmethod
    def _norm_pos(value: float, min_val: float, span: float, width: int) -> int:
        """Normalize a metric into `[0, width - 1]` for ASCII ribbon placement."""
        pos = int(((value - min_val) / span) * (width - 1))
        return max(0, min(pos, width - 1))

    @staticmethod
    def _ribbon_chars(l_pos: int, u_pos: int, s_pos: int, width: int) -> tuple[str, str]:
        """Return `(upper_char, lower_char)` for one ribbon column."""
        if width <= 0:
            return " ", " "
        upper_char = f"{RIBBON_COLOR}═{RESET}"
        if l_pos > u_pos:
            return upper_char, " "
        if l_pos == s_pos:
            return upper_char, f"{SCORE_COLOR}●{RESET}"
        return upper_char, f"{RIBBON_COLOR}░{RESET}"

    def _render_ribbon(self, width: int) -> str:
        """Render the conformal ribbon (confidence band)."""
        if not self.state.lower_bounds or not self.state.upper_bounds:
            return ""

        recent_lower = self.state.lower_bounds[-width:]
        if len(recent_lower) < 2:
            return ""

        upper_line, lower_line = self._build_ribbon_lines(width)

        return f"{''.join(upper_line)}\n{''.join(lower_line)}"

    def _get_ribbon_range(
        self,
        recent_lower: list[float],
        recent_upper: list[float],
        recent_scores: list[float],
    ) -> tuple[float, float, float]:
        """Get min, max, and span for ribbon rendering."""
        min_val = min(min(recent_lower), min(recent_scores))
        max_val = max(max(recent_upper), max(recent_scores))
        span = max_val - min_val if max_val != min_val else 1e-6
        return min_val, max_val, span

    def _build_ribbon_lines(self, width: int) -> tuple[list[str], list[str]]:
        """Build upper and lower ribbon lines from state."""
        recent_lower = self.state.lower_bounds[-width:]
        recent_upper = self.state.upper_bounds[-width:]
        recent_scores = self.state.calibrated_scores[-width:]
        min_val, _, span = self._get_ribbon_range(recent_lower, recent_upper, recent_scores)

        upper_line: list[str] = []
        lower_line: list[str] = []
        for i, (low, up) in enumerate(zip(recent_lower, recent_upper, strict=False)):
            s_val = recent_scores[i] if i < len(recent_scores) else 0
            u_pos = self._norm_pos(up, min_val, span, width)
            l_pos = self._norm_pos(low, min_val, span, width)
            s_pos = self._norm_pos(s_val, min_val, span, width)
            u_char, l_char = self._ribbon_chars(l_pos, u_pos, s_pos, width)
            upper_line.append(u_char)
            lower_line.append(l_char)
        return upper_line, lower_line

    def _build_header_box(self) -> str:
        """Build the bordered ANSI header box for the terminal dashboard."""
        cfg = self.config
        state = self.state
        plain_header = self._build_plain_header(state)
        colored_header = self._build_colored_header(state)
        box_width = max(cfg.width, len(plain_header) + 4)
        border = "═" * (box_width - 2)
        pad = " " * (box_width - 4 - len(plain_header))
        return self._format_header_box(colored_header, pad, border)

    def _build_plain_header(self, state: StreamState) -> str:
        """Build the plain text header for width calculation."""
        return (
            f"PySAD Live Anomaly Detection │ "
            f"{state.detector_name} + {state.calibrator_name} │ "
            f"Step: {state.step} │ "
            f"Threshold: {state.threshold:.3f}"
        )

    def _build_colored_header(self, state: StreamState) -> str:
        """Build the ANSI-colored header."""
        return (
            f"{BRIGHT_CYAN}PySAD Live Anomaly Detection{RESET} │ "
            f"{CYAN}{state.detector_name}{RESET} + {CYAN}{state.calibrator_name}{RESET} │ "
            f"{YELLOW}Step: {state.step}{RESET} │ "
            f"{RED}Threshold: {state.threshold:.3f}{RESET}"
        )

    def _format_header_box(self, colored_header: str, pad: str, border: str) -> str:
        """Format the header box with borders."""
        return (
            f"{BRIGHT_WHITE}╔{border}╗{RESET}\n"
            f"{BRIGHT_WHITE}║{RESET} {colored_header}{pad} {BRIGHT_WHITE}║{RESET}\n"
            f"{BRIGHT_WHITE}╚{border}╝{RESET}"
        )

    def _build_feature_lines(self) -> list[str]:
        """Render recent feature sparklines capped at `config.max_features`."""
        state = self.state
        if not state.feature_values:
            return []
        cfg = self.config
        num_features = min(len(state.feature_values[0]), cfg.max_features)
        lines: list[str] = []
        for feat_idx in range(num_features):
            feat_name = (
                state.feature_names[feat_idx]
                if feat_idx < len(state.feature_names)
                else f"feature_{feat_idx}"
            )
            feat_vals = [v[feat_idx] for v in state.feature_values]
            color = FEATURE_COLORS[feat_idx % len(FEATURE_COLORS)]
            spark = self._render_sparkline(feat_vals, cfg.width - 20, color=color)
            lines.append(f"  {color}{feat_name:<16}{RESET} {spark} {feat_vals[-1]:>8.3f}")
        return lines

    def _build_score_lines(self) -> list[str]:
        """Render current score bar and optional conformal prediction ribbon."""
        state = self.state
        if not state.calibrated_scores:
            return []
        cfg = self.config
        current_score = state.calibrated_scores[-1]
        is_alert = current_score > state.threshold
        alert_badge = f" {BRIGHT_RED}🔔 ALERT{RESET}" if is_alert else ""
        lines = [
            (
                f"  {SCORE_COLOR}Score:{RESET}      "
                f"{self._render_score_bar(current_score, state.threshold, cfg.width - 25)} "
                f"{ALERT_COLOR if is_alert else SCORE_COLOR}{current_score:.4f}{RESET}"
                f"{alert_badge}"
            )
        ]
        if cfg.show_ribbon and state.lower_bounds and state.upper_bounds:
            ribbon = self._render_ribbon(cfg.width - 10)
            if ribbon:
                lines.append(f"  {RIBBON_COLOR}Ribbon:{RESET}")
                lines.extend(f"         {r_line}" for r_line in ribbon.split("\n"))
        return lines

    @staticmethod
    def _build_history_line(
        label: str, color: str, items: Sequence[int] | Sequence[bool], on_symbol: str
    ) -> str:
        """Render a compact 20-step status strip for alerts or ground-truth labels."""
        recent = list(items[-20:])
        strip = "".join(on_symbol if item else "⚪" for item in recent)
        total = sum(int(bool(item)) for item in recent)
        return f"  {color}{label:<12}{RESET}{strip} ({total}/{len(recent)})"

    def render(self) -> None:
        """Render the current dashboard state."""
        if self._first_render:
            self._clear_screen()
            self._hide_cursor()
            self._first_render = False

        if self._lines_rendered > 0:
            self._move_cursor_up(self._lines_rendered)

        cfg = self.config
        state = self.state
        lines = self._build_all_lines(cfg, state)

        self._write("\n".join(lines) + "\n")
        self._lines_rendered = len(lines)

    def _build_all_lines(self, cfg: TerminalConfig, state: StreamState) -> list[str]:
        """Build all dashboard lines."""
        lines = [self._build_header_box()]
        lines.extend(self._build_feature_lines())
        lines.append(f"  {DIM_COLOR}{'─' * (cfg.width - 4)}{RESET}")
        lines.extend(self._build_score_lines())
        lines.extend(self._build_history_lines(cfg, state))
        lines.append(self._build_footer_line(state))
        return lines

    def _build_history_lines(self, cfg: TerminalConfig, state: StreamState) -> list[str]:
        """Build history lines for alerts and labels."""
        lines: list[str] = []
        if state.alerts:
            lines.append(self._build_history_line("Alerts:", YELLOW, state.alerts, "🔴"))
        if cfg.show_labels and state.labels:
            lines.append(
                self._build_history_line("Labels:", GREEN, [lab == 1 for lab in state.labels], "🟢")
            )
        return lines

    def _build_footer_line(self, state: StreamState) -> str:
        """Build the footer line with stats."""
        elapsed = time.time() - getattr(self, "_start_time", time.time())
        rate = state.step / elapsed if elapsed > 0 else 0
        return (
            f"  {DIM_COLOR}Points: {state.step} │ Rate: {rate:.1f} pts/s │ "
            f"Alerts: {sum(state.alerts)} │ "
            f"Press Ctrl+C to stop{RESET}"
        )

    def update(
        self,
        feature_vector: NDArray[Any] | DashboardUpdate,
        *,
        score: float | None = None,
        calibrated_score: float | None = None,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
        alert: bool = False,
        label: int | None = None,
    ) -> None:
        """Update the dashboard with a new data point.

        Args:
            feature_vector: Feature array or a DashboardUpdate object.
            score: Raw anomaly score (ignored if feature_vector is DashboardUpdate).
            calibrated_score: Calibrated anomaly score (ignored if feature_vector is DashboardUpdate).
            lower_bound: Lower conformal bound.
            upper_bound: Upper conformal bound.
            alert: Whether this point triggered an alert.
            label: Ground truth label if available.
        """
        if isinstance(feature_vector, DashboardUpdate):
            update = feature_vector
        else:
            update = DashboardUpdate(
                feature_vector=feature_vector,
                score=score if score is not None else 0.0,
                calibrated_score=calibrated_score if calibrated_score is not None else 0.0,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                alert=alert,
                label=label,
            )
        self._apply_update(update)
        self.render()

    def _apply_update(self, update: DashboardUpdate) -> None:
        """Apply a dashboard update to the internal state."""
        state = self.state

        # Initialize feature names if first update
        if not state.feature_names and len(update.feature_vector) > 0:
            state.feature_names = [f"sensor_{i + 1}" for i in range(len(update.feature_vector))]

        state.step += 1
        state.feature_values.append(update.feature_vector.tolist())
        state.scores.append(update.score)
        state.calibrated_scores.append(update.calibrated_score)

        if update.lower_bound is not None:
            state.lower_bounds.append(update.lower_bound)
        if update.upper_bound is not None:
            state.upper_bounds.append(update.upper_bound)

        state.alerts.append(update.alert)
        if update.label is not None:
            state.labels.append(update.label)

        # Trim history
        self._trim_history(state)

    def _trim_history(self, state: StreamState) -> None:
        """Trim all history lists to the configured maximum length."""
        max_hist = self.config.history_length
        for attr in (
            "feature_values",
            "scores",
            "calibrated_scores",
            "lower_bounds",
            "upper_bounds",
            "alerts",
            "labels",
        ):
            lst = getattr(state, attr)
            if len(lst) > max_hist:
                setattr(state, attr, lst[-max_hist:])

    def set_metadata(
        self,
        detector_name: str | DashboardMetadata,
        calibrator_name: str | None = None,
        *,
        threshold: float | None = None,
        feature_names: list[str] | None = None,
    ) -> None:
        """Set metadata for the dashboard.

        Args:
            detector_name: Detector name or a DashboardMetadata object.
            calibrator_name: Calibrator name (ignored if detector_name is DashboardMetadata).
            threshold: Alert threshold (ignored if detector_name is DashboardMetadata).
            feature_names: Optional feature names (ignored if detector_name is DashboardMetadata).
        """
        if isinstance(detector_name, DashboardMetadata):
            meta = detector_name
        else:
            meta = DashboardMetadata(
                detector_name=detector_name,
                calibrator_name=calibrator_name or "",
                threshold=threshold or 0.95,
                feature_names=feature_names,
            )
        self.state.detector_name = meta.detector_name
        self.state.calibrator_name = meta.calibrator_name
        self.state.threshold = meta.threshold
        if meta.feature_names:
            self.state.feature_names = meta.feature_names

    def start_timer(self) -> None:
        """Start the timing for rate calculation."""
        self._start_time = time.time()

    def cleanup(self) -> None:
        """Clean up terminal state."""
        self._show_cursor()
        self._write("\n")


_DATASET_STREAMS = {
    "nyc_taxi": ("nab/realKnownCause/nyc_taxi.csv", True),
    "arrhythmia": ("arrhythmia.mat", False),
    "creditcard": ("creditcard/creditcard.arff", False),
}


def _stream_synthetic(
    max_points: int | None, **kwargs: Any
) -> Iterator[tuple[NDArray[Any], int | None]]:
    """Yield `(x, label)` pairs from the synthetic benchmark generator."""
    n_instances = max(max_points or 1000, 200)
    X, y = generate_stream(num_instances=n_instances, **kwargs)
    streamer = ArrayStreamer()
    for x, label in zip(streamer.iter(X), y, strict=False):
        yield x, int(label)


def _stream_remote_dataset(
    dataset_file: str,
    drop_timestamp: bool,
    max_points: int | None,
) -> Iterator[tuple[NDArray[Any], int | None]]:
    """Yield `(x, label)` pairs from a named cached/remote dataset."""
    X, y = Data().get_data(dataset_file, download=True)
    if drop_timestamp:
        X = X[:, 1:]
    if max_points:
        X = X[:max_points]
        y = y[:max_points] if y is not None else None
    streamer = ArrayStreamer()
    labels: Any = y if y is not None else [None] * len(X)
    for x, label in zip(streamer.iter(X), labels, strict=False):
        yield x, int(label) if label is not None else None


def _parse_csv_col_spec(
    spec: str | int,
    header: list[str] | None,
    has_header: bool,
    width: int | None,
) -> int:
    """Resolve a CSV column name or integer index into a validated 0-based column index."""
    idx = _resolve_column_index(spec, header, has_header)
    _validate_column_index(idx, width)
    return idx


def _resolve_column_index(spec: str | int, header: list[str] | None, has_header: bool) -> int:
    """Resolve a column specification to an index."""
    if isinstance(spec, int):
        return spec
    if has_header and header is not None and spec in header:
        return header.index(spec)
    if spec.strip().isdigit():
        return int(spec.strip())
    if not has_header:
        raise ValueError(f"CSV column name {spec!r} requires has_header=True.")
    raise ValueError(f"Unknown CSV column {spec!r}; header columns are {header!r}.")


def _validate_column_index(idx: int, width: int | None) -> None:
    """Validate that a column index is within bounds."""
    if idx < 0 or (width is not None and idx >= width):
        raise ValueError(f"CSV column index {idx} is out of range for width {width}.")


def _peek_csv_layout(source: str, delimiter: str, has_header: bool) -> CSVLayout:
    """Read header names (if `has_header`) and column width from the first CSV row."""
    with open(source, encoding="utf-8", newline="") as f:
        first_row = next(csv.reader(f, delimiter=delimiter), None)
    if first_row is None:
        return CSVLayout(header=None, width=None, has_header=has_header)
    return CSVLayout(
        header=first_row if has_header else None,
        width=len(first_row),
        has_header=has_header,
    )


def _resolve_csv_columns(
    source: str,
    delimiter: str,
    has_header: bool,
    config: CSVStreamConfig,
) -> tuple[Any, int | None]:
    """Resolve `target_column` and `timestamp_column` CLI options into CSVStreamer indices."""
    if config.target_column is None and config.timestamp_column is None:
        return config.feature_columns, config.label_column

    layout = _peek_csv_layout(source, delimiter, has_header)
    label_column = _resolve_label_column(config, layout)
    feature_columns = _resolve_feature_columns(config, layout, label_column)

    return feature_columns, label_column


def _build_csv_config(kwargs: dict[str, Any]) -> CSVStreamConfig:
    """Build CSVStreamConfig from kwargs."""
    return CSVStreamConfig(
        feature_columns=kwargs.pop("feature_columns", None),
        label_column=kwargs.pop("label_column", None),
        target_column=kwargs.pop("target_column", None),
        timestamp_column=kwargs.pop("timestamp_column", None),
    )


def _resolve_label_column(config: CSVStreamConfig, layout: CSVLayout) -> int | None:
    """Resolve the label column from target_column if needed."""
    if config.label_column is not None or config.target_column is None:
        return config.label_column
    return _parse_csv_col_spec(config.target_column, layout.header, layout.has_header, layout.width)


def _resolve_feature_columns(
    config: CSVStreamConfig, layout: CSVLayout, label_column: int | None
) -> tuple[int, ...] | None:
    """Resolve feature columns, excluding timestamp and label columns."""
    if config.timestamp_column is None:
        return config.feature_columns

    ts_idx = _parse_csv_col_spec(
        config.timestamp_column, layout.header, layout.has_header, layout.width
    )
    if config.feature_columns is not None or layout.width is None:
        return config.feature_columns

    return _compute_feature_columns(layout.width, ts_idx, label_column)


def _compute_feature_columns(
    width: int, ts_idx: int, label_column: int | None
) -> tuple[int, ...] | None:
    """Compute feature column indices excluding timestamp and label."""
    excluded = {ts_idx}
    if label_column is not None:
        excluded.add(label_column)
    return tuple(i for i in range(width) if i not in excluded)


def _iter_csv_items(
    csv_streamer: Any,
    source: str,
    max_points: int | None,
) -> Iterator[tuple[NDArray[Any], int | None]]:
    """Iterate rows from a configured `CSVStreamer`, honoring `max_points`."""
    count = 0
    for item in csv_streamer.iter(source):
        if max_points and count >= max_points:
            break
        if isinstance(item, tuple):
            x_arr, y_val = item
            label = int(y_val) if y_val is not None else None
        else:
            x_arr = item
            label = None
        yield x_arr, label
        count += 1


def _stream_csv(params: CSVStreamParams) -> Iterator[tuple[NDArray[Any], int | None]]:
    """Yield `(x, label)` pairs from a local CSV file."""
    from pysad.utils import CSVStreamer

    config = _build_csv_config(params.kwargs)
    feature_columns, label_column = _resolve_csv_columns(
        params.source, params.delimiter, params.has_header, config
    )
    csv_streamer = CSVStreamer(
        feature_columns=feature_columns,
        label_column=label_column,
        delimiter=params.delimiter,
        has_header=params.has_header,
    )
    return _iter_csv_items(csv_streamer, params.source, params.max_points)


def _parse_json_stream_line(
    stripped: str,
    config: CSVStreamConfig,
) -> tuple[NDArray[np.float64], int | None]:
    """Parse a JSON object or array line into `(features, label)`."""
    parsed = json.loads(stripped)
    if isinstance(parsed, list):
        excluded: set[int] = set()
        label: int | None = None
        if isinstance(config.target_column, int):
            target_idx = config.target_column
            _validate_column_index(target_idx, len(parsed))
            label = int(parsed[target_idx])
            excluded.add(target_idx)
        elif isinstance(config.target_column, str) and config.target_column.strip().isdigit():
            target_idx = int(config.target_column.strip())
            _validate_column_index(target_idx, len(parsed))
            label = int(parsed[target_idx])
            excluded.add(target_idx)
        if isinstance(config.timestamp_column, int):
            ts_idx = config.timestamp_column
            _validate_column_index(ts_idx, len(parsed))
            excluded.add(ts_idx)
        elif isinstance(config.timestamp_column, str) and config.timestamp_column.strip().isdigit():
            ts_idx = int(config.timestamp_column.strip())
            _validate_column_index(ts_idx, len(parsed))
            excluded.add(ts_idx)
        features = [float(v) for i, v in enumerate(parsed) if i not in excluded]
        return np.asarray(features, dtype=np.float64), label
    if isinstance(parsed, dict):
        label = None
        excluded_keys: set[str] = set()
        if isinstance(config.target_column, str) and config.target_column in parsed:
            label = int(parsed[config.target_column])
            excluded_keys.add(config.target_column)
        if isinstance(config.timestamp_column, str):
            excluded_keys.add(config.timestamp_column)
        features = [
            float(v)
            for k, v in parsed.items()
            if k not in excluded_keys and isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        return np.asarray(features, dtype=np.float64), label
    raise ValueError(f"Expected JSON object or array per line, got {type(parsed).__name__}.")


def _split_delimited_line(stripped: str, delimiter: str) -> list[str]:
    """Split a delimited line, falling back to whitespace for single-field CSV lines."""
    row = next(csv.reader([stripped], delimiter=delimiter))
    if len(row) == 1 and delimiter == "," and any(ch.isspace() for ch in row[0].strip()):
        return row[0].split()
    return row


def _row_looks_like_header(row: list[str], config: CSVStreamConfig) -> bool:
    """Return whether the first non-JSON line should be treated as a header row."""
    for spec in (config.target_column, config.timestamp_column):
        if isinstance(spec, str) and not spec.strip().isdigit() and spec in row:
            return True
    try:
        for cell in row:
            float(cell)
    except ValueError:
        return True
    return False


def _parse_delimited_row(
    row: list[str],
    feature_columns: tuple[int, ...] | None,
    label_column: int | None,
) -> tuple[NDArray[np.float64], int | None]:
    """Convert a parsed delimited row into `(features, label)`."""
    if feature_columns is None:
        cols = tuple(i for i in range(len(row)) if i != label_column)
    else:
        cols = feature_columns
    features = np.asarray([float(row[i]) for i in cols], dtype=np.float64)
    label = int(float(row[label_column])) if label_column is not None else None
    return features, label


def _stream_stdin(
    max_points: int | None = None,
    delimiter: str = ",",
    has_header: bool = True,
    **kwargs: Any,
) -> Iterator[tuple[NDArray[Any], int | None]]:
    """Yield `(x, label)` pairs from stdin (CSV, whitespace-separated numbers, or JSON lines)."""
    input_stream = kwargs.pop("input_stream", sys.stdin)
    config = _build_csv_config(kwargs)
    first_delimited = True
    feature_columns = config.feature_columns
    label_column = config.label_column
    count = 0

    for raw_line in input_stream:
        if max_points is not None and count >= max_points:
            break
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("{") or stripped.startswith("["):
            yield _parse_json_stream_line(stripped, config)
            count += 1
            continue
        row = _split_delimited_line(stripped, delimiter)
        if first_delimited:
            first_delimited = False
            if has_header and _row_looks_like_header(row, config):
                layout = CSVLayout(header=row, width=len(row), has_header=True)
                label_column = _resolve_label_column(config, layout)
                feature_columns = _resolve_feature_columns(config, layout, label_column)
                continue
            if config.target_column is not None or config.timestamp_column is not None:
                layout = CSVLayout(header=None, width=len(row), has_header=False)
                label_column = _resolve_label_column(config, layout)
                feature_columns = _resolve_feature_columns(config, layout, label_column)
        yield _parse_delimited_row(row, feature_columns, label_column)
        count += 1


def create_data_stream(
    source: str,
    max_points: int | None = None,
    **kwargs: Any,
) -> Iterator[tuple[NDArray[Any], int | None]]:
    """Create a data stream from various sources.

    Yields:
        Tuples of (feature_vector, label_or_none).
    """
    delimiter = kwargs.pop("delimiter", ",")
    has_header = kwargs.pop("has_header", True)

    if source == "synthetic":
        return _stream_synthetic(max_points, **kwargs)
    if source in _DATASET_STREAMS:
        dataset_file, drop_ts = _DATASET_STREAMS[source]
        return _stream_remote_dataset(dataset_file, drop_ts, max_points)
    if source == "-":
        return _stream_stdin(
            max_points=max_points,
            delimiter=delimiter,
            has_header=has_header,
            **kwargs,
        )
    if source.endswith(".csv"):
        params = CSVStreamParams(
            source=source,
            max_points=max_points,
            delimiter=delimiter,
            has_header=has_header,
            kwargs=kwargs,
        )
        return _stream_csv(params)
    raise ValueError(f"Unknown data source: {source}")


def compute_feature_bounds(
    source: str,
    max_points: int | None = None,
    sample_size: int = 1000,
    **kwargs: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute feature min/max bounds by sampling from the data source."""
    stream = create_data_stream(source, max_points=max_points, **kwargs)
    samples = []
    for i, (x, _) in enumerate(stream):
        samples.append(x)
        if i >= sample_size - 1:
            break
    if not samples:
        # Fallback bounds
        return np.array([-10.0]), np.array([10.0])
    arr = np.array(samples)
    return np.min(arr, axis=0), np.max(arr, axis=0)


def resolve_live_feature_bounds(
    source: str,
    detector: str,
    detector_kwargs: dict[str, Any],
    max_points: int | None,
    csv_kwargs: dict[str, Any],
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Resolve feature bounds for a live detector without pre-consuming stdin."""
    if not detector_needs_bounds(detector):
        return None, None
    if source == "-":
        if "feature_mins" in detector_kwargs and "feature_maxes" in detector_kwargs:
            mins = np.asarray(detector_kwargs.pop("feature_mins"), dtype=np.float64)
            maxes = np.asarray(detector_kwargs.pop("feature_maxes"), dtype=np.float64)
            return mins, maxes
        raise ValueError(
            f"Detector {detector!r} requires feature bounds and cannot pre-scan stdin ('-'). "
            'Pass --detector-kwargs \'{"feature_mins": [...], "feature_maxes": [...]}\' '
            "or use a bound-free detector such as loda, robust_random_cut_forest, or xstream."
        )
    return compute_feature_bounds(source, max_points=max_points, **csv_kwargs)


def _discover_detector_classes() -> dict[str, tuple[str, str]]:
    """Return a lookup map from normalized detector keys to `(module, class_name)`."""
    models_mod = importlib.import_module(_MODELS_MODULE)
    mapping: dict[str, tuple[str, str]] = {}
    for class_name in getattr(models_mod, "__all__", ()):
        cls = getattr(models_mod, class_name, None)
        if cls is None or not getattr(cls, "_is_detector", True):
            continue
        mapping.setdefault(class_name.lower(), (_MODELS_MODULE, class_name))
        mapping.setdefault(snake_case(class_name), (_MODELS_MODULE, class_name))
    return mapping


def available_detectors() -> list[str]:
    """Return class names of all streaming detectors in `pysad.models.__all__`."""
    models_mod = importlib.import_module(_MODELS_MODULE)
    return [
        name
        for name in getattr(models_mod, "__all__", ())
        if getattr(getattr(models_mod, name, None), "_is_detector", True)
    ]


def get_detector(
    name: str,
    feature_mins: NDArray[Any] | None = None,
    feature_maxes: NDArray[Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Get a detector instance by name.

    Args:
        name: Detector name (snake_case alias or class name).
        feature_mins: Minimum feature values (required for some detectors).
        feature_maxes: Maximum feature values (required for some detectors).
        **kwargs: Additional detector arguments.

    Returns:
        Detector instance.
    """
    name_norm = _normalize_name(name)
    module_name, class_name = _resolve_detector_entry(name, name_norm)
    detector_class = _import_detector_class(module_name, class_name)
    _inject_detector_defaults(detector_class, class_name, feature_mins, feature_maxes, kwargs)
    return detector_class(**kwargs)


def _normalize_name(name: str) -> str:
    """Normalize detector/calibrator name to lowercase with underscores."""
    return name.strip().lower().replace("-", "_")


def _resolve_detector_entry(raw_name: str, name_norm: str) -> tuple[str, str]:
    """Resolve a normalized detector name to `(module_name, class_name)`."""
    detectors = _discover_detector_classes()
    entry = detectors.get(name_norm) or detectors.get(name_norm.replace("_", ""))
    if entry is None:
        raise ValueError(f"Unknown detector: {raw_name}. Available: {sorted(set(detectors))}")
    return entry


def _import_detector_class(module_name: str, class_name: str) -> Any:
    """Import and return a detector class."""
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def _inject_detector_defaults(
    detector_class: Any,
    class_name: str,
    feature_mins: NDArray[Any] | None,
    feature_maxes: NDArray[Any] | None,
    kwargs: dict[str, Any],
) -> None:
    """Inject bounds and required constructor defaults for auto-discovered detectors."""
    mins = (
        np.asarray(feature_mins, dtype=np.float64)
        if feature_mins is not None
        else np.array([-10.0])
    )
    maxes = (
        np.asarray(feature_maxes, dtype=np.float64)
        if feature_maxes is not None
        else np.array([10.0])
    )
    num_features = max(1, int(mins.shape[0]))
    required = (
        set(detector_class._required_init_params())
        if hasattr(detector_class, "_required_init_params")
        else set()
    )
    if "feature_mins" in required:
        kwargs.setdefault("feature_mins", mins)
    if "feature_maxes" in required:
        kwargs.setdefault("feature_maxes", maxes)

    scalar_defaults: dict[str, Any] = {
        "min_val": float(mins.min()),
        "max_val": float(maxes.max()),
        "input_shape": num_features,
        "period": 24,
        "probationary_period": 60,
        "window_length": 20,
        "subsequence_length": 10,
        "window_size": 100,
    }
    for param, default in scalar_defaults.items():
        if param in required:
            kwargs.setdefault(param, default)
    if "initial_X" in required:
        kwargs.setdefault("initial_X", np.zeros((16, num_features), dtype=np.float64))

    _apply_detector_special_defaults(detector_class, class_name, mins, kwargs)


def _apply_detector_special_defaults(
    detector_class: Any,
    class_name: str,
    mins: NDArray[Any],
    kwargs: dict[str, Any],
) -> None:
    """Apply detector-specific parameter defaults and strip unsupported ``random_state``."""
    sig = inspect.signature(detector_class.__init__)
    if "period" in sig.parameters and "period" not in kwargs:
        kwargs["period"] = 24
    if class_name in ("SeasonalESD", "SeasonalHybridESD") and "window_size" not in kwargs:
        kwargs["window_size"] = 96
    if class_name == "MStream" and "log_transform" not in kwargs and float(mins.min()) <= -1.0:
        kwargs["log_transform"] = False
    if class_name == "SAND" and "batch_size" not in kwargs:
        kwargs["batch_size"] = 64
    if "random_state" not in sig.parameters:
        kwargs.pop("random_state", None)


def detector_needs_bounds(name: str) -> bool:
    """Return whether the detector requires ``feature_mins`` and ``feature_maxes``."""
    name_norm = _normalize_name(name)
    detectors = _discover_detector_classes()
    entry = detectors.get(name_norm) or detectors.get(name_norm.replace("_", ""))
    if entry is None:
        return False
    cls = _import_detector_class(*entry)
    return "feature_mins" in cls._required_init_params()


def available_calibrators() -> list[str]:
    """Return class names of all probability calibrators exported by PySAD."""
    module = importlib.import_module(_CALIBRATORS_MODULE)
    return list(getattr(module, "__all__", ()))


def _calibrator_lookup() -> dict[str, str]:
    """Map every accepted calibrator key (class name, snake_case, short alias) to its class name."""
    module = importlib.import_module(_CALIBRATORS_MODULE)
    lookup: dict[str, str] = {}
    for cls_name in getattr(module, "__all__", ()):
        for key in (calibrator_alias(cls_name), cls_name.lower(), snake_case(cls_name)):
            lookup.setdefault(key, cls_name)
    return lookup


def calibrator_class(name: str) -> Any:
    """Return the calibrator class for a class name, snake_case name, or short alias."""
    lookup = _calibrator_lookup()
    name_lower = _normalize_name(name)
    class_name = lookup.get(name_lower) or lookup.get(name_lower.replace("_", ""))
    if class_name is None:
        raise ValueError(
            f"Unknown calibrator: {name}. "
            f"Available: {sorted(calibrator_alias(c) for c in available_calibrators())}"
        )
    module = importlib.import_module(_CALIBRATORS_MODULE)
    return getattr(module, class_name)


def calibrator_window_kwargs(name: str, window_size: int, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Add ``window_size`` to calibrator kwargs when the calibrator accepts it and none is set."""
    if "window_size" in inspect.signature(calibrator_class(name).__init__).parameters:
        return {"window_size": window_size, **kwargs}
    return kwargs


def get_calibrator(name: str, **kwargs: Any) -> Any:
    """Get a calibrator instance by name."""
    return calibrator_class(name)(**kwargs)


def _quantile_interval(sorted_scores: Sequence[float], confidence: float) -> tuple[float, float]:
    """Compute clipped lower/upper quantile bounds from pre-sorted calibration scores."""
    n = len(sorted_scores)
    if n == 0:
        return 0.0, 1.0
    alpha = 1.0 - confidence
    lower_idx = max(0, min(int(np.floor(alpha / 2 * n)), n - 1))
    upper_idx = max(0, min(int(np.ceil((1 - alpha / 2) * n)) - 1, n - 1))
    return float(sorted_scores[lower_idx]), float(sorted_scores[upper_idx])


def compute_conformal_bounds(
    calibrator: Any,
    score: float,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute conformal prediction bounds (lower, upper) for a score.

    For the ConformalProbabilityCalibrator, the bounds are based on the
    quantiles of the calibration window.
    """
    if hasattr(calibrator, "window") and hasattr(calibrator, "_sorted"):
        return _quantile_interval(calibrator._sorted, confidence)
    if hasattr(calibrator, "window_") and hasattr(calibrator.window_, "__iter__"):
        return _quantile_interval(sorted(calibrator.window_), confidence)
    if hasattr(calibrator, "threshold_"):
        return 0.0, float(calibrator.threshold_)
    return 0.0, 1.0
