"""Command-line interface for pysad-live streaming anomaly detection dashboard."""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import sys
import time
from collections.abc import Iterator
from typing import Any, NoReturn

from numpy.typing import NDArray

from pysad.version import __version__

from .terminal import (
    TerminalConfig,
    TerminalDashboard,
    available_calibrators,
    available_detectors,
    calibrator_window_kwargs,
    compute_conformal_bounds,
    create_data_stream,
    get_calibrator,
    get_detector,
    resolve_live_feature_bounds,
)


def _reject_json_constant(constant: str) -> NoReturn:
    raise argparse.ArgumentTypeError(
        f"Invalid JSON object: non-standard constant {constant!r} is not allowed."
    )


def _parse_json_object(value: str) -> dict[str, object]:
    """Parse a CLI argument string as a JSON object.

    Args:
        value (str): Raw CLI argument string expected to encode a JSON object
            of keyword arguments, used to validate and deserialize CLI option
            inputs into a dictionary.

    Returns:
        dict[str, object]: Parsed JSON object as a Python dictionary.
    """
    try:
        parsed = json.loads(value, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON object: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(f"Expected a JSON object, got {type(parsed).__name__}.")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for pysad-live."""
    parser = argparse.ArgumentParser(
        prog="pysad-live",
        description="Live streaming anomaly detection terminal and web dashboard.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Inspect the installed version, supported detectors, and calibrators
  pysad-live --version
  pysad-live --list-detectors
  pysad-live --list-calibrators

  # Run with synthetic data, LODA detector, and conformal calibration
  pysad-live --source synthetic --detector loda --calibrator conformal

  # Run with NYC Taxi data, HalfSpaceTrees, and SPOT calibration
  pysad-live --source nyc_taxi --detector half_space_trees --calibrator spot

  # Run with custom CSV file
  pysad-live --source data.csv --detector rs_hash --calibrator conformal --threshold 0.99

  # Pipe live Wikipedia edits from stdin (zero-install via uvx)
  curl -sN -A "pysad-demo" https://stream.wikimedia.org/v2/stream/recentchange \
    | jq -Rc --unbuffered '
        select(startswith("data: ")) | .[6:] | fromjson | select(.length)
        | {old: (.length.old // 0), new: (.length.new // 0), delta: ((.length.new // 0) - (.length.old // 0))}
      ' \
    | uvx --from pysad pysad-live --source - --detector loda --web

  # Start web dashboard on port 8080
  pysad-live --source synthetic --web --port 8080

  # Run headless (no terminal UI) with JSON output
  pysad-live --source synthetic --detector loda --calibrator conformal --json-output

  # Run with a semicolon-delimited, headerless CSV file
  pysad-live --source data.csv --csv-delimiter ";" --no-csv-header --detector rs_hash
        """,
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--list-detectors",
        action="store_true",
        help="List supported detector names and exit",
    )
    parser.add_argument(
        "--list-calibrators",
        action="store_true",
        help="List supported calibrator names and exit",
    )

    # Data source options
    source_group = parser.add_argument_group("Data Source")
    source_group.add_argument(
        "--source",
        type=str,
        default="synthetic",
        help=(
            "Data source: synthetic, nyc_taxi, arrhythmia, creditcard, path to CSV file, "
            "or '-' to read CSV, whitespace-separated numbers, or JSON lines from stdin "
            "(default: synthetic)"
        ),
    )
    source_group.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Maximum number of points to process (default: all)",
    )
    source_group.add_argument(
        "--csv-target",
        type=str,
        default=None,
        help="Target column name for CSV files (default: auto-detect)",
    )
    source_group.add_argument(
        "--csv-timestamp",
        type=str,
        default=None,
        help="Timestamp column name for CSV files (default: none)",
    )
    source_group.add_argument(
        "--csv-delimiter",
        type=str,
        default=",",
        help="Single-character field delimiter for CSV files (default: ',')",
    )
    source_group.add_argument(
        "--csv-header",
        action="store_true",
        default=True,
        dest="csv_header",
        help="CSV file has a header row to skip (default: True)",
    )
    source_group.add_argument(
        "--no-csv-header",
        action="store_false",
        dest="csv_header",
        help="CSV file has no header row to skip",
    )

    # Detector options
    detector_group = parser.add_argument_group("Detector")
    detector_group.add_argument(
        "--detector",
        type=str,
        default="loda",
        help=(
            f"Detector: {', '.join(available_detectors())} (default: loda). "
            "Run pysad-live --list-detectors to print this list."
        ),
    )
    detector_group.add_argument(
        "--detector-seed",
        type=int,
        default=42,
        help="Random seed for detector (default: 42)",
    )
    detector_group.add_argument(
        "--detector-kwargs",
        type=_parse_json_object,
        default="{}",
        help=(
            "Additional detector arguments as JSON string, e.g. '{\"num_bins\": 20}' (default: {})"
        ),
    )

    # Calibrator options
    calibrator_group = parser.add_argument_group("Calibrator")
    calibrator_group.add_argument(
        "--calibrator",
        type=str,
        default="conformal",
        help=(
            "Calibrator: conformal, spot, conformal_tsfm, gaussian_tail, "
            "anomaly_likelihood, group_conditional_conformal (default: conformal)"
        ),
    )
    calibrator_group.add_argument(
        "--calibrator-window",
        type=int,
        default=300,
        help="Calibration window size (default: 300)",
    )
    calibrator_group.add_argument(
        "--calibrator-kwargs",
        type=_parse_json_object,
        default="{}",
        help=(
            "Additional calibrator arguments as JSON string, "
            "e.g. '{\"window_size\": 50}' (default: {})"
        ),
    )

    # Alert threshold
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="Alert threshold for calibrated score (default: 0.95)",
    )

    # Display options
    display_group = parser.add_argument_group("Display")
    display_group.add_argument(
        "--width",
        type=int,
        default=80,
        help="Terminal width (default: 80)",
    )
    display_group.add_argument(
        "--height",
        type=int,
        default=24,
        help="Terminal height (default: 24)",
    )
    display_group.add_argument(
        "--history",
        type=int,
        default=100,
        help="History length for sparklines (default: 100)",
    )
    display_group.add_argument(
        "--refresh-rate",
        type=float,
        default=0.1,
        help="Refresh rate in seconds (default: 0.1)",
    )
    display_group.add_argument(
        "--max-features",
        type=int,
        default=4,
        help="Maximum number of features to display (default: 4)",
    )
    display_group.add_argument(
        "--no-labels",
        action="store_true",
        help="Hide ground truth labels",
    )
    display_group.add_argument(
        "--no-ribbon",
        action="store_true",
        help="Hide conformal ribbon",
    )

    # Web dashboard options
    web_group = parser.add_argument_group("Web Dashboard")
    web_group.add_argument(
        "--web",
        action="store_true",
        help="Start web dashboard server",
    )
    web_group.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Web server port (default: 8080)",
    )
    web_group.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Web server host (default: 127.0.0.1)",
    )

    # Output options
    output_group = parser.add_argument_group("Output")
    output_group.add_argument(
        "--json-output",
        action="store_true",
        help="Output JSON lines instead of terminal UI",
    )
    output_group.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Log alerts to file (JSON lines)",
    )

    return parser


def _create_live_components(
    args: argparse.Namespace,
) -> tuple[Any, Any, Iterator[tuple[NDArray[Any], int | None]]]:
    """Create detector, calibrator, and data stream from CLI arguments."""
    detector_kwargs = dict(args.detector_kwargs)
    calibrator_kwargs = dict(args.calibrator_kwargs)

    # Add seed to detector kwargs if not provided
    if "random_state" not in detector_kwargs:
        detector_kwargs["random_state"] = args.detector_seed

    # Add window_size to calibrator kwargs if supported and not provided
    calibrator_kwargs = calibrator_window_kwargs(
        args.calibrator, args.calibrator_window, calibrator_kwargs
    )

    # Prepare CSV kwargs
    csv_kwargs: dict[str, Any] = {}
    if args.csv_target:
        csv_kwargs["target_column"] = args.csv_target
    if args.csv_timestamp:
        csv_kwargs["timestamp_column"] = args.csv_timestamp
    csv_kwargs["delimiter"] = args.csv_delimiter
    csv_kwargs["has_header"] = args.csv_header

    # Compute feature bounds for detectors that need them
    feature_mins, feature_maxes = resolve_live_feature_bounds(
        args.source,
        args.detector,
        detector_kwargs,
        max_points=args.max_points,
        csv_kwargs=csv_kwargs,
    )

    # Create detector and calibrator
    detector = get_detector(
        args.detector,
        feature_mins=feature_mins,
        feature_maxes=feature_maxes,
        **detector_kwargs,
    )
    calibrator = get_calibrator(args.calibrator, **calibrator_kwargs)

    # Create data stream
    stream = create_data_stream(args.source, max_points=args.max_points, **csv_kwargs)
    return detector, calibrator, stream


def run_terminal_dashboard(args: argparse.Namespace) -> int:
    """Run the terminal dashboard."""
    detector, calibrator, stream = _create_live_components(args)

    # Configure terminal dashboard
    config = TerminalConfig(
        width=args.width,
        height=args.height,
        max_features=args.max_features,
        history_length=args.history,
        refresh_rate=args.refresh_rate,
        show_labels=not args.no_labels,
        show_ribbon=not args.no_ribbon,
    )

    dashboard = TerminalDashboard(config)
    dashboard.set_metadata(
        detector_name=args.detector,
        calibrator_name=args.calibrator,
        threshold=args.threshold,
    )
    dashboard.start_timer()

    # Set up signal handler for graceful shutdown
    shutdown = {"flag": False}

    def signal_handler(signum: int, frame: Any) -> None:
        shutdown["flag"] = True

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    with contextlib.ExitStack() as stack, contextlib.suppress(KeyboardInterrupt):
        log_file = (
            stack.enter_context(open(args.log_file, "w", encoding="utf-8"))
            if args.log_file
            else None
        )
        stack.callback(dashboard.cleanup)
        for x, label in stream:
            if shutdown["flag"]:
                break

            # Score the point
            score = detector.fit_score_partial(x)
            calibrated = calibrator.fit_transform_partial(score)

            # Compute conformal bounds
            lower, upper = compute_conformal_bounds(calibrator, score)

            # Check alert
            alert = calibrated > args.threshold

            # Update dashboard
            dashboard.update(
                feature_vector=x,
                score=float(score),
                calibrated_score=float(calibrated),
                lower_bound=lower,
                upper_bound=upper,
                alert=alert,
                label=label,
            )

            # Log to file if specified
            if log_file:
                log_entry = {
                    "step": dashboard.state.step,
                    "timestamp": time.time(),
                    "features": x.tolist(),
                    "score": float(score),
                    "calibrated_score": float(calibrated),
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "alert": alert,
                    "label": label,
                }
                log_file.write(json.dumps(log_entry) + "\n")
                log_file.flush()

            # Control refresh rate
            time.sleep(args.refresh_rate)

    return 0


def run_web_dashboard(args: argparse.Namespace) -> int:
    """Run the web dashboard server."""
    # Import here to avoid dependency issues if not using web mode
    try:
        from .server import run_server
    except ImportError as e:
        print(f"Error: Web dashboard requires additional dependencies: {e}", file=sys.stderr)
        return 1

    return run_server(args)


def run_json_output(args: argparse.Namespace) -> int:
    """Run headless with JSON output."""
    detector, calibrator, stream = _create_live_components(args)

    for step, (x, label) in enumerate(stream):
        score = detector.fit_score_partial(x)
        calibrated = calibrator.fit_transform_partial(score)
        lower, upper = compute_conformal_bounds(calibrator, score)
        alert = calibrated > args.threshold

        output = {
            "step": step,
            "features": x.tolist(),
            "score": float(score),
            "calibrated_score": float(calibrated),
            "lower_bound": lower,
            "upper_bound": upper,
            "alert": alert,
            "label": label,
        }
        print(json.dumps(output))
        sys.stdout.flush()

    return 0


def main(argv: list[str] | None = None) -> int:
    """Main entry point for pysad-live CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_detectors:
        print("\n".join(available_detectors()))
        return 0
    if args.list_calibrators:
        print("\n".join(available_calibrators()))
        return 0
    if args.json_output:
        return run_json_output(args)
    if args.web:
        return run_web_dashboard(args)
    return run_terminal_dashboard(args)


if __name__ == "__main__":
    sys.exit(main())
