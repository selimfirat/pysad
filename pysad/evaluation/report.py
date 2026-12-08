from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _write_json_report(
    output_path: Path,
    metadata: dict[str, str | None],
    results: dict[str, float | None],
) -> None:
    document: dict[str, Any] = {
        "metadata": {key: value for key, value in metadata.items() if value is not None},
        "results": dict(results),
    }
    output_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _write_csv_report(
    output_path: Path,
    metadata: dict[str, str | None],
    results: dict[str, float | None],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "postprocessor", "dataset", "metric", "value"])
        for name, value in results.items():
            writer.writerow(
                [
                    metadata["model"] or "",
                    metadata["postprocessor"] or "",
                    metadata["dataset"] or "",
                    name,
                    "" if value is None else value,
                ]
            )


def _write_markdown_report(
    output_path: Path,
    metadata: dict[str, str | None],
    results: dict[str, float | None],
) -> None:
    lines: list[str] = ["# Evaluation Report", ""]
    if any(entry is not None for entry in metadata.values()):
        lines.extend(["| Metadata | Value |", "|---|---|"])
        for key, entry in metadata.items():
            if entry is not None:
                lines.append(f"| {key} | {entry} |")
        lines.append("")
    lines.extend(["| Metric | Value |", "|---|---|"])
    for name, value in results.items():
        lines.append(f"| {name} | {'' if value is None else value} |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_SUFFIX_FORMATS = {
    ".json": "json",
    ".csv": "csv",
    ".md": "markdown",
    ".markdown": "markdown",
}


def export_report(
    results: dict[str, float | None],
    path: str | Path,
    format: str = "json",
    *,
    model: str | None = None,
    postprocessor: str | None = None,
    dataset: str | None = None,
) -> None:
    """Write evaluation results to a report file.

    Takes the metric name to value mapping returned by
    :func:`~pysad.evaluation.evaluate_stream` or
    :func:`~pysad.evaluation.evaluate_postprocessor` and serializes it to JSON,
    CSV, or Markdown. ``None`` values are written as ``null`` in JSON and as an
    empty string in CSV and Markdown. Parent directories of ``path`` are created
    if they do not exist.

    Args:
        results (dict[str, float or None]): Metric names mapped to their final values.
        path (str or Path): Output file path. The extension is ignored unless
            ``format`` is ``"auto"``.
        format (str): One of ``"json"``, ``"csv"``, ``"markdown"``, or ``"auto"``.
            ``"auto"`` infers the format from the suffix of ``path``: ``.json``,
            ``.csv``, ``.md``, or ``.markdown``, ignoring case (Default="json").
        model (str or None): Optional model name recorded in the report (Default=None).
        postprocessor (str or None): Optional postprocessor or calibrator name
            (Default=None).
        dataset (str or None): Optional dataset name (Default=None).

    Raises:
        ValueError: If ``format`` is not supported, or if ``format`` is
            ``"auto"`` and the suffix of ``path`` is not one of the above.

    Examples:
        >>> import json
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pysad.evaluation import export_report
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     json_path = Path(tmpdir) / "report.json"
        ...     export_report({"AUROC": 0.92}, json_path, model="LODA")
        ...     payload = json.loads(json_path.read_text(encoding="utf-8"))
        ...     md_path = Path(tmpdir) / "report.md"
        ...     export_report({"AUROC": 0.92}, md_path, format="auto", model="LODA")
        ...     first_line = md_path.read_text(encoding="utf-8").splitlines()[0]
        >>> payload["results"]
        {'AUROC': 0.92}
        >>> first_line
        '# Evaluation Report'
    """
    output_path = Path(path)
    if format == "auto":
        format = _SUFFIX_FORMATS.get(output_path.suffix.lower(), "")
        if not format:
            raise ValueError(
                f"Cannot infer report format from suffix {output_path.suffix!r}. "
                "Use .json, .csv, .md, or .markdown, or pass format explicitly."
            )

    metadata: dict[str, str | None] = {
        "model": model,
        "postprocessor": postprocessor,
        "dataset": dataset,
    }

    writers = {
        "json": _write_json_report,
        "csv": _write_csv_report,
        "markdown": _write_markdown_report,
    }
    writer = writers.get(format)
    if writer is None:
        raise ValueError(
            f"Unsupported report format: {format!r}. Use 'json', 'csv', 'markdown', or 'auto'."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer(output_path, metadata, results)
