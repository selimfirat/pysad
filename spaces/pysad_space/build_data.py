"""Build benchmark_data.json for the unified PySAD Hugging Face Space."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "docs") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "docs"))

from _autodiscover import collect_bibtex  # noqa: E402

import pysad  # noqa: E402
import pysad.models  # noqa: E402
import pysad.transform.probability_calibration as prob_cal  # noqa: E402
from pysad.utils import Data  # noqa: E402
from pysad.utils._datasets import (  # noqa: E402
    _LICENSES,
    _SOURCES,
    _TSB_DRIFT_ARCHIVE_CHECKSUM,
)

_CLASS_RE = re.compile(r":class:`(?:([^<`]+)\s*<)?~?([A-Za-z0-9_.]+)>?`")
_LINK_RE = re.compile(r"`([^`<]+?)\s*<([^>]+)>`__?")
_ROLE_RE = re.compile(r":[a-z]+(?::[a-z]+)?:`(?:([^<`]+)\s*<)?~?([^>`]+)>?`")
_CODE_RE = re.compile(r"``([^`]+)``")
_CITE_RE = re.compile(r":cite(?::[a-z]+)?:`([^`]+)`")

_COMPARE_SUITES = {
    "pyod": "PyOD",
    "river": "River",
    "capymoa": "CapyMOA",
    "alibi_detect": "Alibi Detect",
    "streamad": "StreamAD",
}

_URL_REPO = "https://github.com/selimfirat/pysad"
_URL_DOCS = "https://pysad.readthedocs.io/en/stable/"
_URL_DOCS_LATEST = "https://pysad.readthedocs.io/en/latest/"
_URL_SPACE = "https://huggingface.co/spaces/selimfirat/pysad-space"
_URL_SPACE_STATIC = "https://selimfirat-pysad-space.static.hf.space/"
_URL_STUDIO = "https://huggingface.co/spaces/selimfirat/pysad-studio"
_URL_MCP = "https://huggingface.co/spaces/selimfirat/pysad-mcp"
_ACCESS_OPEN_AUTO = "Open / Auto-Download"

_PYSAD_BIBTEX = """@article{yilmaz2020pysad,
  title={PySAD: A Streaming Anomaly Detection Framework in Python},
  author={Yilmaz, Selim Firat and Kozat, Suleyman Serdar},
  journal={arXiv preprint arXiv:2009.02572},
  year={2020},
  doi={10.48550/arXiv.2009.02572},
  url={https://arxiv.org/abs/2009.02572}
}"""

_GUIDE_FIELDS = (
    "title",
    "kind",
    "access_tier",
    "access_label",
    "can_redistribute",
    "official_url",
    "mirror_url",
    "checksum_mode",
    "label_format",
    "legal_steps",
    "snippet",
)


def _guide_entry(row: tuple[Any, ...], redistribution_label: str | None = None) -> dict[str, Any]:
    """Build a normalized legal/provenance entry for a dataset collection."""
    entry: dict[str, Any] = dict(zip(_GUIDE_FIELDS, row, strict=True))
    if redistribution_label is not None:
        entry["redistribution_label"] = redistribution_label
    return entry


# Detailed legal metadata per dataset collection in pysad.utils._datasets._SOURCES.
_DATASET_GUIDE: dict[str, dict[str, Any]] = {
    "odds": _guide_entry(
        (
            "ODDS Multivariate Outlier Detection Datasets",
            "Multivariate tabular (17 datasets)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "http://odds.cs.stonybrook.edu/",
            "https://github.com/yzhao062/pyod/tree/bd110115c680d29561dd7e05d8f4b7af4f3512f7/notebooks/data",
            "Per-file SHA-256 (17 .mat files)",
            "1 = anomaly class, 0 = normal (vertebral.mat labels are inverted by PySAD so unhealthy patients = 1).",
            [
                "Download automatically via Data().get_data('cardio.mat') from the pinned PyOD mirror commit.",
                "Verify per-file SHA-256 automatically on download (enforced by pysad.utils.Data).",
                "Cite the Stony Brook ODDS repository (Rayana, 2016) and note original UCI/source attribution per dataset.",
            ],
            'from pysad.utils import Data\nX, y = Data().get_data("cardio.mat")',
        )
    ),
    "nab": _guide_entry(
        (
            "Numenta Anomaly Benchmark (NAB)",
            "Univariate time series (58 series)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "https://github.com/numenta/NAB",
            "https://github.com/numenta/NAB/tree/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140",
            "Per-file SHA-256 (58 CSVs + combined_windows.json)",
            "1 inside official NAB anomaly windows from combined_windows.json, 0 elsewhere.",
            [
                "Use commit ea702d75 or later of numenta/NAB, which is licensed under MIT (earlier commits were AGPL-3.0).",
                "Download automatically via Data().get_data('nab/realKnownCause/nyc_taxi.csv').",
                "Follow MIT attribution when redistributing series or derived subsets.",
            ],
            'from pysad.utils import Data\nX, y = Data().get_data("nab/realKnownCause/nyc_taxi.csv", timestamps=True)',
        )
    ),
    "nab-real-world": _guide_entry(
        (
            "NAB Real-World Subset",
            "Univariate time series (47 real series)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "https://github.com/numenta/NAB",
            "https://github.com/numenta/NAB/tree/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140",
            "Per-file SHA-256 (47 real-world CSVs + combined_windows.json)",
            "1 inside official NAB anomaly windows, 0 elsewhere. Excludes the 11 artificial series.",
            [
                "Same MIT-licensed numenta/NAB commit ea702d75 as the full NAB loader.",
                "List series with Data.datasets('nab-real-world') to exclude synthetic files.",
            ],
            'from pysad.utils import Data\nseries = Data.datasets("nab-real-world")\nX, y = Data().get_data(series[0])',
        )
    ),
    "ucr": _guide_entry(
        (
            "UCR Time Series Anomaly Archive (2021)",
            "Univariate time series (250 series)",
            "upstream_only",
            "Upstream Download Only (No Redistribution)",
            False,
            "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/",
            "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip",
            "Archive SHA-256 (UCR_TimeSeriesAnomalyDatasets2021.zip)",
            "1 inside the inclusive 1-based [start, end] range encoded in each filename, 0 elsewhere.",
            [
                "The UCR archive does not grant a public redistribution license; do NOT mirror or bundle it into third-party datasets or Spaces.",
                "Obtain directly from the authors' UCR portal or via Data().get_data(...) which fetches from cs.ucr.edu and verifies the archive SHA-256.",
                "Cite Wu and Keogh (TKDE 2021, Current Time Series Anomaly Detection Benchmarks are Flawed).",
            ],
            'from pysad.utils import Data\nname = Data.datasets("ucr")[24]\nX, y = Data().get_data(name)',
        )
    ),
    "kddcup99": _guide_entry(
        (
            "KDD Cup 99 HTTP Intrusion Stream",
            "Multivariate drift stream (3 log features, 58,724 points)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "https://www.openml.org/d/1113",
            "https://openml.org/data/v1/download/53996/KDDCup99.arff",
            "File SHA-256 (KDDCup99.arff)",
            "1 = attack connections, 0 = normal connections (filtered to logged-in HTTP traffic in arrival order).",
            [
                "Hosted on OpenML as dataset 1113 (KDDCup99.arff); OpenML terms apply.",
                "Download directly via Data().get_data('kddcup99/http.csv') with SHA-256 verification.",
            ],
            'from pysad.utils import Data\nX, y = Data().get_data("kddcup99/http.csv")',
        )
    ),
    "smd": _guide_entry(
        (
            "Server Machine Dataset (SMD)",
            "Multivariate telemetry (28 machines x 38 features)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "https://github.com/NetManAIOps/OmniAnomaly",
            "https://github.com/NetManAIOps/OmniAnomaly/tree/7fb0e0ac192499aa3d209ca3eb50be0d99e2d255/ServerMachineDataset",
            "Per-file SHA-256 (28 test files + 28 label files)",
            "1 = anomalous minute from matching test_label file, 0 = normal.",
            [
                "Published by NetManAIOps/OmniAnomaly under the MIT license.",
                "Download test halves automatically via Data().get_data('smd/machine-1-1.txt').",
                "Cite Su et al. (KDD 2019, Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network).",
            ],
            'from pysad.utils import Data\nX, y = Data().get_data("smd/machine-1-1.txt")',
        )
    ),
    "smap": _guide_entry(
        (
            "NASA SMAP Satellite Telemetry",
            "Multivariate telemetry (54 channels x 25 features)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "https://github.com/khundman/telemanom",
            "https://github.com/imperial-qore/TranAD/tree/7ffb98d0b819b5c650ff8177600f0bd6573b3a05/data/SMAP_MSL",
            "Per-file SHA-256 (54 .npy channels + labeled_anomalies.csv)",
            "1 inside Telemanom anomaly index ranges, 0 elsewhere.",
            [
                "Telemanom data is BSD-style (Caltech/NASA); channel arrays are fetched from TranAD (BSD-3-Clause) and labels from Telemanom.",
                "Download automatically via Data().get_data('smap/P-1.npy').",
                "Cite Hundman et al. (KDD 2018).",
            ],
            'from pysad.utils import Data\nX, y = Data().get_data("smap/P-1.npy")',
        )
    ),
    "msl": _guide_entry(
        (
            "NASA MSL Curiosity Rover Telemetry",
            "Multivariate telemetry (27 channels x 55 features)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "https://github.com/khundman/telemanom",
            "https://github.com/imperial-qore/TranAD/tree/7ffb98d0b819b5c650ff8177600f0bd6573b3a05/data/SMAP_MSL",
            "Per-file SHA-256 (27 .npy channels + labeled_anomalies.csv)",
            "1 inside Telemanom anomaly index ranges, 0 elsewhere.",
            [
                "Same BSD-style Telemanom / BSD-3-Clause TranAD provenance as SMAP.",
                "Download automatically via Data().get_data('msl/M-6.npy').",
                "Cite Hundman et al. (KDD 2018).",
            ],
            'from pysad.utils import Data\nX, y = Data().get_data("msl/M-6.npy")',
        )
    ),
    "insects": _guide_entry(
        (
            "INSECTS Optical Sensor Drift Streams",
            "Multivariate drift stream (4 streams x 33 features)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "https://github.com/yoonseok/ARCUS",
            "https://drive.google.com/drive/folders/1CLt68M6q2V8l3nX6H5b2X9N9S2v8d2qB",
            "Per-file SHA-256 (4 CSV streams)",
            "1 = southern house mosquito (anomaly class, ~1.2%), 0 = other species.",
            [
                "Licensed under CC BY 4.0 (Souza et al., 2020; ARCUS drift formulation by Yoon et al., 2022).",
                "Download automatically via Data().get_data('insects/abrupt.csv').",
                "Provide CC BY 4.0 attribution when reusing or sharing.",
            ],
            'from pysad.utils import Data\nX, y = Data().get_data("insects/abrupt.csv")',
        )
    ),
    "creditcard": _guide_entry(
        (
            "ULB Credit Card Fraud Transactions",
            "Multivariate tabular stream (284,807 points x 30 features)",
            "open_auto",
            _ACCESS_OPEN_AUTO,
            True,
            "https://www.openml.org/d/1597",
            "https://openml.org/data/v1/download/1673544/creditcard.arff",
            "File SHA-256 (creditcard.arff)",
            "1 = fraudulent transaction (Class column), 0 = genuine transaction.",
            [
                "OpenML dataset 1597 (v1): ODbL 1.0 for the database and DbCL 1.0 for its contents.",
                "Download automatically via Data().get_data('creditcard/creditcard.arff').",
                "Comply with ODbL 1.0 Share-Alike / attribution terms if redistributing the database.",
            ],
            'from pysad.utils import Data\nX, y = Data().get_data("creditcard/creditcard.arff")',
        )
    ),
    "tsb-drift": _guide_entry(
        (
            "TSB-drift Distribution-Drift Benchmark",
            "Multivariate drift stream (75 series)",
            "upstream_only",
            "Upstream Download Only (Mixed Upstream Licenses)",
            False,
            "https://thedatum.org/tsb-ad/",
            "https://www.thedatum.org/datasets/TSB-AD-M.zip",
            f"Archive SHA-256 {_TSB_DRIFT_ARCHIVE_CHECKSUM} (TSB-AD-M.zip)",
            "1 = anomaly, 0 = normal (last column of each extracted CSV).",
            [
                "Cite Parrino et al. (KDD 2026) for the TSB-drift selection and the TSB-AD authors for the curation.",
                "Series inside TSB-AD-M.zip keep the licenses of their source datasets (for example SWaT, SMD, and SMAP), so check each source's terms before you share extracted files.",
                "Download the archive from thedatum.org with Data().get_data(name), where name comes from Data.datasets('tsb-drift'). Do not mirror it.",
            ],
            'from pysad.utils import Data\nname = Data.datasets("tsb-drift")[0]\nX, y = Data().get_data(name)',
        ),
        redistribution_label="Check each upstream license before redistributing",
    ),
    "yahoo": _guide_entry(
        (
            "Yahoo S5 Webscope A1Benchmark",
            "Univariate production traffic (67 series)",
            "agreement_required",
            "Signed Agreement Required (Academic / Non-Commercial)",
            False,
            "https://webscope.sandbox.yahoo.com/catalog.php?datatype=s&did=70",
            "https://github.com/ayyzenn/Real-Time-Anomaly-Detection-in-Kubernetes-Cluster-using-Three-Way-Decisions/tree/79453c498fef5bc23310682355e1dea1fb191b97/yahoo_data",
            "Per-file SHA-256 (67 CSV files)",
            "1 = anomaly point, 0 = normal point (single feature: value).",
            [
                "Request access and sign the Yahoo Webscope Data Sharing Agreement at webscope.sandbox.yahoo.com (academic, non-commercial research only).",
                "Do NOT redistribute Yahoo S5 data files in public repositories, Hugging Face datasets, or commercial products.",
                "Once authorized, load with Data().get_data('yahoo/real_1.csv') or point PYSAD_DATA_DIR to your local Yahoo Webscope directory.",
            ],
            'from pysad.utils import Data\n# Requires signed Yahoo Webscope Data Sharing Agreement\nX, y = Data().get_data("yahoo/real_1.csv")',
        )
    ),
    "swat": _guide_entry(
        (
            "SWaT (Secure Water Treatment, iTrust SUTD)",
            "Multivariate industrial CPS (51 sensors/actuators)",
            "agreement_required",
            "Request / Usage Terms Required (No Redistribution)",
            False,
            "https://itrust.sutd.edu.sg/itrust-labs_datasets/",
            "https://paddlets.bj.bcebos.com/",
            "Per-file SHA-256 (swat_train.csv, swat_test.csv)",
            "1 = attack, 0 = normal operation (51 sensor and actuator readings).",
            [
                "Request official research access from iTrust, Singapore University of Technology and Design (SUTD).",
                "Follow iTrust terms of usage: credit iTrust/SUTD in publications and do NOT redistribute raw files.",
                "Load via Data().get_data('swat/swat_test.csv') or place authorized local files in PYSAD_DATA_DIR/swat/.",
            ],
            'from pysad.utils import Data\n# Free for research upon request from iTrust, SUTD (do not redistribute)\nX, y = Data().get_data("swat/swat_test.csv")',
        )
    ),
}


def _clean_rst(text: str) -> str:
    """Strip Sphinx RST markup into plain readable text without em/en dashes."""
    value = _CITE_RE.sub("", text.strip())
    value = re.sub(r"\(\s*\)", "", value)
    value = _CLASS_RE.sub(lambda m: m.group(1) or m.group(2).split(".")[-1], value)
    value = _LINK_RE.sub(lambda m: m.group(1), value)
    value = _ROLE_RE.sub(lambda m: m.group(1) or m.group(2).split(".")[-1], value)
    value = _CODE_RE.sub(lambda m: m.group(1), value)
    value = value.replace("\u2014", "-").replace("\u2013", "-")
    value = re.sub(r"\s+([.,;:])", r"\1", " ".join(value.split()))
    return value


def _extract_class_name(cell: str) -> str | None:
    """Extract PySAD class name from an RST cell if present."""
    match = _CLASS_RE.search(cell)
    if match:
        return match.group(2).split(".")[-1]
    return None


def _extract_link(cell: str) -> tuple[str, str | None]:
    """Return `(text, url)` from an RST link cell."""
    match = _LINK_RE.search(cell)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return _clean_rst(cell), None


def _parse_number(raw: str) -> tuple[float | None, bool, bool]:
    """Parse formatted numeric cell with optional `**bold**` / `*italic*` markers."""
    s = raw.strip()
    is_best = False
    below_chance = False
    if s.startswith("**") and s.endswith("**") and len(s) > 4:
        is_best = True
        s = s[2:-2]
    elif s.startswith("*") and s.endswith("*") and len(s) > 2:
        below_chance = True
        s = s[1:-1]
    s = s.replace(",", "").strip()
    if not s or s.lower() in {"nan", "na", "n/a", "-"}:
        return None, is_best, below_chance
    try:
        return float(s), is_best, below_chance
    except ValueError:
        return None, is_best, below_chance


def _read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return [], []
    return rows[0], rows[1:]


def _parse_summary_cell(item: dict[str, Any], header: str, raw: str) -> None:
    if header == "Detector":
        cls_name = _extract_class_name(raw)
        item["detector"] = cls_name or _clean_rst(raw)
        item["display_name"] = _clean_rst(raw)
        return
    if header == "Commit":
        text, url = _extract_link(raw)
        item["commit"] = text
        item["commit_url"] = url
        return
    num, _, _ = _parse_number(raw)
    key = header.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("%", "pct")
    item[key] = num if num is not None else _clean_rst(raw)


def _parse_summary_csv(path: Path) -> list[dict[str, Any]]:
    headers, rows = _read_csv_rows(path)
    out: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for idx, header in enumerate(headers):
            raw = row[idx] if idx < len(row) else ""
            _parse_summary_cell(item, header, raw)
        out.append(item)
    return out


def _parse_matrix_csv(path: Path) -> dict[str, Any]:
    headers, rows = _read_csv_rows(path)
    columns = [_clean_rst(h) for h in headers]
    parsed_rows: list[dict[str, Any]] = []
    for row in rows:
        cells: list[dict[str, Any]] = []
        for idx, raw in enumerate(row):
            if idx == 0:
                cells.append({"text": _clean_rst(raw)})
            else:
                num, is_best, below_chance = _parse_number(raw)
                cells.append(
                    {
                        "value": num,
                        "text": _clean_rst(raw.strip("*")),
                        "is_best": is_best,
                        "below_chance": below_chance,
                    }
                )
        parsed_rows.append({"dataset": _clean_rst(row[0]), "cells": cells})
    return {"columns": columns, "rows": parsed_rows}


def _parse_plain_csv(path: Path) -> list[dict[str, Any]]:
    headers, rows = _read_csv_rows(path)
    out: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for idx, header in enumerate(headers):
            raw = row[idx] if idx < len(row) else ""
            if header in {"Detector", "Calibrator"}:
                cls_name = _extract_class_name(raw)
                item[header.lower()] = cls_name or _clean_rst(raw)
                item["display_name"] = _clean_rst(raw)
                item["is_pysad"] = cls_name is not None
            else:
                num, _, _ = _parse_number(raw)
                key = header.lower().replace(" ", "_").replace("(", "").replace(")", "")
                item[key] = num if num is not None else _clean_rst(raw)
        out.append(item)
    return out


def _parse_bib_metadata(bib_text: str) -> dict[str, dict[str, str]]:
    """Extract lightweight title/author/year fields per BibTeX key."""
    entries: dict[str, dict[str, str]] = {}
    for match in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text):
        key = match.group(1)
        start = match.end()
        end = bib_text.find("\n@", start)
        block = bib_text[start : end if end != -1 else len(bib_text)]
        info: dict[str, str] = {"key": key}
        for field in ("title", "author", "year", "booktitle", "journal"):
            fm = re.search(rf"\b{field}\s*=\s*\{{(.*?)\}}", block, flags=re.S | re.I)
            if fm:
                cleaned = " ".join(fm.group(1).replace("{", "").replace("}", "").split())
                info[field] = cleaned.replace("\u2014", "-").replace("\u2013", "-")
        entries[key] = info
    return entries


def _build_detector_catalog(
    odds_summary: list[dict[str, Any]],
    drift_summary: list[dict[str, Any]],
    nab_summary: list[dict[str, Any]],
    ucr_summary: list[dict[str, Any]],
    bib_map: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    odds_by_name = {row["detector"]: row for row in odds_summary}
    drift_by_name = {row["detector"]: row for row in drift_summary}
    nab_by_name = {
        row["detector"]: row
        for row in nab_summary
        if not str(row.get("display_name", "")).endswith("shingles")
    }
    ucr_by_name = {row["detector"]: row for row in ucr_summary}

    catalog: list[dict[str, Any]] = []
    for name in pysad.models.__all__:
        cls = getattr(pysad.models, name)
        if not getattr(cls, "_is_detector", True):
            continue
        sig = inspect.signature(cls.__init__)
        doc = inspect.getdoc(cls) or f"{name} streaming anomaly detector."
        first_line = _clean_rst(doc.splitlines()[0]).rstrip(" .")
        cite_keys = []
        for grp in _CITE_RE.findall(doc):
            cite_keys.extend(k.strip() for k in grp.split(",") if k.strip())
        citations = [bib_map[k] for k in cite_keys if k in bib_map]
        required_params = (
            list(cls._required_init_params()) if hasattr(cls, "_required_init_params") else []
        )
        requires_bounds = bool(
            set(required_params) & {"feature_mins", "feature_maxes", "min_val", "max_val"}
        )
        is_seasonal = (
            "period" in sig.parameters
            or "seasonal" in name.lower()
            or "holtwinters" in name.lower()
        )
        odds_row = odds_by_name.get(name, {})
        drift_row = drift_by_name.get(name, {})
        nab_row = nab_by_name.get(name, {})
        ucr_row = ucr_by_name.get(name, {})

        input_kind = cls._effective_input_kind()
        playground_supported = input_kind != "edge" and name != "ZeroShotEmbeddingDetector"

        catalog.append(
            {
                "name": name,
                "input_kind": input_kind,
                "output_kind": getattr(cls, "_output_kind", "score"),
                "has_decision_rule": bool(getattr(cls, "_has_decision_rule", False)),
                "has_explain": hasattr(cls, "explain_partial"),
                "playground_supported": playground_supported,
                "required_params": required_params,
                "requires_bounds": requires_bounds,
                "supports_random_state": "random_state" in sig.parameters,
                "is_seasonal": is_seasonal,
                "has_window": "window_size" in sig.parameters or "window_length" in sig.parameters,
                "summary": first_line,
                "citations": citations,
                "odds_rank": odds_row.get("mean_rank"),
                "odds_auroc": odds_row.get("mean_auroc"),
                "odds_ms": odds_row.get("time_per_point_ms"),
                "drift_rank": drift_row.get("mean_rank"),
                "drift_auroc": drift_row.get("mean_auroc"),
                "drift_ms": drift_row.get("time_per_point_ms"),
                "nab_standard": nab_row.get("standard"),
                "nab_auroc": nab_row.get("auroc"),
                "nab_ms": nab_row.get("time_ms"),
                "ucr_solved_pct": ucr_row.get("solved_pct"),
                "ucr_auroc": ucr_row.get("auroc"),
                "docs_url": f"{_URL_DOCS}api/models.html#pysad.models.{name}",
                "playground_url": f"{_URL_SPACE_STATIC}?tab=playground&detectors={name}",
                "studio_url": _URL_STUDIO,
            }
        )
    return catalog


def _build_calibrator_catalog() -> list[dict[str, Any]]:
    calibrators: list[dict[str, Any]] = []
    for name in prob_cal.__all__:
        cls = getattr(prob_cal, name)
        doc = inspect.getdoc(cls) or f"{name} probability calibrator."
        first_line = _clean_rst(doc.splitlines()[0]).rstrip(" .")
        sig = inspect.signature(cls.__init__)
        calibrators.append(
            {
                "name": name,
                "summary": first_line,
                "has_window": "window_size" in sig.parameters,
                "docs_url": f"{_URL_DOCS}api/transform.html#pysad.transform.probability_calibration.{name}",
            }
        )
    return calibrators


def _build_dataset_catalog() -> list[dict[str, Any]]:
    collections: list[dict[str, Any]] = []
    for source_id in _SOURCES:
        guide = _DATASET_GUIDE[source_id]
        files = Data.datasets(source_id)
        lic_key = "nab" if source_id == "nab-real-world" else source_id
        license_text = _clean_rst(_LICENSES.get(lic_key, ""))
        file_entries: list[dict[str, str]] = []
        for f in files:
            meta = Data.metadata(f)
            file_entries.append(
                {
                    "name": f,
                    "source": meta["source"],
                    "checksum": meta["checksum"],
                }
            )
        collections.append(
            {
                "id": source_id,
                "title": guide["title"],
                "kind": guide["kind"],
                "num_files": len(files),
                "access_tier": guide["access_tier"],
                "access_label": guide["access_label"],
                "can_redistribute": guide["can_redistribute"],
                "redistribution_label": guide.get("redistribution_label", ""),
                "license": license_text,
                "official_url": guide["official_url"],
                "mirror_url": guide["mirror_url"],
                "checksum_mode": guide["checksum_mode"],
                "label_format": guide["label_format"],
                "legal_steps": guide["legal_steps"],
                "snippet": guide["snippet"],
                "files": file_entries,
            }
        )
    return collections


def _build_unified_comparisons(comparisons: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine all libraries onto one unified list using PyOD's host timings for PySAD."""

    def _row_entry(row: dict[str, Any], library: str, library_slug: str) -> dict[str, Any]:
        display_name = str(row.get("display_name") or row.get("detector") or "")
        return {
            "library": library,
            "library_slug": library_slug,
            "detector": row.get("detector", display_name),
            "display_name": display_name,
            "short_name": display_name.split(".")[-1],
            "mean_auroc": row.get("mean_auroc"),
            "mean_aupr": row.get("mean_aupr"),
            "time_per_point_ms": row.get("time_per_point_ms"),
            "version": row.get("version"),
            "is_pysad": bool(row.get("is_pysad")),
            "pairwise_rank": row.get("mean_rank"),
        }

    unified: list[dict[str, Any]] = [
        _row_entry(row, "PySAD", "pysad")
        for row in comparisons.get("pyod", {}).get("rows", [])
        if row.get("is_pysad")
    ]
    for slug, entry in comparisons.items():
        label = str(entry.get("label") or slug)
        for row in entry.get("rows", []):
            if not row.get("is_pysad"):
                unified.append(_row_entry(row, label, slug))

    unified.sort(
        key=lambda r: (
            -(r["mean_auroc"] if isinstance(r["mean_auroc"], (int, float)) else -1.0),
            r["time_per_point_ms"]
            if isinstance(r["time_per_point_ms"], (int, float))
            else float("inf"),
        )
    )
    return unified


def _discover_notebooks(root: Path) -> list[dict[str, Any]]:
    """Auto-discover JupyterLite notebooks in ``examples/*.ipynb``."""
    examples_dir = root / "examples"
    discovered: list[dict[str, Any]] = []
    if not examples_dir.is_dir():
        return discovered
    for nb_path in sorted(examples_dir.glob("*.ipynb")):
        raw = json.loads(nb_path.read_text(encoding="utf-8"))
        gallery = raw.get("metadata", {}).get("pysad_gallery", {})
        title = gallery.get("title")
        summary = gallery.get("summary")
        if not title or not summary:
            for cell in raw.get("cells", []):
                if cell.get("cell_type") != "markdown":
                    continue
                lines = [ln.strip() for ln in "".join(cell.get("source", ())).splitlines()]
                if not title:
                    for ln in lines:
                        if ln.startswith("# "):
                            title = ln[2:].strip()
                            break
                if not summary:
                    for ln in lines:
                        if ln and not ln.startswith("#") and not ln.startswith("[!["):
                            summary = ln
                            break
                if title and summary:
                    break
        discovered.append(
            {
                "path": nb_path.name,
                "title": title or nb_path.stem.replace("_", " ").title(),
                "category": gallery.get("category", "Examples"),
                "order": int(gallery.get("order", 999)),
                "summary": summary or "",
                "modules": list(gallery.get("modules", [])),
            }
        )
    discovered.sort(key=lambda item: (item["order"], item["path"]))
    return discovered


def build_benchmark_data(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Assemble the complete JSON payload for spaces/pysad_space/."""
    bench_dir = root / "benchmarks" / "results"
    meta = json.loads((bench_dir / "benchmark_meta.json").read_text(encoding="utf-8"))
    bib_text, _ = collect_bibtex(root)
    bib_map = _parse_bib_metadata(bib_text)

    odds_summary = _parse_summary_csv(bench_dir / "summary.csv")
    drift_summary = _parse_summary_csv(bench_dir / "drift_summary.csv")
    nab_summary = _parse_summary_csv(bench_dir / "univariate.csv")
    nab_seasonal = _parse_summary_csv(bench_dir / "univariate_seasonal.csv")
    ucr_summary = _parse_summary_csv(bench_dir / "univariate_ucr.csv")

    comparisons = {}
    for slug, label in _COMPARE_SUITES.items():
        comparisons[slug] = {
            "label": label,
            "rows": _parse_plain_csv(bench_dir / f"comparison_{slug}.csv"),
        }

    detectors = _build_detector_catalog(
        odds_summary=odds_summary,
        drift_summary=drift_summary,
        nab_summary=nab_summary,
        ucr_summary=ucr_summary,
        bib_map=bib_map,
    )
    notebooks = _discover_notebooks(root)
    default_nb = notebooks[0]["path"] if notebooks else "nyc_taxi_alerts.ipynb"

    return {
        "pysad_version": pysad.__version__,
        "bibtex": _PYSAD_BIBTEX,
        "meta": meta,
        "links": {
            "repo": _URL_REPO,
            "docs": _URL_DOCS,
            "space": _URL_SPACE,
            "space_static": _URL_SPACE_STATIC,
            "notebooks": f"./notebooks/lab/index.html?path={default_nb}",
            "studio": _URL_STUDIO,
            "mcp": _URL_MCP,
            "live_docs": f"{_URL_DOCS_LATEST}guides/live_dashboard.html",
            "mcp_docs": f"{_URL_DOCS_LATEST}guides/mcp.html",
        },
        "notebooks": notebooks,
        "odds": {
            "summary": odds_summary,
            "auroc": _parse_matrix_csv(bench_dir / "auroc.csv"),
            "aupr": _parse_matrix_csv(bench_dir / "aupr.csv"),
            "datasets": _parse_plain_csv(bench_dir / "datasets.csv"),
        },
        "drift": {
            "summary": drift_summary,
            "auroc": _parse_matrix_csv(bench_dir / "drift_auroc.csv"),
            "aupr": _parse_matrix_csv(bench_dir / "drift_aupr.csv"),
            "streams": _parse_plain_csv(bench_dir / "drift_streams.csv"),
        },
        "univariate": {
            "nab": nab_summary,
            "nab_seasonal": nab_seasonal,
            "ucr": ucr_summary,
        },
        "comparisons": comparisons,
        "comparisons_all": _build_unified_comparisons(comparisons),
        "calibration": _parse_plain_csv(bench_dir / "alerts.csv"),
        "dimensions": _parse_plain_csv(bench_dir / "dimensions.csv"),
        "memory": _parse_plain_csv(bench_dir / "memory.csv"),
        "detectors": detectors,
        "calibrators": _build_calibrator_catalog(),
        "datasets": _build_dataset_catalog(),
    }


def main() -> None:
    """Write benchmark_data.json to the target path."""
    parser = argparse.ArgumentParser(description="Build unified PySAD Space data JSON.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "benchmark_data.json",
        help="Destination JSON path.",
    )
    args = parser.parse_args()
    payload = build_benchmark_data(REPO_ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(
        f"Wrote {args.out} ({args.out.stat().st_size:,} bytes, {len(payload['detectors'])} detectors, {len(payload['datasets'])} dataset collections)"
    )


if __name__ == "__main__":
    main()
