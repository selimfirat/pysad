"""Unified FastAPI + Gradio server for PySAD Studio and Live SSE Dashboard."""

from __future__ import annotations

import asyncio
import csv
import inspect
import io
import json
import os
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

import pysad
import pysad.models
from pysad.evaluation import AUROCMetric
from pysad.live.terminal import (
    available_calibrators,
    available_detectors,
    compute_conformal_bounds,
    get_calibrator,
    get_detector,
)
from pysad.utils import Data, generate_stream

try:
    from spaces.studio.app import build_demo
except ImportError:
    from app import build_demo  # Deployed standalone at Hugging Face Space root.

SPACE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPACE_DIR.parents[1] if len(SPACE_DIR.parents) > 1 else SPACE_DIR
MAX_ACTIVE_SESSIONS = 32
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_UPLOADS = 32
_LABEL_NAMES = {"label", "labels", "anomaly", "is_anomaly", "class", "target", "y"}

app = FastAPI(title="PySAD Studio & Live Streaming Dashboard", version=pysad.__version__)

_ACTIVE_INJECTIONS: dict[str, list[tuple[int, float]]] = {}
_UPLOAD_CACHE: OrderedDict[str, tuple[np.ndarray, np.ndarray | None, list[str]]] = OrderedDict()


class InjectPayload(BaseModel):
    """Spike injection request for an active SSE session."""

    feature_idx: int = 0
    magnitude_sigma: float = 6.0


def _local_data_dir(rel_path: str) -> str | None:
    for candidate in (SPACE_DIR / "data", REPO_ROOT / "examples" / "data"):
        if (candidate / rel_path).is_file():
            return str(candidate)
    return None


def _is_float(val: str) -> bool:
    try:
        float(val)
        return True
    except ValueError:
        return False


def _parse_csv_bytes(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    text = raw_bytes.decode("utf-8", errors="replace")
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if len(rows) < 10:
        raise ValueError("Uploaded CSV must contain at least 10 non-empty rows.")
    first = [c.strip() for c in rows[0]]
    has_header = any(c != "" and not _is_float(c) for c in first)
    headers = (
        [c or f"feature_{i}" for i, c in enumerate(first)]
        if has_header
        else [f"feature_{i}" for i in range(len(first))]
    )
    data_rows = (rows[1:] if has_header else rows)[:5000]

    num_cols: list[int] = []
    label_col: int | None = None
    for idx, col in enumerate(headers):
        vals = [r[idx].strip() if idx < len(r) else "" for r in data_rows]
        if sum(1 for v in vals if v != "" and _is_float(v)) < max(1, len(data_rows) // 2):
            continue
        if col.lower() in _LABEL_NAMES and label_col is None:
            parsed = [float(v) for v in vals if v != "" and _is_float(v)]
            if set(parsed) <= {0.0, 1.0}:
                label_col = idx
                continue
        num_cols.append(idx)
    if not num_cols:
        raise ValueError("Uploaded CSV has no numeric feature columns.")

    X = np.empty((len(data_rows), len(num_cols)), dtype=np.float64)
    for out_j, col_idx in enumerate(num_cols):
        last_val = 0.0
        for r_i, row in enumerate(data_rows):
            cell = row[col_idx].strip() if col_idx < len(row) else ""
            val = float(cell) if cell != "" and _is_float(cell) else last_val
            last_val = val
            X[r_i, out_j] = val

    y = None
    if label_col is not None:
        y = np.array(
            [
                int(float(r[label_col].strip()))
                if label_col < len(r) and _is_float(r[label_col].strip())
                else 0
                for r in data_rows
            ],
            dtype=int,
        )
    return X, y, [headers[i] for i in num_cols]


def _load_source_arrays(
    source: str, max_points: int, upload_id: str | None = None
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    n = max(100, min(5000, int(max_points)))
    if source == "synthetic":
        X, y = generate_stream(num_instances=n, num_features=4, random_state=42)
        return X.astype(np.float64), y.astype(int), [f"sensor_{i + 1}" for i in range(X.shape[1])]
    if source == "nyc_taxi":
        local_dir = _local_data_dir("nab/realKnownCause/nyc_taxi.csv")
        loader = Data(local_dir) if local_dir else Data()
        raw, y = loader.get_data(
            "nab/realKnownCause/nyc_taxi.csv", download=(local_dir is None), timestamps=True
        )
        X = raw[:n, 1:2].astype(np.float64)
        return X, y[:n].astype(int), ["passengers"]
    if source == "arrhythmia":
        local_dir = _local_data_dir("arrhythmia.mat")
        loader = Data(local_dir) if local_dir else Data()
        X, y = loader.get_data("arrhythmia.mat", download=(local_dir is None))
        return (
            X[:n].astype(np.float64),
            y[:n].astype(int),
            [f"attr_{i + 1}" for i in range(X.shape[1])],
        )
    if source == "creditcard":
        X, y = Data().get_data("creditcard/creditcard.arff", download=True)
        return (
            X[:n].astype(np.float64),
            y[:n].astype(int),
            ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"],
        )
    if source == "csv":
        if not upload_id or upload_id not in _UPLOAD_CACHE:
            raise HTTPException(status_code=400, detail="Missing or expired CSV upload_id.")
        X, y, names = _UPLOAD_CACHE[upload_id]
        return X[:n].copy(), y[:n].copy() if y is not None else None, names
    raise HTTPException(status_code=400, detail=f"Unknown data source: {source!r}")


def _compatible_detectors() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for name in available_detectors():
        cls = getattr(pysad.models, name)
        req = set(cls._required_init_params()) if hasattr(cls, "_required_init_params") else set()
        if "semantic_anchors" in req:
            continue
        kind = cls._effective_input_kind()
        if kind == "edge":
            continue
        doc = inspect.getdoc(cls) or f"{name} detector"
        items.append({"name": name, "input_kind": kind, "summary": doc.splitlines()[0].rstrip(".")})
    return items


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health and auto-discovered PySAD capability counts."""
    return {
        "status": "ok",
        "pysad_version": pysad.__version__,
        "active_sessions": len(_ACTIVE_INJECTIONS),
        "detectors": len(_compatible_detectors()),
        "calibrators": len(available_calibrators()),
    }


@app.get("/api/catalog")
def catalog() -> dict[str, Any]:
    """Return auto-discovered detectors, calibrators, and built-in stream presets."""
    return {
        "pysad_version": pysad.__version__,
        "detectors": _compatible_detectors(),
        "calibrators": available_calibrators(),
        "sources": [
            {"id": "synthetic", "label": "Synthetic Drift + Spikes (4 sensors)"},
            {"id": "nyc_taxi", "label": "NYC Taxi Demand (NAB, univariate)"},
            {"id": "arrhythmia", "label": "Arrhythmia (ODDS, 274 features)"},
            {"id": "creditcard", "label": "ULB Credit Card Fraud (30 features)"},
        ],
    }


@app.post("/api/upload")
async def upload_csv(file: UploadFile) -> dict[str, Any]:
    """Parse and cache an uploaded CSV file in bounded server memory."""
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV exceeds 2 MB limit.")
    try:
        X, y, names = _parse_csv_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    upload_id = uuid.uuid4().hex[:12]
    _UPLOAD_CACHE[upload_id] = (X, y, names)
    while len(_UPLOAD_CACHE) > MAX_UPLOADS:
        _UPLOAD_CACHE.popitem(last=False)
    return {
        "upload_id": upload_id,
        "num_points": int(len(X)),
        "feature_names": names,
        "has_labels": y is not None,
    }


@app.post("/api/sessions/{session_id}/inject")
def inject_spike(session_id: str, payload: InjectPayload) -> dict[str, Any]:
    """Queue a synthetic spike on the next arriving point of an active stream."""
    if session_id not in _ACTIVE_INJECTIONS:
        raise HTTPException(status_code=404, detail="Session not found or already closed.")
    _ACTIVE_INJECTIONS[session_id].append(
        (int(payload.feature_idx), float(payload.magnitude_sigma))
    )
    return {"queued": True, "session_id": session_id}


@app.get("/api/stream")
async def stream_sse(
    request: Request,
    source: str = Query("synthetic"),
    detector: str = Query("LODA"),
    calibrator: str = Query("ConformalProbabilityCalibrator"),
    threshold: float = Query(0.985, ge=0.5, le=0.9999),
    rate: float = Query(20.0, ge=1.0, le=120.0),
    max_points: int = Query(1200, ge=100, le=5000),
    calibrator_window: int = Query(300, ge=20, le=2000),
    upload_id: str | None = Query(None),
) -> StreamingResponse:
    """Stream prequential scores, conformal bounds, and alerts over Server-Sent Events."""
    if len(_ACTIVE_INJECTIONS) >= MAX_ACTIVE_SESSIONS:
        raise HTTPException(
            status_code=429, detail="Maximum concurrent live streams reached; retry shortly."
        )

    X, y, feature_names = _load_source_arrays(source, max_points=max_points, upload_id=upload_id)
    prefix = X[: min(100, len(X))]
    mins = prefix.min(axis=0)
    maxes = prefix.max(axis=0)
    span = np.where(maxes > mins, maxes - mins, 1.0)
    mins_pad, maxes_pad = mins - 0.1 * span, maxes + 0.1 * span

    det_cls = getattr(pysad.models, detector, None)
    kind = det_cls._effective_input_kind() if det_cls is not None else "multivariate"
    det_mins = mins_pad[:1] if kind in ("univariate", "timestamped") else mins_pad
    det_maxes = maxes_pad[:1] if kind in ("univariate", "timestamped") else maxes_pad
    try:
        model = get_detector(
            detector, feature_mins=det_mins, feature_maxes=det_maxes, random_state=0
        )
        cal_kwargs: dict[str, Any] = {}
        cal_cls_name = calibrator
        if "SPOT" in cal_cls_name.upper():
            level = min(0.95, max(0.80, threshold - 0.02))
            q = max(1e-4, min(1.0 - level - 1e-4, 1.0 - threshold))
            cal_kwargs = {
                "q": float(q),
                "num_init": min(100, len(X) // 3),
                "level": float(level),
                "depth": 0,
            }
        elif "window_size" in inspect.signature(get_calibrator(calibrator).__init__).parameters:
            cal_kwargs = {"window_size": int(calibrator_window)}
        cal = get_calibrator(calibrator, **cal_kwargs)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid detector or calibrator: {exc}"
        ) from exc

    session_id = uuid.uuid4().hex[:12]
    _ACTIVE_INJECTIONS[session_id] = []
    stds = np.where(np.std(X, axis=0) > 1e-8, np.std(X, axis=0), 1.0)
    delay = 1.0 / float(rate)

    async def event_generator():
        try:
            meta = {
                "type": "meta",
                "session_id": session_id,
                "detector": model.__class__.__name__,
                "calibrator": cal.__class__.__name__,
                "feature_names": feature_names,
                "threshold": float(threshold),
                "total_points": int(len(X)),
            }
            yield f"data: {json.dumps(meta)}\n\n"

            auroc_metric = AUROCMetric()
            warmup = min(100, len(X) // 5)
            for step in range(len(X)):
                if await request.is_disconnected():
                    break
                x = X[step].copy()
                injected_here = False
                pending_inj = _ACTIVE_INJECTIONS.get(session_id, [])
                while pending_inj:
                    fidx, sigma = pending_inj.pop(0)
                    if 0 <= fidx < len(x):
                        x[fidx] += sigma * float(stds[fidx])
                        injected_here = True

                if kind == "univariate":
                    x_in = x[:1]
                elif kind == "timestamped":
                    x_in = np.array([float(step * 1800), float(x[0])], dtype=np.float64)
                else:
                    x_in = x

                t0 = time.perf_counter()
                raw_score = float(model.fit_score_partial(x_in))
                us_pt = (time.perf_counter() - t0) * 1e6
                cal_score = float(cal.fit_transform_partial(raw_score))
                lower, upper = compute_conformal_bounds(cal, raw_score)
                alert = bool(step >= warmup and cal_score >= threshold)
                label = int(y[step]) if y is not None else None
                if label is not None and step >= warmup:
                    auroc_metric.update(label, raw_score)

                auroc_val: float | None = None
                if label is not None and step >= warmup + 10:
                    try:
                        auroc_val = round(float(auroc_metric.get()), 4)
                    except ValueError:
                        auroc_val = None

                payload = {
                    "type": "point",
                    "step": step,
                    "features": [round(float(v), 5) for v in x[:4]],
                    "score": round(raw_score, 6),
                    "calibrated_score": round(cal_score, 6),
                    "lower_bound": round(float(lower), 6),
                    "upper_bound": round(float(upper), 6),
                    "alert": alert,
                    "label": label,
                    "injected": injected_here,
                    "us_per_point": round(us_pt, 1),
                    "auroc": auroc_val,
                }
                yield f"data: {json.dumps(payload)}\n\n"
                await asyncio.sleep(delay)

            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        finally:
            _ACTIVE_INJECTIONS.pop(session_id, None)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/live", response_class=HTMLResponse)
def live_dashboard() -> HTMLResponse:
    """Serve the live SSE streaming dashboard page."""
    html = (SPACE_DIR / "live.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html)


app = gr.mount_gradio_app(app, build_demo(), path="/")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "7860"))
    )
