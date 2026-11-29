"""Shared kernel loading, timing, memory measurement, and CLI helpers for benchmarks."""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import time
import tracemalloc
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from statistics import median
from types import ModuleType

import numpy as np

_MODULE_NAME = "pysad_kernels"
_ARTIFACT_NAMES = (
    "libpysad_kernels.dylib",
    "libpysad_kernels.so",
    "pysad_kernels.dll",
)


def _find_release_artifact() -> Path:
    """Return the release artifact from the local Cargo build."""
    release_dir = Path(__file__).resolve().parents[1] / "rust" / "target" / "release"
    for name in _ARTIFACT_NAMES:
        artifact = release_dir / name
        if artifact.exists():
            return artifact
    return release_dir / _ARTIFACT_NAMES[0]


def load_rust_kernels(extension: Path | None = None) -> ModuleType:
    """Load the PyO3 module from an installed package or a Cargo artifact.

    Args:
        extension: Optional path to a compiled extension.

    Returns:
        The imported ``pysad_kernels`` module.

    Raises:
        FileNotFoundError: If the requested extension does not exist.
        ImportError: If Python cannot load the extension.
    """
    if extension is None:
        try:
            return import_module(_MODULE_NAME)
        except ImportError:
            extension = _find_release_artifact()

    if not extension.exists():
        raise FileNotFoundError(f"Rust extension does not exist: {extension}")

    loader = importlib.machinery.ExtensionFileLoader(_MODULE_NAME, str(extension))
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, extension, loader=loader)
    if spec is None:
        raise ImportError(f"Python cannot load the Rust extension: {extension}")

    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def time_calls(call: Callable[[], None], repeats: int, num_points: int) -> float:
    """Return the median time per point in milliseconds."""
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        durations.append(time.perf_counter() - start)
    return median(durations) * 1000.0 / num_points


def measure_memory(call: Callable[[], None], repeats: int) -> tuple[float, float]:
    """Return the median current and peak memory in MiB across repeats."""
    current_samples = []
    peak_samples = []
    for _ in range(repeats):
        tracemalloc.start()
        call()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        current_samples.append(current / (1024 * 1024))
        peak_samples.append(peak / (1024 * 1024))
    return median(current_samples), median(peak_samples)


def add_common_kernel_args(parser: argparse.ArgumentParser, *, default_trees: int) -> None:
    """Register standard CLI arguments shared by Rust/NumPy kernel benchmarks."""
    parser.add_argument("--features", type=int, default=10, help="Number of features")
    parser.add_argument("--trees", type=int, default=default_trees, help="Number of trees")
    parser.add_argument("--points", type=int, default=1000, help="Points per timing run")
    parser.add_argument("--repeats", type=int, default=10, help="Number of timing runs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--extension",
        type=Path,
        default=None,
        help="Path to a compiled pysad_kernels extension",
    )
    parser.add_argument(
        "--numpy-only",
        action="store_true",
        help="Run only the NumPy path (skip Rust extension check)",
    )


def deterministic_point(
    rng: np.random.RandomState, kind: str, step: int, num_features: int = 5
) -> np.ndarray:
    """One deterministic instance matching the input kind of a detector."""
    if kind == "univariate":
        return rng.rand(1)
    if kind == "timestamped":
        return np.array(
            [float((step % 24) * 3600), 0.5 + 0.4 * np.sin(2.0 * np.pi * (step % 24) / 24.0)]
        )
    if kind == "edge":
        return np.array([float(rng.randint(0, 20)), float(rng.randint(0, 20))])
    return rng.rand(num_features)
