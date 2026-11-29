"""Benchmark the RRCF traversal and CoDisp hot paths.

The benchmark compares the current NumPy traversal with the optional PyO3
kernels. It checks both paths before timing them. The benchmark measures
leaf routing and CoDisp computation only. It does not measure tree updates
or random cut generation.

Build the Rust extension before running this script:

    cargo build --manifest-path rust/Cargo.toml --release
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _common import (  # noqa: E402
    add_common_kernel_args,
    load_rust_kernels,
    measure_memory,
    time_calls,
)

from pysad.models import RobustRandomCutForest  # noqa: E402


def _create_model(
    num_trees: int,
    tree_size: int,
    seed: int,
) -> RobustRandomCutForest:
    """Create a reproducible RobustRandomCutForest model for the benchmark."""
    return RobustRandomCutForest(
        num_trees=num_trees,
        tree_size=tree_size,
        shingle_size=1,
        time_decay=0.0,
        random_state=seed,
    )


def _prepare_rrcf_context(
    num_features: int,
    num_trees: int,
    tree_size: int,
    num_points: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    model = _create_model(num_trees, tree_size, seed)
    rng = np.random.default_rng(seed)

    fit_points = rng.random((tree_size * 2, num_features), dtype=np.float64)
    for x in fit_points:
        model.fit_partial(x)

    test_points = rng.random((num_points, num_features), dtype=np.float64)
    arena = model._arena
    ctx: dict[str, Any] = {
        "bbox_low": arena.bbox_low,
        "roots": arena.roots.astype(np.int32, copy=False),
        "dim": arena.dim.astype(np.int32, copy=False),
        "cut": arena.cut.astype(np.float64, copy=False),
        "left": arena.left.astype(np.int32, copy=False),
        "right": arena.right.astype(np.int32, copy=False),
        "parent": arena.parent.astype(np.int32, copy=False),
        "sibling": arena.sibling.astype(np.int32, copy=False),
        "count": arena.count.astype(np.int32, copy=False),
        "num_trees": num_trees,
    }
    return test_points, ctx


def _partition_leaves(
    leaves: np.ndarray,
    point: np.ndarray,
    bbox_low: np.ndarray,
    count: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    is_dup = (bbox_low[leaves] == point).all(axis=1)
    final_slots = np.empty(len(leaves), dtype=np.int32)
    init_counts = np.empty(len(leaves), dtype=np.int32)
    n_done = 0

    if is_dup.any():
        dup_slots = leaves[is_dup]
        n_done = len(dup_slots)
        final_slots[:n_done] = dup_slots
        init_counts[:n_done] = 0
        leaves = leaves[~is_dup]

    if len(leaves) > 0:
        end = n_done + len(leaves)
        final_slots[n_done:end] = leaves
        init_counts[n_done:end] = count[leaves]
        n_done = end
    return final_slots, init_counts, n_done


def _numpy_leaf_slots(point: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
    non_empty_roots = ctx["roots"][ctx["roots"] >= 0]
    if len(non_empty_roots) == 0:
        return non_empty_roots
    dim, cut, left, right = ctx["dim"], ctx["cut"], ctx["left"], ctx["right"]
    cand_leaves = non_empty_roots.copy()
    for k in range(len(cand_leaves)):
        slot = int(cand_leaves[k])
        while (d := int(dim[slot])) >= 0:
            slot = int(left[slot]) if point[d] <= cut[slot] else int(right[slot])
        cand_leaves[k] = slot
    return cand_leaves


def _tree_codisp(
    leaf: int, init_count: float, parent: np.ndarray, sibling: np.ndarray, count: np.ndarray
) -> float:
    best = init_count
    curr = leaf
    while (p := int(parent[curr])) >= 0:
        sib = int(sibling[curr])
        if sib >= 0:
            ratio = float(count[sib]) / (float(count[curr]) + 1.0)
            if ratio > best:
                best = ratio
        curr = p
    return best


def _numpy_route_and_codisp(point: np.ndarray, ctx: dict[str, Any]) -> float:
    cand_leaves = _numpy_leaf_slots(point, ctx)
    if len(cand_leaves) == 0:
        return 0.0
    final_slots, init_counts, n_done = _partition_leaves(
        cand_leaves, point, ctx["bbox_low"], ctx["count"]
    )
    parent, sibling, count = ctx["parent"], ctx["sibling"], ctx["count"]
    total = sum(
        _tree_codisp(int(final_slots[i]), float(init_counts[i]), parent, sibling, count)
        for i in range(n_done)
        if final_slots[i] >= 0
    )
    return float(total / ctx["num_trees"])


def _rust_route_and_codisp(
    point: np.ndarray, ctx: dict[str, Any], rust_route: Any, rust_codisp: Any
) -> float:
    roots = ctx["roots"]
    leaves = np.asarray(rust_route(point, roots, ctx["dim"], ctx["cut"], ctx["left"], ctx["right"]))
    leaves = leaves[roots >= 0]
    if len(leaves) == 0:
        return 0.0
    final_slots, init_counts, n_done = _partition_leaves(
        leaves, point, ctx["bbox_low"], ctx["count"]
    )
    total = float(
        rust_codisp(
            final_slots[:n_done], init_counts[:n_done], ctx["parent"], ctx["sibling"], ctx["count"]
        )
    )
    return total / ctx["num_trees"]


def run_benchmark(
    num_features: int = 10,
    num_trees: int = 50,
    tree_size: int = 256,
    num_points: int = 1000,
    repeats: int = 10,
    seed: int = 42,
    extension: Path | None = None,
) -> dict[str, float]:
    """Run the RRCF traversal and CoDisp benchmark and return the timing and memory results.

    Args:
        num_features: The number of features in each point.
        num_trees: The number of trees in the model.
        tree_size: The maximum number of instances per tree.
        num_points: The number of points in each timing run.
        repeats: The number of timing runs.
        seed: The random seed for the model and points.
        extension: Optional path to a compiled extension.

    Returns:
        A mapping with the NumPy time, Rust time, speedup, and memory usage
        in milliseconds and MiB.

    Raises:
        RuntimeError: If the Rust and NumPy results differ.
    """
    rust_module = load_rust_kernels(extension)
    rust_route = rust_module.rrcf_route_to_leaf
    rust_codisp = rust_module.rrcf_codisp_sum

    test_points, ctx = _prepare_rrcf_context(num_features, num_trees, tree_size, num_points, seed)

    for point in test_points[:10]:
        numpy_score = _numpy_route_and_codisp(point, ctx)
        rust_score = _rust_route_and_codisp(point, ctx, rust_route, rust_codisp)
        if not np.isclose(numpy_score, rust_score, rtol=1e-10, atol=1e-12):
            raise RuntimeError(
                f"Rust and NumPy scores differ: numpy={numpy_score}, rust={rust_score}"
            )

    def run_numpy() -> None:
        for point in test_points:
            _numpy_route_and_codisp(point, ctx)

    def run_rust() -> None:
        for point in test_points:
            _rust_route_and_codisp(point, ctx, rust_route, rust_codisp)

    numpy_ms = time_calls(run_numpy, repeats, num_points)
    rust_ms = time_calls(run_rust, repeats, num_points)
    numpy_current_mib, numpy_peak_mib = measure_memory(run_numpy, repeats)
    rust_current_mib, rust_peak_mib = measure_memory(run_rust, repeats)

    return {
        "numpy_ms_per_point": numpy_ms,
        "rust_ms_per_point": rust_ms,
        "speedup": numpy_ms / rust_ms if rust_ms > 0 else float("inf"),
        "numpy_current_mib": numpy_current_mib,
        "numpy_peak_mib": numpy_peak_mib,
        "rust_current_mib": rust_current_mib,
        "rust_peak_mib": rust_peak_mib,
        "memory_speedup_current": numpy_current_mib / rust_current_mib
        if rust_current_mib > 0
        else float("inf"),
        "memory_speedup_peak": numpy_peak_mib / rust_peak_mib
        if rust_peak_mib > 0
        else float("inf"),
    }


def _parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_kernel_args(parser, default_trees=50)
    parser.add_argument(
        "--tree-size", type=int, default=256, help="Tree size (max instances per tree)"
    )
    return parser.parse_args()


def main() -> int:
    """Run the benchmark command."""
    args = _parse_args()

    if args.numpy_only:
        return _run_numpy_only(args)

    try:
        results = run_benchmark(
            num_features=args.features,
            num_trees=args.trees,
            tree_size=args.tree_size,
            num_points=args.points,
            repeats=args.repeats,
            seed=args.seed,
            extension=args.extension,
        )
    except (FileNotFoundError, ImportError) as error:
        print(f"Rust extension is not available: {error}", file=sys.stderr)
        print(
            "If the Rust extension is not available, run "
            "`cargo build --manifest-path rust/Cargo.toml --release` "
            "or use --numpy-only to test NumPy path alone.",
            file=sys.stderr,
        )
        return 2
    except RuntimeError as error:
        print(f"Benchmark verification failed: {error}", file=sys.stderr)
        return 1

    print(f"Features: {args.features}")
    print(f"Trees: {args.trees}")
    print(f"Tree size: {args.tree_size}")
    print(f"Points per run: {args.points}")
    print(f"Timing runs: {args.repeats}")
    print(f"NumPy traversal + CoDisp: {results['numpy_ms_per_point']:.6f} ms/point")
    print(f"Rust traversal + CoDisp: {results['rust_ms_per_point']:.6f} ms/point")
    print(f"Speedup: {results['speedup']:.2f}x")
    print(f"NumPy memory (current): {results['numpy_current_mib']:.3f} MiB")
    print(f"NumPy memory (peak): {results['numpy_peak_mib']:.3f} MiB")
    print(f"Rust memory (current): {results['rust_current_mib']:.3f} MiB")
    print(f"Rust memory (peak): {results['rust_peak_mib']:.3f} MiB")
    print(f"Memory speedup (current): {results['memory_speedup_current']:.2f}x")
    print(f"Memory speedup (peak): {results['memory_speedup_peak']:.2f}x")
    print("Results match: yes")
    return 0


def _run_numpy_only(args: argparse.Namespace) -> int:
    """Run benchmark with NumPy path only."""
    test_points, ctx = _prepare_rrcf_context(
        args.features, args.trees, args.tree_size, args.points, args.seed
    )

    def run_numpy() -> None:
        for point in test_points:
            _numpy_route_and_codisp(point, ctx)

    for point in test_points[:10]:
        _numpy_route_and_codisp(point, ctx)

    numpy_ms = time_calls(run_numpy, args.repeats, args.points)
    numpy_current_mib, numpy_peak_mib = measure_memory(run_numpy, args.repeats)

    print(f"Features: {args.features}")
    print(f"Trees: {args.trees}")
    print(f"Tree size: {args.tree_size}")
    print(f"Points per run: {args.points}")
    print(f"Timing runs: {args.repeats}")
    print(f"NumPy traversal + CoDisp: {numpy_ms:.6f} ms/point")
    print(f"NumPy memory (current): {numpy_current_mib:.3f} MiB")
    print(f"NumPy memory (peak): {numpy_peak_mib:.3f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
