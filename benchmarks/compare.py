"""Compare the multivariate detectors of PySAD with those of other libraries.

Every detector runs on the shuffled ODDS datasets of benchmark.py, with its protocol: the same
points, seed 0, each point scored before the detector learns from it, and AUROC and AUPR after the
warm-up. River, CapyMOA, StreamAD and Alibi Detect run their streaming detectors. PyOD runs its
batch detectors through pysad.integrations.ReferenceWindowModel.

StreamAD and Alibi Detect need NumPy 1, and CapyMOA needs NumPy 2, so no environment holds all the
libraries. The `compare` dependency group includes `runtime` so River, CapyMOA, and PyOD share
the same Python/NumPy/SciPy/scikit-learn environment as `benchmark.py`. The script runs the
libraries that are installed. Run it from the repository root, once with each dependency group:

    pip install -e . --group compare
    python benchmarks/compare.py
    pip install -e . --group compare-numpy1
    python benchmarks/compare.py

Results are cached per (library, version, detector, dataset, runtime) under
~/.cache/pysad/compare. PySAD rows are loaded directly from benchmark.py's
benchmarks/results/results.csv first, falling back to benchmark.py's pair cache and live runs only
for missing detectors (strictly one-way: benchmark.py never reads compare.py's cache), while the
compared libraries run in their own environment (e.g., --group compare / --group compare-numpy1).

The results go to benchmarks/results/comparison_<library>.csv. Each table ranks the PySAD
detectors with the detectors of one library. With the same library versions, a rerun gives
the same AUROC and AUPR. Only the times per point change.
"""

import argparse
import contextlib
import hashlib
import json
import multiprocessing
import os
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import benchmark
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from pysad.integrations import ReferenceWindowModel
from pysad.utils import fix_seed


class _MultivariateWrapper:
    """Wrap a univariate StreamAD detector for multivariate data.

    Creates one detector instance per feature and returns the maximum score across features.
    """

    def __init__(self, detector_cls, n_features, **kwargs):
        self.detectors = [detector_cls(**kwargs) for _ in range(n_features)]

    def fit_score(self, x):
        scores = []
        for i, det in enumerate(self.detectors):
            score = det.fit_score(np.array([x[i]]))
            scores.append(0.0 if score is None else score)
        return float(np.max(scores))


SEED = 0
# Each PyOD detector fits on the warm-up points first, then refits on the last WINDOW points
# every SLIDE points.
WINDOW, SLIDE = 1000, 100
CACHE_DIR = Path.home() / ".cache" / "pysad" / "compare"


# Each detector gets its defaults, plus a seed if it takes one. The libraries are imported only
# if they are installed. X is scaled to [0, 1], the range that River's HalfSpaceTrees expects by
# default.
def river():
    from river import anomaly

    return {
        "HalfSpaceTrees": lambda X, seed: anomaly.HalfSpaceTrees(seed=seed),
        "LODA": lambda X, seed: anomaly.LODA(seed=seed),
        "LocalOutlierFactor": lambda X, seed: anomaly.LocalOutlierFactor(),
        "OneClassSVM": lambda X, seed: anomaly.OneClassSVM(),
    }


def pyod():
    from pyod.models.hbos import HBOS
    from pyod.models.iforest import IForest
    from pyod.models.knn import KNN
    from pyod.models.lof import LOF

    def window(cls, **kwargs):
        return lambda X, seed: ReferenceWindowModel(
            cls,
            window_size=WINDOW,
            sliding_size=SLIDE,
            initial_window_X=X[: benchmark.warmup(len(X))],
            **kwargs,
        )

    return {
        "hbos.HBOS": window(HBOS),
        "iforest.IForest": window(IForest, random_state=SEED),
        "knn.KNN": window(KNN),
        "lof.LOF": window(LOF),
    }


def capymoa():
    # Autoencoder is left out, because it needs PyTorch.
    from capymoa import anomaly
    from capymoa.stream import NumpyStream

    def schema(X):
        return NumpyStream(X, np.zeros(len(X), dtype=int), target_type="categorical").get_schema()

    return {
        "AdaptiveIsolationForest": lambda X, seed: anomaly.AdaptiveIsolationForest(
            schema(X), seed=seed
        ),
        "HalfSpaceTrees": lambda X, seed: anomaly.HalfSpaceTrees(schema(X), random_seed=seed),
        "IForestASD": lambda X, seed: anomaly.IForestASD(schema(X), random_state=seed),
        "Loda": lambda X, seed: anomaly.Loda(schema(X), random_state=seed),
        "OnlineIsolationForest": lambda X, seed: anomaly.OnlineIsolationForest(
            schema(X), random_seed=seed
        ),
        "RSHash": lambda X, seed: anomaly.RSHash(schema(X), seed=seed),
        "RobustRandomCutForest": lambda X, seed: anomaly.RobustRandomCutForest(
            schema(X), random_state=seed
        ),
        "StreamRHF": lambda X, seed: anomaly.StreamRHF(schema(X), random_seed=seed),
        "StreamingIsolationForest": lambda X, seed: anomaly.StreamingIsolationForest(
            schema(X), seed=seed
        ),
    }


def streamad():
    # The multivariate detectors, without the baseline RandomDetector. They take no seed and draw
    # from NumPy's global random state. score_first=True scores each point before the detector
    # learns from it. OCSVMDetector and RrcfDetector fail with it, so they keep the default, which
    # learns from each point first.
    # Univariate detectors are wrapped with _MultivariateWrapper to run on each feature separately.
    from streamad import model

    def n_features(X):
        return X.shape[1]

    return {
        "HSTreeDetector": lambda X, seed: model.HSTreeDetector(score_first=True),
        "LodaDetector": lambda X, seed: model.LodaDetector(score_first=True),
        "OCSVMDetector": lambda X, seed: model.OCSVMDetector(),
        "RShashDetector": lambda X, seed: model.RShashDetector(score_first=True),
        "RrcfDetector": lambda X, seed: model.RrcfDetector(),
        "xStreamDetector": lambda X, seed: model.xStreamDetector(score_first=True),
        "KNNDetector": lambda X, seed: _MultivariateWrapper(model.KNNDetector, n_features(X)),
        "SpotDetector": lambda X, seed: _MultivariateWrapper(model.SpotDetector, n_features(X)),
        "SRDetector": lambda X, seed: _MultivariateWrapper(model.SRDetector, n_features(X)),
        "ZScoreDetector": lambda X, seed: _MultivariateWrapper(model.ZScoreDetector, n_features(X)),
        "MadDetector": lambda X, seed: _MultivariateWrapper(model.MadDetector, n_features(X)),
        "SArimaDetector": lambda X, seed: _MultivariateWrapper(model.SArimaDetector, n_features(X)),
        "ZSpotDetector": lambda X, seed: _MultivariateWrapper(model.ZSpotDetector, n_features(X)),
    }


def alibi_detect():
    # The outlier detector that learns from each batch that it scores. The batches have one point.
    from alibi_detect.od import Mahalanobis

    return {"Mahalanobis": lambda X, seed: Mahalanobis()}


# For each library: its distribution, the module of its detectors and the detectors.
LIBRARIES = {
    "PySAD": ("pysad", "pysad.models", lambda: benchmark.DETECTORS),
    "River": ("river", "river.anomaly", river),
    "PyOD": ("pyod", "pyod.models", pyod),
    "CapyMOA": ("capymoa", "capymoa.anomaly", capymoa),
    "StreamAD": ("streamad", "streamad.model", streamad),
    "Alibi Detect": ("alibi-detect", "alibi_detect.od", alibi_detect),
}


def installed():
    return [lib for lib, (dist, _, _) in LIBRARIES.items() if find_spec(dist.replace("-", "_"))]


def name(library, detector):
    if library == "PySAD":
        return f":class:`~pysad.models.{detector}`"
    return f"``{LIBRARIES[library][1]}.{detector}``"


def run(job):
    # One thread for BLAS and OpenMP in each worker, as in benchmark.py.
    with threadpool_limits(1), warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return _run(*job)


def _run(library, detector, dataset):
    X, y = benchmark.load(dataset, SEED)
    fix_seed(SEED)
    model = LIBRARIES[library][2]()[detector](X, SEED)
    # The points are converted to the input type of each library before the timer starts.
    if library == "River":
        points = [dict(enumerate(x.tolist())) for x in X]

        def step(x):
            score = model.score_one(x)
            model.learn_one(x)
            return score

    elif library == "CapyMOA":
        from capymoa.core import Instance

        points = [Instance.from_array(model.schema, x) for x in X]

        def step(x):
            score = model.score_instance(x)
            model.train(x)
            return score

    elif library == "StreamAD":
        points = X

        def step(x):
            score = model.fit_score(x)
            return 0.0 if score is None else score  # None until the first window is full

    elif library == "Alibi Detect":
        points = X[:, None]  # shape (num_points, 1, num_features), batches of one point

        def step(x):
            return model.score(x)[0]

    else:
        points, step = X, model.fit_score_partial
    start = time.perf_counter()
    scores = np.array([float(step(x)) for x in points])
    seconds = time.perf_counter() - start
    w = benchmark.warmup(len(X))
    valid = np.isfinite(scores).all()
    return {
        "key": (library, detector, dataset),
        "auroc": roc_auc_score(y[w:], scores[w:]) if valid else np.nan,
        "aupr": average_precision_score(y[w:], scores[w:]) if valid else np.nan,
        "ms_per_point": 1000 * seconds / len(X),
    }


def _read_compare_cache(path: Path) -> dict | None:
    """Read one cached comparison row, or return None if missing or damaged."""
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(row, dict) or not {"key", "auroc", "aupr", "ms_per_point"} <= row.keys():
            return None
        raw_key = row["key"]
        if not isinstance(raw_key, list) or len(raw_key) != 3:
            return None
        row["key"] = tuple(raw_key)
        return row
    except (OSError, ValueError, TypeError):
        return None


def _write_compare_cache(path: Path, row: dict) -> None:
    """Save a complete comparison row atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": list(row["key"]),
        "auroc": float(row["auroc"]),
        "aupr": float(row["aupr"]),
        "ms_per_point": float(row["ms_per_point"]),
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        temporary = Path(f.name)
        try:
            json.dump(payload, f)
            f.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _dataset_checksum(dataset: str) -> str:
    with contextlib.suppress(KeyError, ValueError):
        return str(benchmark.Data.metadata(f"{dataset}.mat").get("checksum", ""))
    return ""


def _compare_cache_paths(
    jobs: list[tuple[str, str, str]], versions: dict[str, str], cache_dir: Path
) -> dict[tuple[str, str, str], Path]:
    """Build cache paths keyed by (library, version, detector, dataset) and runtime."""
    common = hashlib.sha256()
    common.update(Path(__file__).read_bytes())
    common.update(Path(benchmark.__file__).read_bytes())
    common.update(json.dumps(benchmark._runtime_info(), sort_keys=True).encode())
    common.update(
        json.dumps(
            {
                "seed": SEED,
                "window": WINDOW,
                "slide": SLIDE,
                "max_points": benchmark.MAX_POINTS,
                "warmup_points": benchmark.WARMUP_POINTS,
            },
            sort_keys=True,
        ).encode()
    )

    package_root = Path(benchmark.pysad.__file__).resolve().parents[1]
    pysad_shared = benchmark.pysad_files([benchmark.Data, benchmark.fix_seed])
    pysad_fingerprints: dict[str, bytes] = {}
    checksums: dict[str, str] = {}
    paths: dict[tuple[str, str, str], Path] = {}

    for job in jobs:
        library, detector, dataset = job
        base = common
        if library == "PySAD":
            if detector not in pysad_fingerprints:
                digest = common.copy()
                files = pysad_shared | benchmark.pysad_files([getattr(benchmark.models, detector)])
                for name in sorted(files):
                    digest.update(name.encode())
                    digest.update((package_root / name).read_bytes())
                pysad_fingerprints[detector] = digest.digest()
            digest = hashlib.sha256(pysad_fingerprints[detector])
        else:
            digest = base.copy()
        if dataset not in checksums:
            checksums[dataset] = _dataset_checksum(dataset)
        digest.update(
            json.dumps(
                [library, versions[library], detector, dataset, checksums[dataset]],
                sort_keys=True,
            ).encode()
        )
        paths[job] = cache_dir / f"{digest.hexdigest()}.json"
    return paths


def _load_benchmark_pysad_results(
    pysad_jobs: list[tuple[str, str, str]], benchmark_cache_dir: Path | None
) -> tuple[dict[tuple[str, str, str], dict], set[str]]:
    """Reuse PySAD ODDS results from results.csv and benchmark.py's pair cache (read-only)."""
    reused: dict[tuple[str, str, str], dict] = {}
    commits: set[str] = set()
    if not pysad_jobs:
        return reused, commits

    results_path = benchmark.OUT / benchmark._RESULTS_CSV
    if results_path.is_file():
        stored = benchmark.read_results(results_path)
        for job in pysad_jobs:
            _, det, ds = job
            row = stored.get((ds, det, SEED))
            if row is not None and np.isfinite(benchmark.number(row.get("ms_per_point"))):
                reused[job] = {
                    "key": job,
                    "auroc": benchmark.number(row["auroc"]),
                    "aupr": benchmark.number(row["aupr"]),
                    "ms_per_point": float(row["ms_per_point"]),
                }
                row_commit = row.get("commit")
                if row_commit:
                    commits.add(str(row_commit))

    remaining = [job for job in pysad_jobs if job not in reused]
    if not remaining or benchmark_cache_dir is None:
        return reused, commits

    bench_jobs = [(ds, det, SEED, None, False) for _, det, ds in remaining]
    bench_paths = benchmark._result_cache_paths(bench_jobs, benchmark_cache_dir)
    for job, bench_job in zip(remaining, bench_jobs, strict=True):
        path = bench_paths.get(bench_job)
        row = benchmark._read_cached_result(path) if path is not None else None
        if row is not None and np.isfinite(benchmark.number(row.get("ms_per_point"))):
            reused[job] = {
                "key": job,
                "auroc": benchmark.number(row["auroc"]),
                "aupr": benchmark.number(row["aupr"]),
                "ms_per_point": float(row["ms_per_point"]),
            }
            row_commit = row.get("commit")
            if row_commit:
                commits.add(str(row_commit))
    return reused, commits


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE_DIR,
        help="Cache directory for per-(library, version, detector, dataset) results.",
    )
    parser.add_argument(
        "--benchmark-cache-dir",
        type=Path,
        default=benchmark.CACHE_DIR,
        help="Read-only benchmark.py pair cache directory for reusing PySAD results.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore cached comparison results and benchmark.py reuse, and do not write cache entries.",
    )
    args = parser.parse_args()

    for dataset in benchmark.DATASETS:  # download once, before the workers start
        benchmark.Data().get_data(f"{dataset}.mat")
    libraries = installed()
    print("Libraries:", *libraries)
    jobs = [
        (lib, d, ds) for lib in libraries for d in LIBRARIES[lib][2]() for ds in benchmark.DATASETS
    ]
    versions = {lib: version(LIBRARIES[lib][0]) for lib in libraries}
    pysad_commit = benchmark.commit()

    if args.no_cache:
        results: dict[tuple[str, str, str], dict] = {}
        compare_cache_paths: dict[tuple[str, str, str], Path] = {}
        pending = list(jobs)
        bench_hits = 0
        compare_hits = 0
    else:
        pysad_jobs = [job for job in jobs if job[0] == "PySAD"]
        results, reused_commits = _load_benchmark_pysad_results(
            pysad_jobs, args.benchmark_cache_dir
        )
        bench_hits = len(results)
        if bench_hits == len(pysad_jobs) and len(reused_commits) == 1:
            pysad_commit = next(iter(reused_commits))
        remaining = [job for job in jobs if job not in results]
        compare_cache_paths = _compare_cache_paths(remaining, versions, args.cache_dir)
        pending = []
        for job in remaining:
            row = _read_compare_cache(compare_cache_paths[job])
            if row is None:
                pending.append(job)
            else:
                results[job] = row
        compare_hits = len(results) - bench_hits

    display_versions = {**versions, "PySAD": f"{versions['PySAD']}+{pysad_commit}"}

    print(
        f"Compare cache: {bench_hits} from benchmark.py, {compare_hits} cached, {len(pending)} runs."
    )
    if pending:
        # Spawned workers, because CapyMOA starts a Java VM on import, and a forked copy of it hangs.
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            future_to_job = {pool.submit(run, job): job for job in pending}
            for future in as_completed(future_to_job):
                row = future.result()
                job = future_to_job[future]
                if job in compare_cache_paths:
                    _write_compare_cache(compare_cache_paths[job], row)
                results[row["key"]] = row

    for library in libraries[1:]:
        write_table(results, display_versions, library)


def write_table(results, versions, library):
    """Rank the PySAD detectors with the detectors of one other library."""
    detectors = [(lib, d) for lib in ("PySAD", library) for d in LIBRARIES[lib][2]()]

    def table(metric):  # shape (num_datasets, num_detectors)
        return np.array(
            [[results[(*d, ds)][metric] for d in detectors] for ds in benchmark.DATASETS]
        )

    auroc, aupr = table("auroc"), table("aupr")
    rank = np.mean([rankdata(-np.nan_to_num(row)) for row in auroc], axis=0)
    mean_auroc, mean_aupr = np.nanmean(auroc, axis=0), np.nanmean(aupr, axis=0)
    ms = np.median(table("ms_per_point"), axis=0)
    order = sorted(
        range(len(detectors)),
        key=lambda i: (round(rank[i], 1), -mean_auroc[i], -mean_aupr[i], ms[i]),
    )
    rows = [
        [
            name(*detectors[i]),
            f"{rank[i]:.1f}",
            f"{mean_auroc[i]:.3f}",
            f"{mean_aupr[i]:.3f}",
            f"{ms[i]:.2f}",
            versions[detectors[i][0]],
        ]
        for i in order
    ]
    header = ["Detector", "Mean rank", "Mean AUROC", "Mean AUPR", "Time per point (ms)", "Version"]
    file = library.lower().replace(" ", "_")
    benchmark.write_csv(f"comparison_{file}.csv", header, rows)
    for row in rows:
        print(*row, sep="  ")


if __name__ == "__main__":
    main()
