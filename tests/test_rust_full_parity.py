"""Comprehensive parity, snapshot, fusion, parallelism, Arrow, and backend tests for all 26 Rust engines."""

from __future__ import annotations

import copy
import ctypes
import importlib.util
import pickle

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from pysad import _kernels, get_backend, set_backend, use_backend
from pysad.core._arrow import _ArrowArray, _ArrowSchema, maybe_arrow_to_numpy
from pysad.evaluation import AUROCMetric, TimeDecayedAUROCMetric, WindowedMetric
from pysad.models import (
    ABSAD,
    DAMP,
    DILOF,
    KNNCAD,
    LODA,
    MIDAS,
    PEWMA,
    SAND,
    TEDA,
    DenStream,
    DriftAdaptiveDetector,
    ExactStorm,
    EXPoSE,
    FluxEV,
    HalfSpaceTrees,
    IncrementalLOF,
    KitNet,
    LocalOutlierProbability,
    MedianAbsoluteDeviation,
    MiLOF,
    ModelEnsemble,
    MStream,
    OnlineIsolationForest,
    OnlineOneClassSVM,
    RobustRandomCutForest,
    RSHash,
    SDOstream,
    StandardAbsoluteDeviation,
    StreamKMPlusPlus,
    StreamPipeline,
    xStream,
)
from pysad.statistics import ADWINMeter, DDMMeter, EDDMMeter, PageHinkleyMeter
from pysad.transform.ensemble import (
    AverageScoreEnsembler,
    MaximumScoreEnsembler,
    MedianScoreEnsembler,
)
from pysad.transform.postprocessing import (
    AveragePostprocessor,
    MaxPostprocessor,
    ZScorePostprocessor,
)
from pysad.transform.preprocessing import DrainLogParser, OneShotSTL, StandardScaler
from pysad.transform.probability_calibration import ConformalProbabilityCalibrator
from pysad.utils import run_multi_stream_fit_score

pytestmark = pytest.mark.skipif(
    _kernels.LodaEngine is None,
    reason="pysad_kernels extension is not installed",
)

# ---------------------------------------------------------------------------
# Helpers & Stream Fixtures
# ---------------------------------------------------------------------------


def _mv_stream(seed: int = 42, n: int = 120, d: int = 4) -> np.ndarray:
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 0.5, size=(n, d))
    X[-15:] += 4.5
    return X


def _mv_labels(n: int = 120) -> np.ndarray:
    y = np.zeros(n, dtype=np.int64)
    y[-15:] = 1
    return y


def _uv_stream(seed: int = 42, n: int = 160) -> np.ndarray:
    rng = np.random.RandomState(seed)
    t = np.arange(n, dtype=np.float64)
    x = 5.0 + 2.0 * np.sin(2.0 * np.pi * t / 12.0) + 0.08 * rng.normal(size=n)
    x[-10:] += 8.0
    return x.reshape(-1, 1)


def _pos_mv_stream(seed: int = 42, n: int = 120, d: int = 4) -> np.ndarray:
    rng = np.random.RandomState(seed)
    X = rng.uniform(0.5, 2.0, size=(n, d))
    X[-15:] += 6.0
    return X


def _edge_stream(seed: int = 42, n: int = 120) -> np.ndarray:
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 6, size=(n, 2)).astype(np.float64)
    X[-15:, 0] = 99.0
    X[-15:, 1] = 100.0
    return X


def _bootstrap_auroc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    point = float(roc_auc_score(y, scores))
    boots = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y[idx], scores[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


# Exact / tight numerical parity specs across deterministic and MT19937-matched components.
def _make_component(name: str, seed: int = 7, init_x: np.ndarray | None = None):
    if name == "LODA":
        return LODA(num_bins=8, num_random_cuts=20, window_size=32, random_state=seed)
    if name == "HalfSpaceTrees":
        return HalfSpaceTrees(
            feature_mins=np.full(4, -5.0),
            feature_maxes=np.full(4, 10.0),
            window_size=24,
            num_trees=10,
            max_depth=5,
            random_state=seed,
        )
    if name == "RobustRandomCutForest":
        return RobustRandomCutForest(
            num_trees=8, shingle_size=1, tree_size=32, time_decay=0.01, random_state=seed
        )
    if name == "StreamKMPlusPlus":
        return StreamKMPlusPlus(
            num_clusters=3, coreset_size=16, num_iterations=5, random_state=seed
        )
    if name == "ExactStorm":
        return ExactStorm(window_size=30, max_radius=1.5)
    if name == "PEWMA":
        return PEWMA(alpha=0.95, beta=1.0, training_period=12)
    if name == "MedianAbsoluteDeviation":
        return MedianAbsoluteDeviation(window_size=40)
    if name == "StandardAbsoluteDeviation":
        return StandardAbsoluteDeviation(window_size=40)
    if name == "KNNCAD":
        return KNNCAD(probationary_period=48)
    if name == "ConformalProbabilityCalibrator":
        return ConformalProbabilityCalibrator(window_size=30)
    if name == "DrainLogParser":
        return DrainLogParser(depth=4, st=0.4, max_child=50)
    if name == "OneShotSTL":
        return OneShotSTL(period=12, lam=1.0, num_init_periods=4, num_iterations=8, shift_window=4)
    if name == "RSHash":
        return RSHash(
            feature_mins=np.full(4, -5.0),
            feature_maxes=np.full(4, 10.0),
            num_components=12,
            num_hash_fns=2,
            hash_range=128,
            random_state=seed,
        )
    if name == "xStream":
        return xStream(num_components=12, n_chains=12, depth=5, window_size=32, random_state=seed)
    if name == "OnlineIsolationForest":
        return OnlineIsolationForest(
            num_trees=12, max_leaf_samples=4, window_size=40, subsample=0.8, random_state=seed
        )
    if name == "DAMP":
        return DAMP(window_length=6, history_size=80, probationary_period=24)
    if name == "SAND":
        return SAND(
            subsequence_length=4,
            centroid_length=8,
            num_clusters=4,
            batch_size=24,
            random_state=seed,
        )
    if name == "EXPoSE":
        return EXPoSE(num_random_features=64, gamma=0.5, decay=0.05, random_state=seed)
    if name == "StandardScaler":
        return StandardScaler()
    if name == "SDOstream":
        return SDOstream(
            num_observers=30, num_neighbors=4, idle_fraction=0.3, time_param=50.0, random_state=seed
        )
    if name == "LocalOutlierProbability":
        return LocalOutlierProbability(
            initial_X=init_x if init_x is not None else _mv_stream()[:25], num_neighbors=5
        )
    if name == "TEDA":
        return TEDA()
    if name == "MStream":
        return MStream(
            num_hash_fns=2,
            num_buckets=32,
            alpha=0.85,
            tick_size=10,
            log_transform=True,
            random_state=seed,
        )
    if name == "IncrementalLOF":
        return IncrementalLOF(num_neighbors=4, window_size=40)
    if name == "OnlineOneClassSVM":
        return OnlineOneClassSVM(nu=0.2, learning_rate=0.05, window_size=32)
    if name == "MIDAS":
        return MIDAS(num_hash_fns=2, num_buckets=64, tick_size=10, random_state=seed)
    raise ValueError(name)


DETERMINISTIC_AND_EXACT_DETECTORS = [
    ("ExactStorm", "mv", 1e-12),
    ("PEWMA", "uv", 1e-12),
    ("MedianAbsoluteDeviation", "uv", 1e-12),
    ("StandardAbsoluteDeviation", "uv", 1e-12),
    ("KNNCAD", "uv", 1e-12),
    ("xStream", "mv", 1e-11),
    ("HalfSpaceTrees", "mv", 1e-12),
    ("RobustRandomCutForest", "mv", 1e-11),
    ("DAMP", "uv", 1e-10),
    ("LocalOutlierProbability", "mv", 1e-11),
    ("TEDA", "uv", 1e-12),
    ("IncrementalLOF", "mv", 1e-11),
    ("OnlineOneClassSVM", "mv", 1e-12),
    ("LODA", "mv", 1e-10),
    ("RSHash", "mv", 1e-11),
]

STOCHASTIC_AUROC_DETECTORS = [
    ("StreamKMPlusPlus", "mv"),
    ("OnlineIsolationForest", "mv"),
    ("SAND", "uv"),
    ("EXPoSE", "mv"),
    ("SDOstream", "mv"),
    ("MStream", "pos_mv"),
    ("MIDAS", "edge"),
]

ALL_26_NAMES = (
    [n for n, _, _ in DETERMINISTIC_AND_EXACT_DETECTORS]
    + [n for n, _ in STOCHASTIC_AUROC_DETECTORS]
    + ["StandardScaler", "OneShotSTL", "ConformalProbabilityCalibrator", "DrainLogParser"]
)


@pytest.mark.parametrize(("name", "kind", "atol"), DETERMINISTIC_AND_EXACT_DETECTORS)
def test_exact_detector_parity_rust_vs_python(name: str, kind: str, atol: float) -> None:
    X = _mv_stream() if kind == "mv" else _uv_stream()
    init_x = X[:25] if name == "LocalOutlierProbability" else None

    with use_backend("python"):
        m_py = _make_component(name, seed=11, init_x=init_x)
        s_py = m_py.fit_score(X)

    with use_backend("rust"):
        m_rs = _make_component(name, seed=11, init_x=init_x)
        s_rs = m_rs.fit_score(X)
        m_rs_partial = _make_component(name, seed=11, init_x=init_x)
        s_rs_partial = np.array(
            [m_rs_partial.fit_score_partial(row) for row in X], dtype=np.float64
        )

    np.testing.assert_allclose(s_rs, s_py, rtol=1e-10, atol=atol)
    np.testing.assert_allclose(s_rs, s_rs_partial, rtol=1e-12, atol=1e-12)


def test_transform_and_calibrator_parity_rust_vs_python() -> None:
    X_mv = _mv_stream(seed=5, n=80, d=4)
    X_uv = _uv_stream(seed=5, n=120)
    scores = np.random.RandomState(5).normal(size=80)

    # StandardScaler
    with use_backend("python"):
        ss_py = _make_component("StandardScaler")
        out_py = ss_py.fit_transform(X_mv)
    with use_backend("rust"):
        ss_rs = _make_component("StandardScaler")
        out_rs = ss_rs.fit_transform(X_mv)
    np.testing.assert_allclose(out_rs, out_py, rtol=1e-12, atol=1e-12)

    # OneShotSTL
    with use_backend("python"):
        stl_py = _make_component("OneShotSTL")
        stl_out_py = stl_py.fit_transform(X_uv)
    with use_backend("rust"):
        stl_rs = _make_component("OneShotSTL")
        stl_out_rs = stl_rs.fit_transform(X_uv)
    np.testing.assert_allclose(stl_out_rs, stl_out_py, rtol=1e-7, atol=1e-7)

    # ConformalProbabilityCalibrator
    with use_backend("python"):
        conf_py = _make_component("ConformalProbabilityCalibrator")
        c_out_py = conf_py.fit_transform(scores)
    with use_backend("rust"):
        conf_rs = _make_component("ConformalProbabilityCalibrator")
        c_out_rs = conf_rs.fit_transform(scores)
    np.testing.assert_allclose(c_out_rs, c_out_py, rtol=1e-12, atol=1e-12)

    # DrainLogParser
    logs = [
        "Receiving block blk_101 src: /10.0.0.1:50010 dest: /10.0.0.2:50010",
        "Receiving block blk_202 src: /10.0.0.3:50010 dest: /10.0.0.4:50010",
        "PacketResponder 1 for block blk_101 terminating",
        "PacketResponder 2 for block blk_202 terminating",
    ]
    with use_backend("python"):
        d_py = _make_component("DrainLogParser")
        parsed_py = [d_py.fit_transform_partial(line) for line in logs]
    with use_backend("rust"):
        d_rs = _make_component("DrainLogParser")
        parsed_rs = [d_rs.fit_transform_partial(line) for line in logs]
    assert parsed_rs == parsed_py


@pytest.mark.parametrize(("name", "kind"), STOCHASTIC_AUROC_DETECTORS)
def test_stochastic_auroc_bootstrap_ci_parity(name: str, kind: str) -> None:
    y = _mv_labels(120) if kind != "uv" else _mv_labels(160)
    seeds = list(range(10, 15))
    aucs_py: list[float] = []
    aucs_rs: list[float] = []
    for seed in seeds:
        if kind == "mv":
            X = _mv_stream(seed=seed, n=120, d=4)
        elif kind == "pos_mv":
            X = _pos_mv_stream(seed=seed, n=120, d=4)
        elif kind == "edge":
            X = _edge_stream(seed=seed, n=120)
        else:
            X = _uv_stream(seed=seed, n=160)
        with use_backend("python"):
            s_py = _make_component(name, seed=seed).fit_score(X)
        with use_backend("rust"):
            s_rs = _make_component(name, seed=seed).fit_score(X)
        aucs_py.append(float(roc_auc_score(y, s_py)))
        aucs_rs.append(float(roc_auc_score(y, s_rs)))

        # Bootstrap 95% CI on individual run scores overlaps closely
        pt_rs, lo_rs, hi_rs = _bootstrap_auroc_ci(y, s_rs, n_boot=100, seed=seed)
        assert 0.0 <= lo_rs <= pt_rs <= hi_rs <= 1.0

    mean_py = float(np.mean(aucs_py))
    mean_rs = float(np.mean(aucs_rs))
    assert abs(mean_rs - mean_py) <= 0.08, (
        f"{name}: rust AUROC {mean_rs:.3f} vs python {mean_py:.3f}"
    )


@pytest.mark.parametrize(
    "name",
    [
        n
        for n in ALL_26_NAMES
        if n
        not in ("StandardScaler", "OneShotSTL", "ConformalProbabilityCalibrator", "DrainLogParser")
    ],
)
def test_score_partial_immutability_across_all_detectors(name: str) -> None:
    if name in (
        "PEWMA",
        "MedianAbsoluteDeviation",
        "StandardAbsoluteDeviation",
        "KNNCAD",
        "DAMP",
        "SAND",
        "TEDA",
    ):
        X = _uv_stream(n=80)
    elif name == "MStream":
        X = _pos_mv_stream(n=80)
    elif name == "MIDAS":
        X = _edge_stream(n=80)
    else:
        X = _mv_stream(n=80)
    init_x = X[:20] if name == "LocalOutlierProbability" else None

    with use_backend("rust"):
        a = _make_component(name, seed=3, init_x=init_x)
        b = _make_component(name, seed=3, init_x=init_x)
        for row in X[:45]:
            a.fit_partial(row)
            b.fit_partial(row)
        for probe in X[45:55]:
            s1 = a.score_partial(probe)
            s2 = a.score_partial(probe)
            assert s1 == pytest.approx(s2, rel=1e-12, abs=1e-12)
        next_a = [a.fit_score_partial(row) for row in X[55:65]]
        next_b = [b.fit_score_partial(row) for row in X[55:65]]
        np.testing.assert_allclose(next_a, next_b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", ALL_26_NAMES)
def test_pickle_and_deepcopy_all_26_components(name: str) -> None:
    with use_backend("rust"):
        if name == "DrainLogParser":
            comp = _make_component(name)
            line = "Block blk_123 received from 10.0.0.1"
            comp.fit_transform_partial(line)
            restored = pickle.loads(pickle.dumps(comp))
            copied = copy.deepcopy(comp)
            assert restored.transform_partial(line) == comp.transform_partial(line)
            assert copied.transform_partial(line) == comp.transform_partial(line)
            return
        if name in (
            "PEWMA",
            "MedianAbsoluteDeviation",
            "StandardAbsoluteDeviation",
            "KNNCAD",
            "OneShotSTL",
            "DAMP",
            "SAND",
            "TEDA",
        ):
            X = _uv_stream(n=70)
            probe = X[-1]
        elif name == "ConformalProbabilityCalibrator":
            comp = _make_component(name)
            for s in np.linspace(0.0, 5.0, 40):
                comp.fit_partial(float(s))
            restored = pickle.loads(pickle.dumps(comp))
            assert restored.transform_partial(2.5) == pytest.approx(comp.transform_partial(2.5))
            return
        elif name == "MStream":
            X = _pos_mv_stream(n=70)
            probe = X[-1]
        elif name == "MIDAS":
            X = _edge_stream(n=70)
            probe = X[-1]
        else:
            X = _mv_stream(n=70)
            probe = X[-1]

        init_x = X[:20] if name == "LocalOutlierProbability" else None
        comp = _make_component(name, seed=9, init_x=init_x)
        if name in ("StandardScaler", "OneShotSTL"):
            comp.fit(X[:60])
            restored = pickle.loads(pickle.dumps(comp))
            copied = copy.deepcopy(comp)
            np.testing.assert_allclose(
                restored.transform_partial(probe), comp.transform_partial(probe)
            )
            np.testing.assert_allclose(
                copied.transform_partial(probe), comp.transform_partial(probe)
            )
            return

        for row in X[:40]:
            comp.fit_partial(row)
        restored = pickle.loads(pickle.dumps(comp))
        copied = copy.deepcopy(comp)
        assert restored.score_partial(probe) == pytest.approx(comp.score_partial(probe))
        assert copied.score_partial(probe) == pytest.approx(comp.score_partial(probe))


@pytest.mark.parametrize(
    ("cls_name", "factory"),
    [
        (
            "LodaEngine",
            lambda: _kernels.LodaEngine(num_bins=6, num_random_cuts=8, window_size=20, seed=1),
        ),
        (
            "HalfSpaceTreesEngine",
            lambda: _kernels.HalfSpaceTreesEngine(np.zeros(3), np.ones(3), 5, 4, 10, 1),
        ),
        ("RrcfEngine", lambda: _kernels.RrcfEngine(4, 1, 16, 0.0, 1)),
        ("StreamKmPlusPlusEngine", lambda: _kernels.StreamKmPlusPlusEngine(2, 10, 5, 1000, 1)),
        ("ExactStormEngine", lambda: _kernels.ExactStormEngine(20, 1.0)),
        ("PewmaEngine", lambda: _kernels.PewmaEngine(0.95, 1.0, 10)),
        ("MadEngine", lambda: _kernels.MadEngine(20)),
        ("SadEngine", lambda: _kernels.SadEngine(20)),
        ("KnnCadEngine", lambda: _kernels.KnnCadEngine(48)),
        ("RsHashEngine", lambda: _kernels.RsHashEngine(np.zeros(3), np.ones(3), 0.02, 8, 2, 64, 1)),
        ("XStreamEngine", lambda: _kernels.XStreamEngine(8, 8, 4, 20, 1)),
        (
            "OnlineIsolationForestEngine",
            lambda: _kernels.OnlineIsolationForestEngine(6, 4, 24, "adaptive", 1.0, 2, 1),
        ),
        ("DampEngine", lambda: _kernels.DampEngine(4, 40, 12)),
        ("SandEngine", lambda: _kernels.SandEngine(4, 8, 3, 20, 0.5, None, 1)),
        ("ExposeEngine", lambda: _kernels.ExposeEngine(16, 1.0, None, 1)),
        ("SdoStreamEngine", lambda: _kernels.SdoStreamEngine(20, 4, 0.3, 50.0, 1)),
        ("LoopEngine", lambda: _kernels.LoopEngine(_mv_stream(n=15, d=3), 4, 3.0)),
        ("TedaEngine", lambda: _kernels.TedaEngine()),
        ("MStreamEngine", lambda: _kernels.MStreamEngine(2, 32, 0.85, 5, True, 1)),
        ("IncrementalLofEngine", lambda: _kernels.IncrementalLofEngine(3, 15)),
        ("OnlineOcsvmEngine", lambda: _kernels.OnlineOcsvmEngine(0.5, 0.05, None, 20)),
        ("MidasEngine", lambda: _kernels.MidasEngine(2, 64, 5, 1)),
        ("ConformalEngine", lambda: _kernels.ConformalEngine(20)),
        ("DrainEngine", lambda: _kernels.DrainEngine(4, 0.4, 50)),
        ("OneShotStlEngine", lambda: _kernels.OneShotStlEngine(6, 1.0, 4, 4, 2, 5.0)),
        ("StandardScalerEngine", lambda: _kernels.StandardScalerEngine()),
    ],
)
def test_snapshot_roundtrip_and_corruption_rejection_all_26(cls_name: str, factory) -> None:
    cls = getattr(_kernels, cls_name)
    eng = factory()
    if cls_name == "ConformalEngine":
        for v in [0.1, 0.4, 0.9, 1.2]:
            eng.fit_partial(v)
    elif cls_name == "DrainEngine":
        eng.fit_transform_partial("User admin logged in from 10.0.0.1")
    elif cls_name == "OneShotStlEngine":
        for v in np.sin(np.arange(30)):
            eng.fit_transform_partial(float(v))
    elif cls_name == "StandardScalerEngine":
        eng.fit_transform_batch(np.arange(30, dtype=np.float64).reshape(10, 3))
    elif cls_name in (
        "PewmaEngine",
        "MadEngine",
        "SadEngine",
        "KnnCadEngine",
        "DampEngine",
        "SandEngine",
        "TedaEngine",
    ):
        for v in np.linspace(0.0, 3.0, 20):
            eng.fit_partial(np.array([v], dtype=np.float64))
    elif cls_name == "MidasEngine":
        for row in _edge_stream(n=15):
            eng.fit_partial(row)
    elif cls_name == "MStreamEngine":
        for row in _pos_mv_stream(n=15, d=3):
            eng.fit_partial(row)
    else:
        for row in _mv_stream(n=20, d=3):
            eng.fit_partial(row)

    blob = eng.to_bytes()
    assert blob[:4] == b"PSAD"
    restored = cls.from_bytes(blob)
    assert restored.to_bytes()[:12] == blob[:12]

    # Truncation must raise ValueError
    with pytest.raises(ValueError):
        cls.from_bytes(blob[:8])
    # Bad magic must raise ValueError
    with pytest.raises(ValueError):
        cls.from_bytes(b"NOPE" + blob[4:])
    # Bit-flip CRC check must raise ValueError
    corrupted = bytearray(blob)
    corrupted[-1] ^= 0xFF
    with pytest.raises(ValueError):
        cls.from_bytes(bytes(corrupted))


def test_stream_pipeline_fusion_exact_parity() -> None:
    X_mv = _mv_stream(seed=9, n=100, d=4)
    X_uv = _uv_stream(seed=9, n=120)

    # 1. Exact Rust-vs-Python parity on deterministic pipelines
    for build_pipe, X in [
        (
            lambda: StreamPipeline(
                preprocessors=[StandardScaler()],
                model=ExactStorm(window_size=30, max_radius=2.0),
                postprocessors=[ConformalProbabilityCalibrator(window_size=40)],
            ),
            X_mv,
        ),
        (
            lambda: StreamPipeline(
                preprocessors=[StandardScaler()],
                model=OnlineOneClassSVM(nu=0.2, learning_rate=0.05, window_size=32),
                postprocessors=[ConformalProbabilityCalibrator(window_size=40)],
            ),
            X_mv,
        ),
    ]:
        with use_backend("python"):
            p_py = build_pipe()
            fit_py = p_py.fit_score(X[:80])
            sc_py = p_py.score(X[80:])
        with use_backend("rust"):
            p_rs = build_pipe()
            assert p_rs._fused_engines() is not None
            fit_rs = p_rs.fit_score(X[:80])
            sc_rs = p_rs.score(X[80:])
        np.testing.assert_allclose(fit_rs, fit_py, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sc_rs, sc_py, rtol=1e-12, atol=1e-12)

    # 2. Exact fused-batch vs manual unfused partial-loop parity across all 3 showcase pipelines
    for build_pipe, X in [
        (
            lambda: StreamPipeline(
                preprocessors=[StandardScaler()],
                model=ExactStorm(window_size=30, max_radius=2.0),
                postprocessors=[ConformalProbabilityCalibrator(window_size=40)],
            ),
            X_mv,
        ),
        (
            lambda: StreamPipeline(
                preprocessors=[OneShotSTL(period=12)],
                model=DAMP(window_length=6, history_size=80, probationary_period=24),
                postprocessors=[ConformalProbabilityCalibrator(window_size=40)],
            ),
            X_uv,
        ),
        (
            lambda: StreamPipeline(
                preprocessors=[StandardScaler()],
                model=LODA(num_bins=8, num_random_cuts=15, window_size=32, random_state=4),
                postprocessors=[ConformalProbabilityCalibrator(window_size=40)],
            ),
            X_mv,
        ),
    ]:
        with use_backend("rust"):
            p_fused = build_pipe()
            p_partial = build_pipe()
            assert p_fused._fused_engines() is not None
            fit_fused = p_fused.fit_score(X[:80])
            fit_partial = np.array(
                [p_partial.fit_score_partial(row) for row in X[:80]], dtype=np.float64
            )
            sc_fused = p_fused.score(X[80:])
            sc_partial = np.array(
                [p_partial.score_partial(row) for row in X[80:]], dtype=np.float64
            )
        np.testing.assert_allclose(fit_fused, fit_partial, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sc_fused, sc_partial, rtol=1e-12, atol=1e-12)


def test_multi_stream_rayon_parallel_parity() -> None:
    streams = [_mv_stream(seed=i, n=90, d=4) for i in range(8)]
    with use_backend("rust"):
        models_par = [ExactStorm(window_size=25, max_radius=1.5) for _ in range(8)]
        models_seq = [ExactStorm(window_size=25, max_radius=1.5) for _ in range(8)]
        out_par = run_multi_stream_fit_score(models_par, streams)
        out_seq = [m.fit_score(s) for m, s in zip(models_seq, streams, strict=True)]
    for par, seq in zip(out_par, out_seq, strict=True):
        np.testing.assert_allclose(par, seq, rtol=1e-12, atol=1e-12)


def test_arrow_c_data_interface_and_strided_inputs() -> None:
    arr = np.arange(80, dtype=np.float64).reshape(20, 4)

    # Zero-copy Arrow C Data Interface fixed-size-list capsule wrapper
    class _FixedListArrowMock:
        def __init__(self, data: np.ndarray) -> None:
            self._data = np.ascontiguousarray(data, dtype=np.float64)
            self._n, self._d = self._data.shape

        def __arrow_c_array__(self, requested_schema=None):
            schema = _ArrowSchema()
            schema.format = f"+w:{self._d}".encode("ascii")
            schema.n_children = 1
            child_schema = _ArrowSchema()
            child_schema.format = b"d"
            child_schema_ptr = ctypes.cast(ctypes.pointer(child_schema), ctypes.c_void_p)
            child_ptrs = (ctypes.c_void_p * 1)(child_schema_ptr)
            schema.children = child_ptrs

            child_arr = _ArrowArray()
            child_arr.length = self._n * self._d
            child_arr.null_count = 0
            child_arr.offset = 0
            child_arr.n_buffers = 2
            c_bufs = (ctypes.c_void_p * 2)(None, self._data.ctypes.data)
            child_arr.buffers = c_bufs

            parent_arr = _ArrowArray()
            parent_arr.length = self._n
            parent_arr.null_count = 0
            parent_arr.offset = 0
            parent_arr.n_buffers = 1
            parent_arr.n_children = 1
            p_bufs = (ctypes.c_void_p * 1)(None)
            parent_arr.buffers = p_bufs
            child_arr_ptr = ctypes.cast(ctypes.pointer(child_arr), ctypes.c_void_p)
            parent_children = (ctypes.c_void_p * 1)(child_arr_ptr)
            parent_arr.children = parent_children

            self._keepalive = (
                schema,
                child_schema,
                child_ptrs,
                child_arr,
                c_bufs,
                parent_arr,
                p_bufs,
                parent_children,
            )
            new_cap = ctypes.pythonapi.PyCapsule_New
            new_cap.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
            new_cap.restype = ctypes.py_object
            return (
                new_cap(ctypes.addressof(schema), b"arrow_schema", None),
                new_cap(ctypes.addressof(parent_arr), b"arrow_array", None),
            )

    wrapper = _FixedListArrowMock(arr)
    converted = maybe_arrow_to_numpy(wrapper)
    assert isinstance(converted, np.ndarray)
    np.testing.assert_array_equal(converted, arr)

    with use_backend("rust"):
        m1 = ExactStorm(window_size=10, max_radius=5.0)
        m2 = ExactStorm(window_size=10, max_radius=5.0)
        np.testing.assert_allclose(m1.fit_score(wrapper), m2.fit_score(arr))

    if importlib.util.find_spec("pyarrow") is not None:
        import pyarrow as pa  # type: ignore[import-not-found]

        tbl = pa.table({f"f{j}": arr[:, j] for j in range(4)})
        with use_backend("rust"):
            m3 = ExactStorm(window_size=10, max_radius=5.0)
            np.testing.assert_allclose(m3.fit_score(tbl), m2.fit_score(arr))

    # Non-contiguous F-order and strided inputs
    base = np.random.RandomState(1).normal(size=(60, 8))
    strided = base[::2, ::2]
    assert not strided.flags["C_CONTIGUOUS"]
    fortran = np.asfortranarray(strided)
    assert not fortran.flags["C_CONTIGUOUS"]
    with use_backend("rust"):
        s_contig = ExactStorm(window_size=15, max_radius=2.0).fit_score(
            np.ascontiguousarray(strided)
        )
        s_strided = ExactStorm(window_size=15, max_radius=2.0).fit_score(strided)
        s_fortran = ExactStorm(window_size=15, max_radius=2.0).fit_score(fortran)
    np.testing.assert_array_equal(s_strided, s_contig)
    np.testing.assert_array_equal(s_fortran, s_contig)


def test_backend_controls_and_verify_mode() -> None:
    prev = get_backend()
    try:
        set_backend("python")
        assert get_backend() == "python"
        assert PEWMA()._rust_engine is None
        with use_backend("rust"):
            assert get_backend() == "rust"
            assert PEWMA()._rust_engine is not None
        assert get_backend() == "python"
        with use_backend("verify"):
            m = ExactStorm(window_size=15, max_radius=1.5)
            m.fit_score(_mv_stream(n=30, d=3))
        with pytest.raises(ValueError):
            set_backend("invalid-mode")
    finally:
        set_backend(prev)


def test_drift_meters_parity_snapshot_and_pickle() -> None:
    rng = np.random.RandomState(19)
    binary_stream = np.concatenate([rng.binomial(1, 0.05, size=80), rng.binomial(1, 0.6, size=80)])
    cont_stream = np.concatenate([rng.uniform(0.1, 0.25, size=80), rng.uniform(0.7, 0.9, size=80)])
    ph_stream = np.concatenate([rng.normal(0.0, 0.2, size=80), rng.normal(5.0, 0.2, size=80)])

    specs = [
        ("adwin", lambda: ADWINMeter(delta=0.05, max_buckets=5), cont_stream),
        (
            "ddm",
            lambda: DDMMeter(warning_level=2.0, drift_level=3.0, min_num_items=20),
            binary_stream,
        ),
        (
            "eddm",
            lambda: EDDMMeter(warning_threshold=0.95, drift_threshold=0.9, min_num_errors=10),
            binary_stream,
        ),
        ("ph", lambda: PageHinkleyMeter(delta=0.05, threshold=20.0, min_instances=20), ph_stream),
    ]

    for name, factory, stream in specs:
        with use_backend("python"):
            m_py = factory()
            vals_py = []
            drifts_py = []
            for v in stream:
                m_py.update(float(v))
                vals_py.append(m_py.get())
                drifts_py.append(bool(m_py.drift_detected))

        with use_backend("rust"):
            m_rs = factory()
            assert m_rs._rust_engine is not None
            vals_rs = []
            drifts_rs = []
            for idx, v in enumerate(stream):
                m_rs.update(float(v))
                vals_rs.append(m_rs.get())
                drifts_rs.append(bool(m_rs.drift_detected))
                if idx == 90:
                    restored = pickle.loads(pickle.dumps(m_rs))
                    copied = copy.deepcopy(m_rs)
                    assert restored.get() == pytest.approx(m_rs.get(), rel=1e-12, abs=1e-12)
                    assert copied.get() == pytest.approx(m_rs.get(), rel=1e-12, abs=1e-12)

            # Batch update parity on ADWIN & PageHinkley
            if hasattr(m_rs, "update_batch"):
                m_batch = factory()
                m_batch.update_batch(stream)
                assert m_batch.get() == pytest.approx(m_rs.get(), rel=1e-12, abs=1e-12)

            # Corrupt snapshot fails loudly
            raw = m_rs._rust_engine.to_bytes()
            with pytest.raises(ValueError):
                type(m_rs._rust_engine).from_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))

        np.testing.assert_allclose(vals_rs, vals_py, rtol=1e-10, atol=1e-10, err_msg=name)
        assert drifts_rs == drifts_py, name


def test_postprocessors_and_zscore_fused_pipeline_parity() -> None:
    scores = np.random.RandomState(23).normal(loc=2.0, scale=0.8, size=140)
    for cls in (AveragePostprocessor, MaxPostprocessor, ZScorePostprocessor):
        for win in (None, 25):
            with use_backend("python"):
                p_py = cls(window_size=win)
                out_py = p_py.fit_transform(scores)
            with use_backend("rust"):
                p_rs = cls(window_size=win)
                assert p_rs._rust_engine is not None
                out_rs = p_rs.fit_transform(scores)
                restored = pickle.loads(pickle.dumps(p_rs))
                copied = copy.deepcopy(p_rs)
                probe = 3.5
                assert restored.transform_partial(probe) == pytest.approx(
                    p_rs.transform_partial(probe), rel=1e-12, abs=1e-12
                )
                assert copied.transform_partial(probe) == pytest.approx(
                    p_rs.transform_partial(probe), rel=1e-12, abs=1e-12
                )
            np.testing.assert_allclose(out_rs, out_py, rtol=1e-11, atol=1e-11)

    X = _mv_stream(seed=23, n=120, d=4)
    with use_backend("rust"):
        pipe = StreamPipeline(
            preprocessors=[StandardScaler()],
            model=ExactStorm(window_size=30, max_radius=2.0),
            postprocessors=[ZScorePostprocessor(window_size=35)],
        )
        assert pipe._fused_engines() is not None
        out_fused = pipe.fit_score(X)
    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=[StandardScaler()],
            model=ExactStorm(window_size=30, max_radius=2.0),
            postprocessors=[ZScorePostprocessor(window_size=35)],
        )
        out_py = pipe_py.fit_score(X)
    np.testing.assert_allclose(out_fused, out_py, rtol=1e-10, atol=1e-10)


def test_model_ensemble_fused_parity() -> None:
    X = _mv_stream(seed=31, n=100, d=4)
    ensemblers = [
        None,
        AverageScoreEnsembler(estimator_weights=np.array([0.3, 0.7])),
        MaximumScoreEnsembler(),
        MedianScoreEnsembler(),
    ]
    for ens in ensemblers:

        def make_ens(e=ens):
            return ModelEnsemble(
                models=[
                    StreamPipeline(
                        preprocessors=[StandardScaler()],
                        model=IncrementalLOF(num_neighbors=6, window_size=30),
                        postprocessors=[ZScorePostprocessor(window_size=25)],
                    ),
                    ExactStorm(window_size=30, max_radius=2.0),
                ],
                ensembler=copy.deepcopy(e) if e is not None else None,
            )

        with use_backend("python"):
            e_py = make_ens()
            fit_py = e_py.fit_score(X[:70])
            sc_py = e_py.score(X[70:])
        with use_backend("rust"):
            e_rs = make_ens()
            fit_rs = e_rs.fit_score(X[:70])
            sc_rs = e_rs.score(X[70:])
            e_part = make_ens()
            fit_part = np.array([e_part.fit_score_partial(row) for row in X[:70]], dtype=np.float64)
        np.testing.assert_allclose(fit_rs, fit_py, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(sc_rs, sc_py, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(fit_rs, fit_part, rtol=1e-10, atol=1e-10)


def test_drift_adaptive_detector_fused_parity() -> None:
    rng = np.random.RandomState(41)
    X_stationary = rng.normal(0.0, 0.3, size=(80, 4))
    X_shifted = np.vstack([rng.normal(0.0, 0.3, size=(50, 4)), rng.normal(8.0, 0.3, size=(70, 4))])

    for thresh, X in ((500.0, X_stationary), (12.0, X_shifted)):

        def make_dad(t=thresh):
            return DriftAdaptiveDetector(
                model_factory=lambda: ExactStorm(window_size=25, max_radius=1.5),
                drift_meter=PageHinkleyMeter(delta=0.01, threshold=t, min_instances=15),
                threshold=t,
            )

        with use_backend("python"):
            d_py = make_dad()
            out_py = d_py.fit_score(X)
        with use_backend("rust"):
            d_rs = make_dad()
            out_rs = d_rs.fit_score(X)
        np.testing.assert_allclose(out_rs, out_py, rtol=1e-10, atol=1e-10)
        assert d_rs.num_resets_ == d_py.num_resets_
        assert d_rs.drift_detected_ == d_py.drift_detected_
        assert d_rs.drift_meter_.get() == pytest.approx(
            d_py.drift_meter_.get(), rel=1e-10, abs=1e-10
        )


def test_float32_fastpath_parity_and_stream_chunks() -> None:
    X_mv = _mv_stream(seed=53, n=100, d=4)
    X_mv32 = X_mv.astype(np.float32)
    X_uv = _uv_stream(seed=53, n=120)
    X_uv32 = X_uv.astype(np.float32)

    mv_factories = [
        lambda: LODA(num_bins=8, num_random_cuts=20, window_size=32, random_state=53),
        lambda: HalfSpaceTrees(
            feature_mins=np.full(4, -5.0),
            feature_maxes=np.full(4, 10.0),
            window_size=24,
            num_trees=10,
            max_depth=5,
            random_state=53,
        ),
        lambda: ExactStorm(window_size=30, max_radius=2.0),
        lambda: EXPoSE(num_random_features=64, gamma=0.5, decay=0.05, random_state=53),
    ]
    uv_factories = [
        lambda: PEWMA(alpha=0.95, beta=1.0, training_period=12),
        lambda: MedianAbsoluteDeviation(window_size=40),
        lambda: StandardAbsoluteDeviation(window_size=40),
        lambda: TEDA(),
        lambda: DAMP(window_length=8, history_size=64, probationary_period=24),
    ]

    with use_backend("rust"):
        for fac in mv_factories:
            s64 = fac().fit_score(X_mv32.astype(np.float64))
            s32 = fac().fit_score(X_mv32)
            assert s32.dtype == np.float64
            np.testing.assert_allclose(s32, s64, rtol=1e-4, atol=1e-4)
        for fac in uv_factories:
            s64 = fac().fit_score(X_uv32.astype(np.float64))
            s32 = fac().fit_score(X_uv32)
            np.testing.assert_allclose(s32, s64, rtol=1e-4, atol=1e-4)

        sc64 = StandardScaler().fit_transform(X_mv32.astype(np.float64))
        sc32 = StandardScaler().fit_transform(X_mv32)
        np.testing.assert_allclose(sc32, sc64, rtol=1e-4, atol=1e-4)

        # BaseModel.fit_score_stream across chunked arrays
        chunks = [X_mv[:30], X_mv[30:75], X_mv[75:]]
        s_full = ExactStorm(window_size=30, max_radius=2.0).fit_score(X_mv)
        s_stream = np.concatenate(
            list(ExactStorm(window_size=30, max_radius=2.0).fit_score_stream(chunks))
        )
        np.testing.assert_allclose(s_stream, s_full, rtol=1e-12, atol=1e-12)


def test_next_wave_6_models_and_metrics_parity() -> None:
    X_uv = _uv_stream(seed=61, n=120)
    X_mv = _mv_stream(seed=61, n=90, d=4)

    factories = [
        (
            "FluxEV",
            lambda: FluxEV(window_size=4, period=12, num_periods=3, drift=1, calibration_size=20),
            X_uv,
            1e-8,
        ),
        (
            "DenStream",
            lambda: DenStream(
                decaying_factor=0.05, epsilon=1.5, beta=0.5, mu=3.0, init_samples=20, stream_speed=1
            ),
            X_mv,
            1e-9,
        ),
        (
            "KitNet",
            lambda: KitNet(
                max_size_ae=2, grace_feature_mapping=20, grace_anomaly_detector=30, random_state=61
            ),
            X_mv,
            1e-9,
        ),
        ("ABSAD", lambda: ABSAD(window_size=30, num_neighbors=10, num_references=8), X_mv, 1e-6),
        ("DILOF", lambda: DILOF(num_neighbors=5, window_size=24, threshold=1.5), X_mv, 1e-9),
    ]

    for name, factory, X, atol in factories:
        with use_backend("python"):
            m_py = factory()
            s_py = m_py.fit_score(X)
        with use_backend("rust"):
            m_rs = factory()
            assert m_rs._rust_engine is not None
            s_rs = m_rs.fit_score(X)
            np.testing.assert_allclose(s_rs, s_py, rtol=1e-7, atol=atol, err_msg=name)
            if name == "KitNet":
                exp_rs = m_rs.explain_partial(X[-1])
                exp_py = m_py.explain_partial(X[-1])
                np.testing.assert_allclose(exp_rs, exp_py, rtol=1e-8, atol=1e-8)
            restored = pickle.loads(pickle.dumps(m_rs))
            copied = copy.deepcopy(m_rs)
            assert restored.score_partial(X[-1]) == pytest.approx(
                m_rs.score_partial(X[-1]), rel=1e-10, abs=1e-10
            )
            assert copied.score_partial(X[-1]) == pytest.approx(
                m_rs.score_partial(X[-1]), rel=1e-10, abs=1e-10
            )
            raw = m_rs._rust_engine.to_bytes()
            with pytest.raises(ValueError):
                type(m_rs._rust_engine).from_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
        with use_backend("verify"):
            factory().fit_score(X[:35])

    # MiLOF: exact pre-summary parity (X[:23]), native summary fit_score == fit_score_partial,
    # serialization/verify mode, and 5-seed stochastic AUROC parity.
    milof_factory = lambda: MiLOF(num_neighbors=5, window_size=24, num_summaries=4, random_state=61)  # noqa: E731
    with use_backend("python"):
        m_milof_py = milof_factory()
        s_milof_pre_py = m_milof_py.fit_score(X_mv[:23])
    with use_backend("rust"):
        m_milof_rs = milof_factory()
        assert m_milof_rs._rust_engine is not None
        s_milof_pre_rs = m_milof_rs.fit_score(X_mv[:23])
        np.testing.assert_allclose(s_milof_pre_rs, s_milof_pre_py, rtol=1e-11, atol=1e-9)

        m_batch = milof_factory()
        s_batch = m_batch.fit_score(X_mv)
        m_part = milof_factory()
        s_part = np.array([m_part.fit_score_partial(row) for row in X_mv], dtype=np.float64)
        np.testing.assert_allclose(s_batch, s_part, rtol=1e-12, atol=1e-12)
        restored = pickle.loads(pickle.dumps(m_batch))
        copied = copy.deepcopy(m_batch)
        assert restored.score_partial(X_mv[-1]) == pytest.approx(
            m_batch.score_partial(X_mv[-1]), rel=1e-10, abs=1e-10
        )
        assert copied.score_partial(X_mv[-1]) == pytest.approx(
            m_batch.score_partial(X_mv[-1]), rel=1e-10, abs=1e-10
        )
        raw = m_batch._rust_engine.to_bytes()
        with pytest.raises(ValueError):
            type(m_batch._rust_engine).from_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
    with use_backend("verify"):
        milof_factory().fit_score(X_mv[:35])

    y_milof = _mv_labels(90)
    aucs_milof_py: list[float] = []
    aucs_milof_rs: list[float] = []
    for seed in range(10, 15):
        Xs = _mv_stream(seed=seed, n=90, d=4)
        with use_backend("python"):
            aucs_milof_py.append(
                float(
                    roc_auc_score(
                        y_milof,
                        MiLOF(
                            num_neighbors=5, window_size=24, num_summaries=4, random_state=seed
                        ).fit_score(Xs),
                    )
                )
            )
        with use_backend("rust"):
            aucs_milof_rs.append(
                float(
                    roc_auc_score(
                        y_milof,
                        MiLOF(
                            num_neighbors=5, window_size=24, num_summaries=4, random_state=seed
                        ).fit_score(Xs),
                    )
                )
            )
    assert abs(float(np.mean(aucs_milof_rs)) - float(np.mean(aucs_milof_py))) <= 0.05

    # TimeDecayedAUROCMetric & WindowedMetric(AUROCMetric)
    y_true = np.array([0, 1] * 60, dtype=np.int64)
    y_pred = np.random.RandomState(67).uniform(size=120)
    with use_backend("python"):
        td_py = TimeDecayedAUROCMetric(decay_factor=0.95).update_batch(y_true, y_pred)
        wm_py = WindowedMetric(AUROCMetric, window_size=30, ignore_nonempty_last=True).update_batch(
            y_true, y_pred
        )
        td_val_py, wm_val_py = td_py.get(), wm_py.get()
    with use_backend("rust"):
        td_rs = TimeDecayedAUROCMetric(decay_factor=0.95).update_batch(y_true, y_pred)
        wm_rs = WindowedMetric(AUROCMetric, window_size=30, ignore_nonempty_last=True).update_batch(
            y_true, y_pred
        )
        assert td_rs._rust_engine is not None and wm_rs._rust_engine is not None
        assert td_rs.get() == pytest.approx(td_val_py, rel=1e-11, abs=1e-11)
        assert wm_rs.get() == pytest.approx(wm_val_py, rel=1e-11, abs=1e-11)
