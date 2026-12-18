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
    CPOD,
    D3,
    DAMP,
    DILOF,
    FRAHST,
    GNGA,
    HTM,
    IDKS,
    KELOS,
    KNNCAD,
    LODA,
    MCOD,
    MIDAS,
    NETS,
    PEWMA,
    SAND,
    STARE,
    TEDA,
    ADeMS,
    AnyOut,
    ApproxStorm,
    ChangeFinder,
    CostSensitiveStreamModel,
    DenStream,
    DriftAdaptiveDetector,
    ExactStorm,
    EXPoSE,
    FeedbackHST,
    FluxEV,
    HalfSpaceTrees,
    HoltWinters,
    IncrementalLOF,
    Inqmad,
    KitNet,
    LocalOutlierProbability,
    LocalPolynomialDetector,
    MatrixProfile,
    MedianAbsoluteDeviation,
    MemStream,
    MiLOF,
    ModelEnsemble,
    MStream,
    OeSNNUAD,
    OnlineIsolationForest,
    OnlineKMeans,
    OnlineOneClassSVM,
    PCBIsolationForest,
    RelativeEntropy,
    RobustRandomCutForest,
    RSForest,
    RSHash,
    SDOstream,
    SeasonalESD,
    SeasonalHybridESD,
    SedanSpot,
    SmartSifter,
    SpectralResidual,
    StandardAbsoluteDeviation,
    StreamingAutoregressiveDetector,
    StreamingRHF,
    StreamKMPlusPlus,
    StreamPipeline,
    ThreshLEAP,
    ZeroShotEmbeddingDetector,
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
    MedianPostprocessor,
    NonparametricDynamicThresholdPostprocessor,
    QuantileFilter,
    ThresholdFilter,
    ZScorePostprocessor,
)
from pysad.transform.preprocessing import (
    DrainLogParser,
    InstanceStandardScaler,
    InstanceUnitNormScaler,
    MinMaxScaler,
    OneShotSTL,
    SeasonalTrendDecomposer,
    ShingleTransformer,
    StandardScaler,
)
from pysad.transform.probability_calibration import (
    AnomalyLikelihoodProbabilityCalibrator,
    ConformalProbabilityCalibrator,
    ConformalTSFMCalibrator,
    GaussianTailProbabilityCalibrator,
    SPOTProbabilityCalibrator,
)
from pysad.transform.projection import StreamhashProjector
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


def test_verify_mode_all_rust_components() -> None:
    X_mv = _mv_stream(seed=71, n=50, d=4)
    X_uv = _uv_stream(seed=71, n=65)
    X_pos = _pos_mv_stream(seed=71, n=40, d=4)
    X_edge = _edge_stream(seed=71, n=40)

    def _stream_for(kind: str) -> np.ndarray:
        if kind == "uv":
            return X_uv
        if kind == "pos_mv":
            return X_pos
        if kind == "edge":
            return X_edge
        return X_mv

    with use_backend("verify"):
        for name, kind, _ in DETERMINISTIC_AND_EXACT_DETECTORS:
            X = _stream_for(kind)
            m = _make_component(name, seed=7, init_x=X_mv[:25])
            m.fit(X[:20])
            m.score(X[20:25])
            m.fit_score(X[25:35])
            m.fit_partial(X[35])
            m.score_partial(X[35])
            m.fit_score_partial(X[36])

        for name, kind in STOCHASTIC_AUROC_DETECTORS:
            X = _stream_for(kind)
            m = _make_component(name, seed=7)
            m.fit_score(X[:30])
            m.fit_partial(X[30])
            m.score_partial(X[30])
            m.fit_score_partial(X[31])

        wave6 = [
            (FluxEV(window_size=4, period=12, num_periods=3, drift=1, calibration_size=20), X_uv),
            (
                DenStream(
                    decaying_factor=0.05,
                    epsilon=1.5,
                    beta=0.5,
                    mu=3.0,
                    init_samples=20,
                    stream_speed=1,
                ),
                X_mv,
            ),
            (
                KitNet(
                    max_size_ae=2,
                    grace_feature_mapping=15,
                    grace_anomaly_detector=20,
                    random_state=71,
                ),
                X_mv,
            ),
            (ABSAD(window_size=20, num_neighbors=8, num_references=6), X_mv),
            (DILOF(num_neighbors=4, window_size=20, threshold=1.5), X_mv),
            (MiLOF(num_neighbors=4, window_size=20, num_summaries=4, random_state=71), X_mv),
        ]
        for model, X in wave6:
            model.fit_score(X[:35])
            model.fit_partial(X[35])
            model.score_partial(X[35])
            model.fit_score_partial(X[36])

        # Drift meters (exercise normal, warning, and drift transitions)
        rng = np.random.RandomState(73)
        bin_err = np.concatenate([np.zeros(25, dtype=float), rng.binomial(1, 0.8, size=60)])
        cont = np.concatenate([rng.uniform(0.1, 0.2, size=40), rng.uniform(0.75, 0.9, size=40)])
        ph_vals = np.concatenate([rng.normal(0.0, 0.1, size=25), rng.normal(6.0, 0.1, size=35)])
        adwin = ADWINMeter(delta=0.05, max_buckets=5)
        for v in cont:
            adwin.update(float(v))
        adwin.get()

        ddm = DDMMeter(warning_level=1.5, drift_level=2.5, min_num_items=15)
        eddm = EDDMMeter(warning_threshold=0.95, drift_threshold=0.85, min_num_errors=6)
        for v in bin_err:
            ddm.update(float(v))
            eddm.update(float(v))

        ph = PageHinkleyMeter(delta=0.05, threshold=15.0, min_instances=15)
        for v in ph_vals:
            ph.update(float(v))

        # Postprocessors (unbounded and windowed)
        raw_scores = np.random.RandomState(79).normal(1.5, 0.6, size=40)
        for cls in (AveragePostprocessor, MaxPostprocessor, ZScorePostprocessor):
            for win in (None, 15):
                post = cls(window_size=win)
                post.fit_transform(raw_scores[:25])
                post.fit(raw_scores[25:32])
                post.transform(raw_scores[32:])
                post.fit_partial(float(raw_scores[0]))
                post.transform_partial(float(raw_scores[1]))
                post.fit_transform_partial(float(raw_scores[2]))

        # Preprocessors & conformal calibrator
        scaler = StandardScaler()
        scaler.fit_transform(X_mv[:20])
        scaler.transform_partial(X_mv[20])

        stl = OneShotSTL(period=12, lam=1.0, num_init_periods=3, num_iterations=6, shift_window=2)
        stl.fit_transform(X_uv)
        stl.transform_partial(X_uv[-1])

        drain = DrainLogParser(depth=4, st=0.4, max_child=3)
        logs = [
            "User admin logged in from 10.0.0.1",
            "User bob logged in from 10.0.0.2",
            "Service worker failed with code 500",
            "Disk alert on /dev/sda1 reached 95%",
        ]
        for line in logs:
            drain.fit_transform_partial(line)
        drain.fit_partial("User carol logged in from 10.0.0.3")
        drain.transform_partial("User admin logged in from 10.0.0.9")

        cal = ConformalProbabilityCalibrator(window_size=20)
        cal.fit_transform(raw_scores[:30])
        cal.transform_partial(float(raw_scores[30]))

        # Metrics
        y_true = np.array([0, 1] * 25, dtype=np.int64)
        y_pred = np.linspace(0.0, 1.0, 50)
        td = TimeDecayedAUROCMetric(decay_factor=0.9)
        td.update_batch(y_true[:30], y_pred[:30])
        for yt, yp in zip(y_true[30:], y_pred[30:], strict=True):
            td.update(int(yt), float(yp))
        td.get()

        wm = WindowedMetric(AUROCMetric, window_size=15, ignore_nonempty_last=True)
        wm.update_batch(y_true[:30], y_pred[:30])
        wm.update(int(y_true[30]), float(y_pred[30]))
        wm.get()


def test_rust_state_properties_and_batch_edge_cases() -> None:
    X_mv = _mv_stream(seed=83, n=80, d=4)
    rng = np.random.RandomState(83)

    with use_backend("rust"):
        # DDM / EDDM properties
        ddm = DDMMeter(warning_level=1.5, drift_level=2.5, min_num_items=15)
        eddm = EDDMMeter(warning_threshold=0.95, drift_threshold=0.85, min_num_errors=6)
        for v in np.concatenate([np.zeros(20), np.ones(40)]):
            ddm.update(float(v))
            eddm.update(float(v))
        assert ddm.num_items >= 1
        assert isinstance(ddm.drift_detected, bool)
        assert isinstance(ddm.warning_detected, bool)
        assert eddm.num_items >= 1 and eddm.num_errors >= 1
        assert isinstance(eddm.drift_detected, bool)
        assert isinstance(eddm.warning_detected, bool)

        # PageHinkley properties
        ph = PageHinkleyMeter(delta=0.05, threshold=15.0, min_instances=10)
        assert ph.num_items == 0
        for v in np.concatenate([rng.normal(0.0, 0.1, 20), rng.normal(5.0, 0.1, 20)]):
            ph.update(float(v))
        assert ph.num_items > 0
        assert np.isfinite(ph.mean) and ph.g_plus >= 0.0 and ph.g_minus <= 0.0
        assert isinstance(ph.drift_detected, bool)

        # ADWIN properties & empty get
        adwin = ADWINMeter(delta=0.05, max_buckets=5)
        assert adwin.get() == 0.0 and adwin.width == 0 and adwin.drift_detected is False
        for v in np.concatenate([np.full(30, 0.1), np.full(30, 0.9)]):
            adwin.update(float(v))
        assert adwin.width > 0

        # TEDA properties (initial empty mean_ == 0.0, 1-D scalar & MV updates)
        teda_1d = TEDA()
        assert teda_1d.count_ == 0 and teda_1d.variance_ == 0.0 and teda_1d.mean_ == 0.0
        teda_1d.fit_partial(np.array([2.0]))
        teda_1d.fit_partial(np.array([4.0]))
        assert teda_1d.count_ == 2 and teda_1d.variance_ >= 0.0
        assert np.asarray(teda_1d.mean_).shape != ()
        assert teda_1d.score_partial(np.array([6.0])) >= 0.0

        # PEWMA properties
        pewma = PEWMA(alpha=0.9, beta=1.0, training_period=5)
        assert pewma.count_ == 0 and pewma.s1_ == 0.0 and pewma.s2_ == 0.0
        pewma.fit_score(_uv_stream(seed=83, n=25))
        assert pewma.count_ == 25 and np.isfinite(pewma.s1_) and pewma.s2_ >= 0.0

        # DenStream properties & pruning
        den = DenStream(
            decaying_factor=0.2,
            epsilon=1.2,
            beta=0.5,
            mu=3.0,
            init_samples=15,
            stream_speed=1,
            prune_interval=5,
        )
        assert den.timestamp_ == -1 and den.initialized_ is False
        den.fit_score(X_mv)
        assert den.timestamp_ >= 0 and den.initialized_ is True
        assert isinstance(den.p_micro_clusters_, list) and isinstance(den.o_micro_clusters_, list)

        # MiLOF properties & empty batch
        milof = MiLOF(num_neighbors=4, window_size=16, num_summaries=3, random_state=83)
        assert milof.fit_score(np.empty((0, 4))).size == 0
        assert milof.centers_ is None and milof._merge_step == 0
        milof.fit_score(X_mv[:40])
        assert milof.centers_ is not None and milof.center_weights_ is not None
        assert milof.center_k_dists_ is not None and milof.center_reach_dists_ is not None
        assert milof._merge_step >= 1

        # HalfSpaceTrees mass & state properties
        hst = HalfSpaceTrees(
            feature_mins=np.full(4, -5.0),
            feature_maxes=np.full(4, 10.0),
            window_size=12,
            num_trees=6,
            max_depth=4,
            random_state=83,
        )
        hst.fit_score(X_mv[:30])
        assert hst.step > 0 and isinstance(hst.is_first_window, bool)
        assert hst.l_mass.shape == hst.r_mass.shape == (6, (1 << 5) - 1)

        # Postprocessor properties & batch/empty methods
        scores = np.array([1.0, 2.5, 0.5, 4.0, 3.0], dtype=np.float64)
        for cls in (AveragePostprocessor, MaxPostprocessor, ZScorePostprocessor):
            for win in (None, 3):
                p = cls(window_size=win)
                assert p.num_seen_ == 0
                assert p.transform(np.empty(0, dtype=np.float64)).size == 0
                p.fit(scores)
                assert p.num_seen_ == len(scores)
                tr = p.transform(scores[:2])
                assert tr.shape == (2,)

        # DrainLogParser batch, non-match, and max_child overflow
        drain = DrainLogParser(depth=4, st=0.4, max_child=2)
        logs = np.array(
            [
                "A one two",
                "B three four",
                "C five six",
                "D seven eight",
                "A one two",
            ],
            dtype=object,
        )
        ids = drain.fit_transform(logs)
        assert len(ids) == 5 and drain.transform_partial("completely unseen zzzz")[0] == -1.0
        drain.fit(logs[:2])
        assert drain.transform(logs[:2]).shape == (2, 1)

        # TimeDecayedAUROCMetric boolean, int32, and Python list batches
        metric = TimeDecayedAUROCMetric(decay_factor=0.9)
        metric.update_batch(np.array([False, True, False, True], dtype=bool), [0.1, 0.9, 0.2, 0.8])
        metric.update_batch(np.array([0, 1], dtype=np.int32), [0.3, 0.7])
        metric.update(1, 0.95)
        assert metric.has_both_classes() is True and metric.get() > 0.5

        # ExactStorm radius_ calibration property
        storm_auto = ExactStorm(window_size=10, max_radius=None)
        assert storm_auto.radius_ is None
        storm_auto.fit_score(X_mv[:15])
        assert storm_auto.radius_ is not None

    with use_backend("python"):
        assert AveragePostprocessor().fit_transform(np.empty(0, dtype=np.float64)).size == 0
        assert MaxPostprocessor().fit_transform(np.empty(0, dtype=np.float64)).size == 0
        orig_route = _kernels.rrcf_route_to_leaf
        _kernels.rrcf_route_to_leaf = None
        try:
            rrcf_py = RobustRandomCutForest(
                num_trees=12, shingle_size=2, tree_size=16, random_state=83
            )
            _, phi_empty = rrcf_py.score_explain_partial(X_mv[0])
            assert np.all(phi_empty == 0.0)
            rrcf_py.fit_score(X_mv[:25])
        finally:
            _kernels.rrcf_route_to_leaf = orig_route


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        (
            "ThreshLEAP",
            lambda: ThreshLEAP(window_size=24, num_neighbors=3, calibration_size=10),
        ),
        (
            "ThreshLEAP-fixed",
            lambda: ThreshLEAP(window_size=24, max_radius=1.2, num_neighbors=3),
        ),
        ("NETS", lambda: NETS(window_size=24, calibration_size=10)),
        ("NETS-zero", lambda: NETS(window_size=24, max_radius=0.0)),
        ("MCOD", lambda: MCOD(window_size=24, num_neighbors=2, calibration_size=10)),
        ("CPOD", lambda: CPOD(window_size=24, calibration_size=10)),
        ("KELOS", lambda: KELOS(window_size=24, radius=1.2, num_neighbors=4)),
        (
            "STARE",
            lambda: STARE(
                window_size=24, slide_size=6, num_neighbors=3, cell_size=0.35, skip_threshold=0.05
            ),
        ),
        ("AnyOut-mean", lambda: AnyOut(max_height=3, decay=0.05, snapshot_interval=5)),
        (
            "AnyOut-density",
            lambda: AnyOut(outlier_score="density", max_height=3, decay=0.05, snapshot_interval=5),
        ),
        (
            "ApproxStorm",
            lambda: ApproxStorm(
                window_size=24,
                num_neighbors=2,
                sample_fraction=0.2,
                calibration_size=10,
                random_state=42,
            ),
        ),
        (
            "D3",
            lambda: D3(window_size=24, sample_fraction=0.4, max_radius=0.8, random_state=42),
        ),
        ("OnlineKMeans", lambda: OnlineKMeans(num_clusters=3, max_centers=10, random_state=42)),
    ],
)
def test_tier1_rust_python_parity_batch_pickle_and_verify(name: str, factory) -> None:
    X = np.random.RandomState(11).uniform(0.0, 2.0, size=(70, 3)).astype(np.float64)
    X_f32 = X.astype(np.float32)

    with use_backend("python"):
        m_py = factory()
        s_py = np.array([m_py.fit_score_partial(x) for x in X], dtype=np.float64)

    with use_backend("rust"):
        m_rs = factory()
        s_rs = np.array([m_rs.fit_score_partial(x) for x in X], dtype=np.float64)
        m_batch = factory()
        s_batch = m_batch.fit_score(X)
        m_f32 = factory()
        s_f32 = m_f32.fit_score(X_f32)
        m_split = factory()
        s_split = []
        for x in X[:40]:
            s_split.append(m_split.score_partial(x))
            m_split.fit_partial(x)

        assert np.allclose(s_py, s_rs, rtol=1e-7, atol=1e-8), f"{name} partial mismatch"
        assert np.allclose(s_py, s_batch, rtol=1e-7, atol=1e-8), f"{name} batch mismatch"
        assert s_f32.shape == (len(X),) and np.all(np.isfinite(s_f32))
        assert np.allclose(s_py[:40], np.array(s_split), rtol=1e-7, atol=1e-8)

        restored = pickle.loads(pickle.dumps(m_split))
        for x in X[40:50]:
            assert abs(m_split.score_partial(x) - restored.score_partial(x)) <= 1e-10
            assert abs(m_split.fit_score_partial(x) - restored.fit_score_partial(x)) <= 1e-10

    with use_backend("verify"):
        m_vf = factory()
        for x in X[:35]:
            s = m_vf.fit_score_partial(x)
            assert np.isfinite(s)
        assert np.isfinite(m_vf.score_partial(X[35]))
        m_vf.fit_partial(X[35])


def test_tier1_state_properties_random_none_and_pipeline() -> None:
    X = np.random.RandomState(23).uniform(0.0, 2.0, size=(50, 3)).astype(np.float64)

    with use_backend("rust"):
        for m in (
            ThreshLEAP(window_size=15, calibration_size=8),
            NETS(window_size=15, calibration_size=8),
            MCOD(window_size=15, num_neighbors=2, calibration_size=8),
            CPOD(window_size=15, calibration_size=8),
            ApproxStorm(window_size=15, num_neighbors=2, sample_fraction=0.25, calibration_size=8),
        ):
            assert m.radius_ is None
            m.fit_score(X[:15])
            assert m.radius_ is not None

        ao = AnyOut(max_height=2, decay=0.05, snapshot_interval=5)
        assert ao.height_ == 1
        ao.fit_score(X)
        assert ao.height_ >= 1

        d3 = D3(window_size=15, sample_fraction=0.4, max_radius=0.5)
        assert d3.num_seen_ == 0
        d3.fit_score(X[:20])
        assert d3.num_seen_ == 20

        km = OnlineKMeans(num_clusters=3, max_centers=10)
        assert km.num_centers_ == 0 and km.num_seen_ == 0
        km.fit_score(X)
        assert km.num_centers_ >= 4 and km.num_seen_ > 0 and km.facility_cost_ > 0.0

        pipe = StreamPipeline(
            preprocessors=(StandardScaler(),),
            model=ThreshLEAP(window_size=20, max_radius=1.2, num_neighbors=3),
            postprocessors=(ZScorePostprocessor(window_size=15),),
        )
        out_rs = pipe.fit_score(X)
        assert out_rs.shape == (len(X),) and np.all(np.isfinite(out_rs))

    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=(StandardScaler(),),
            model=ThreshLEAP(window_size=20, max_radius=1.2, num_neighbors=3),
            postprocessors=(ZScorePostprocessor(window_size=15),),
        )
        out_py = pipe_py.fit_score(X)
        assert np.allclose(out_rs, out_py, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        ("ThreshLEAP", lambda: ThreshLEAP(window_size=20, max_radius=1.2, num_neighbors=3)),
        ("NETS", lambda: NETS(window_size=20, max_radius=1.2)),
        ("MCOD", lambda: MCOD(window_size=20, max_radius=1.2, num_neighbors=2)),
        ("CPOD", lambda: CPOD(window_size=20, max_radius=1.2)),
        ("KELOS", lambda: KELOS(window_size=20, radius=1.2, num_neighbors=4)),
        (
            "STARE",
            lambda: STARE(
                window_size=20, slide_size=5, num_neighbors=3, cell_size=0.35, skip_threshold=0.05
            ),
        ),
        ("AnyOut", lambda: AnyOut(max_height=3, decay=0.05, snapshot_interval=5)),
        (
            "ApproxStorm",
            lambda: ApproxStorm(
                window_size=20,
                num_neighbors=2,
                sample_fraction=0.25,
                max_radius=1.2,
                random_state=42,
            ),
        ),
        ("D3", lambda: D3(window_size=20, sample_fraction=0.4, max_radius=0.8, random_state=42)),
        ("OnlineKMeans", lambda: OnlineKMeans(num_clusters=3, max_centers=10, random_state=42)),
    ],
)
def test_tier1_pipeline_ensemble_and_drift_fusion_parity(name: str, factory) -> None:
    X = np.random.RandomState(31).uniform(0.0, 2.0, size=(55, 3)).astype(np.float64)

    with use_backend("rust"):
        pipe_rs = StreamPipeline(
            preprocessors=(StandardScaler(),),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=12),),
        )
        assert pipe_rs._fused_engines() is not None, f"{name} pipeline was not fused"
        s_pipe_rs = pipe_rs.fit_score(X)

        ens_pair_rs = ModelEnsemble(
            [factory(), LODA(num_bins=5, num_random_cuts=10, random_state=7)]
        )
        s_ens_rs = ens_pair_rs.fit_score(X)

        drift_rs = DriftAdaptiveDetector(factory, threshold=50.0)
        s_drift_rs = drift_rs.fit_score(X)

    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=(StandardScaler(),),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=12),),
        )
        s_pipe_py = pipe_py.fit_score(X)

        ens_pair_py = ModelEnsemble(
            [factory(), LODA(num_bins=5, num_random_cuts=10, random_state=7)]
        )
        s_ens_py = ens_pair_py.fit_score(X)

        drift_py = DriftAdaptiveDetector(factory, threshold=50.0)
        s_drift_py = drift_py.fit_score(X)

    assert np.allclose(s_pipe_rs, s_pipe_py, rtol=1e-7, atol=1e-8), f"{name} pipeline mismatch"
    assert np.allclose(s_ens_rs, s_ens_py, rtol=1e-7, atol=1e-8), f"{name} ensemble mismatch"
    assert np.allclose(s_drift_rs, s_drift_py, rtol=1e-7, atol=1e-8), f"{name} drift mismatch"


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        (
            "StreamingRHF",
            lambda: StreamingRHF(window_size=12, num_trees=8, height=4, random_state=42),
        ),
        (
            "RSForest",
            lambda: RSForest(
                window_size=12, num_trees=6, max_depth=5, node_size_limit=2, random_state=42
            ),
        ),
    ],
)
def test_streamingrhf_and_rsforest_rust_python_parity(name: str, factory) -> None:
    X = np.random.RandomState(17).normal(0.0, 1.0, size=(60, 4)).astype(np.float64)
    X_f32 = X.astype(np.float32)

    with use_backend("python"):
        m_py = factory()
        s_py = np.array([m_py.fit_score_partial(x) for x in X], dtype=np.float64)

    with use_backend("rust"):
        m_rs = factory()
        s_rs = np.array([m_rs.fit_score_partial(x) for x in X], dtype=np.float64)
        m_batch = factory()
        s_batch = m_batch.fit_score(X)
        m_f32 = factory()
        s_f32 = m_f32.fit_score(X_f32)
        m_split = factory()
        s_split = []
        for x in X[:35]:
            s_split.append(m_split.score_partial(x))
            m_split.fit_partial(x)

        assert np.allclose(s_py, s_rs, rtol=1e-9, atol=1e-10), f"{name} partial mismatch"
        assert np.allclose(s_py, s_batch, rtol=1e-9, atol=1e-10), f"{name} batch mismatch"
        assert s_f32.shape == (len(X),) and np.all(np.isfinite(s_f32))
        assert np.allclose(s_py[:35], np.array(s_split), rtol=1e-9, atol=1e-10)

        restored = pickle.loads(pickle.dumps(m_split))
        for x in X[35:45]:
            assert abs(m_split.score_partial(x) - restored.score_partial(x)) <= 1e-12
            assert abs(m_split.fit_score_partial(x) - restored.fit_score_partial(x)) <= 1e-12

        pipe_rs = StreamPipeline(
            preprocessors=(StandardScaler(),),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        assert pipe_rs._fused_engines() is not None
        s_pipe_rs = pipe_rs.fit_score(X)

        ens_rs = ModelEnsemble([factory(), LODA(num_bins=5, num_random_cuts=10, random_state=7)])
        s_ens_rs = ens_rs.fit_score(X)

        drift_rs = DriftAdaptiveDetector(factory, threshold=50.0)
        s_drift_rs = drift_rs.fit_score(X)

    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=(StandardScaler(),),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        s_pipe_py = pipe_py.fit_score(X)
        ens_py = ModelEnsemble([factory(), LODA(num_bins=5, num_random_cuts=10, random_state=7)])
        s_ens_py = ens_py.fit_score(X)
        drift_py = DriftAdaptiveDetector(factory, threshold=50.0)
        s_drift_py = drift_py.fit_score(X)

    assert np.allclose(s_pipe_rs, s_pipe_py, rtol=1e-9, atol=1e-10)
    assert np.allclose(s_ens_rs, s_ens_py, rtol=1e-9, atol=1e-10)
    assert np.allclose(s_drift_rs, s_drift_py, rtol=1e-9, atol=1e-10)

    with use_backend("verify"):
        m_vf = factory()
        for x in X[:30]:
            assert np.isfinite(m_vf.fit_score_partial(x))
        assert np.isfinite(m_vf.score_partial(X[30]))
        m_vf.fit_partial(X[30])


def test_rsforest_labels_and_global_rng_parity() -> None:
    from pysad.utils import fix_seed

    rng = np.random.RandomState(5)
    X = rng.normal(size=(40, 3))
    y = np.zeros(40, dtype=np.int64)
    y[3] = 1
    y[22] = 1

    with use_backend("python"):
        fix_seed(13)
        s_py = RSForest(window_size=10, num_trees=5, max_depth=4).fit_score(X, y)

    with use_backend("rust"):
        fix_seed(13)
        s_rs = RSForest(window_size=10, num_trees=5, max_depth=4).fit_score(X, y)

    assert np.allclose(s_py, s_rs, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("name", "factory", "is_univariate"),
    [
        (
            "MemStream",
            lambda: MemStream(
                window_size=12, num_neighbors=2, gamma=0.5, num_epochs=40, random_state=42
            ),
            False,
        ),
        (
            "SmartSifter",
            lambda: SmartSifter(num_components=3, discount=0.05, alpha=1.5, random_state=42),
            False,
        ),
        (
            "SeasonalESD",
            lambda: SeasonalESD(period=6, window_size=25, direction="both", robust=True),
            True,
        ),
        (
            "SeasonalHybridESD",
            lambda: SeasonalHybridESD(period=6, window_size=25, direction="both", robust=False),
            True,
        ),
    ],
)
def test_memstream_smartsifter_seasonalesd_rust_python_parity(
    name: str, factory, is_univariate: bool
) -> None:
    if is_univariate:
        X = _uv_stream(n=70)
    else:
        X = np.random.RandomState(23).normal(0.0, 1.0, size=(60, 4)).astype(np.float64)
    X_f32 = X.astype(np.float32)

    with use_backend("python"):
        m_py = factory()
        s_py = np.array([m_py.fit_score_partial(x) for x in X], dtype=np.float64)
        pre_py = factory().score_partial(X[0])

    with use_backend("rust"):
        pre_rs = factory().score_partial(X[0])
        m_rs = factory()
        s_rs = np.array([m_rs.fit_score_partial(x) for x in X], dtype=np.float64)
        m_batch = factory()
        s_batch = m_batch.fit_score(X)
        m_f32 = factory()
        s_f32 = m_f32.fit_score(X_f32)
        m_split = factory()
        s_split = []
        for x in X[:35]:
            s_split.append(m_split.score_partial(x))
            m_split.fit_partial(x)

        assert abs(pre_py - pre_rs) <= 1e-10, f"{name} initial score_partial mismatch"
        assert np.allclose(s_py, s_rs, rtol=1e-8, atol=1e-9), f"{name} partial mismatch"
        assert np.allclose(s_py, s_batch, rtol=1e-8, atol=1e-9), f"{name} batch mismatch"
        assert s_f32.shape == (len(X),) and np.all(np.isfinite(s_f32))
        assert np.allclose(s_py[:35], np.array(s_split), rtol=1e-8, atol=1e-9)

        restored = pickle.loads(pickle.dumps(m_split))
        for x in X[35:45]:
            assert abs(m_split.score_partial(x) - restored.score_partial(x)) <= 1e-11
            assert abs(m_split.fit_score_partial(x) - restored.fit_score_partial(x)) <= 1e-11

        pipe_rs = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        assert pipe_rs._fused_engines() is not None
        s_pipe_rs = pipe_rs.fit_score(X)

        if not is_univariate:
            ens_rs = ModelEnsemble(
                [factory(), LODA(num_bins=5, num_random_cuts=10, random_state=7)]
            )
            s_ens_rs = ens_rs.fit_score(X)
            drift_rs = DriftAdaptiveDetector(factory, threshold=50.0)
            s_drift_rs = drift_rs.fit_score(X)

    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        s_pipe_py = pipe_py.fit_score(X)
        if not is_univariate:
            ens_py = ModelEnsemble(
                [factory(), LODA(num_bins=5, num_random_cuts=10, random_state=7)]
            )
            s_ens_py = ens_py.fit_score(X)
            drift_py = DriftAdaptiveDetector(factory, threshold=50.0)
            s_drift_py = drift_py.fit_score(X)

    assert np.allclose(s_pipe_rs, s_pipe_py, rtol=1e-8, atol=1e-9)
    if not is_univariate:
        assert np.allclose(s_ens_rs, s_ens_py, rtol=1e-8, atol=1e-9)
        assert np.allclose(s_drift_rs, s_drift_py, rtol=1e-8, atol=1e-9)

    with use_backend("verify"):
        m_vf = factory()
        for x in X[:30]:
            assert np.isfinite(m_vf.fit_score_partial(x))
        assert np.isfinite(m_vf.score_partial(X[30]))
        m_vf.fit_partial(X[30])


def test_decision_and_auto_period_rust_python_parity() -> None:
    X_mv = np.random.RandomState(5).normal(0.0, 0.3, size=(40, 3))
    X_mv[-5:] += 8.0

    with use_backend("python"):
        ms_py = MemStream(window_size=12, num_epochs=30, random_state=42)
        p_py = ms_py.fit_predict(X_mv)

    with use_backend("rust"):
        ms_rs = MemStream(window_size=12, num_epochs=30, random_state=42)
        p_rs = ms_rs.fit_predict(X_mv)
        assert np.array_equal(p_py, p_rs)
        assert ms_rs.predict_partial(X_mv[-1]) == ms_py.predict_partial(X_mv[-1])

    t = np.arange(150)
    X_uv = (3.0 * np.sin(2.0 * np.pi * t / 12.0)).reshape(-1, 1)
    X_uv[120] += 8.0
    with use_backend("python"):
        s_py = SeasonalESD(
            window_size=50, auto_period=True, min_period=4, max_period=30, alpha=0.01
        ).fit_score(X_uv)
    with use_backend("rust"):
        s_rs = SeasonalESD(
            window_size=50, auto_period=True, min_period=4, max_period=30, alpha=0.01
        ).fit_score(X_uv)
    assert np.allclose(s_py, s_rs, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize(
    ("name", "factory", "stream_kind"),
    [
        (
            "HTM_raw",
            lambda: HTM(
                min_val=-2.0,
                max_val=4.0,
                probationary_period=12,
                likelihood=False,
                num_columns=32,
                num_cells_per_column=4,
                random_state=42,
            ),
            "timestamped",
        ),
        (
            "HTM_likelihood",
            lambda: HTM(
                min_val=-2.0,
                max_val=4.0,
                probationary_period=12,
                likelihood=True,
                num_columns=32,
                num_cells_per_column=4,
                random_state=42,
            ),
            "timestamped",
        ),
        (
            "Inqmad_states",
            lambda: Inqmad(input_shape=3, dim_x=16, initial_size=10, alpha=0.05, random_state=42),
            "multivariate",
        ),
        (
            "Inqmad_dense",
            lambda: Inqmad(input_shape=3, dim_x=6, initial_size=12, alpha=0.05, random_state=42),
            "multivariate",
        ),
        (
            "FeedbackHST",
            lambda: FeedbackHST(
                feature_mins=np.full(3, -3.0),
                feature_maxes=np.full(3, 3.0),
                window_size=10,
                num_trees=6,
                max_depth=3,
                feedback_budget=3,
                kl_alpha=0.2,
                max_epochs=15,
                score_transition_window=2,
                random_state=42,
            ),
            "multivariate",
        ),
    ],
)
def test_htm_inqmad_feedback_hst_rust_python_parity(name: str, factory, stream_kind: str) -> None:
    if stream_kind == "timestamped":
        vals = 0.5 + 0.3 * np.sin(np.arange(45) * 0.4)
        vals[30] = 6.0  # trigger spatial anomaly on HTM
        X = np.column_stack([3600.0 * np.arange(len(vals)), vals]).astype(np.float64)
    else:
        X = np.random.RandomState(19).normal(0.0, 0.7, size=(45, 3)).astype(np.float64)
    X_f32 = X.astype(np.float32)

    with use_backend("python"):
        m_py = factory()
        s_py = np.array([m_py.fit_score_partial(x) for x in X], dtype=np.float64)
        pre_py = factory().score_partial(X[0])

    with use_backend("rust"):
        pre_rs = factory().score_partial(X[0])
        m_rs = factory()
        s_rs = np.array([m_rs.fit_score_partial(x) for x in X], dtype=np.float64)
        s_batch = factory().fit_score(X)
        s_f32 = factory().fit_score(X_f32)
        m_split = factory()
        s_split = []
        for x in X[:25]:
            s_split.append(m_split.score_partial(x))
            m_split.fit_partial(x)

        assert abs(pre_py - pre_rs) <= 1e-10, f"{name} initial score_partial mismatch"
        assert np.allclose(s_py, s_rs, rtol=1e-6, atol=1e-7), f"{name} partial mismatch"
        assert np.allclose(s_py, s_batch, rtol=1e-6, atol=1e-7), f"{name} batch mismatch"
        assert s_f32.shape == (len(X),) and np.all(np.isfinite(s_f32))
        assert np.allclose(s_py[:25], np.array(s_split), rtol=1e-6, atol=1e-7)

        restored = pickle.loads(pickle.dumps(m_split))
        for x in X[25:35]:
            assert abs(m_split.score_partial(x) - restored.score_partial(x)) <= 1e-11
            assert abs(m_split.fit_score_partial(x) - restored.fit_score_partial(x)) <= 1e-11

        pipe_rs = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        assert pipe_rs._fused_engines() is not None
        s_pipe_rs = pipe_rs.fit_score(X)

        if stream_kind != "timestamped":
            ens_rs = ModelEnsemble(
                [factory(), LODA(num_bins=5, num_random_cuts=10, random_state=7)]
            )
            s_ens_rs = ens_rs.fit_score(X)
            drift_rs = DriftAdaptiveDetector(factory, threshold=50.0)
            s_drift_rs = drift_rs.fit_score(X)

    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        s_pipe_py = pipe_py.fit_score(X)
        if stream_kind != "timestamped":
            ens_py = ModelEnsemble(
                [factory(), LODA(num_bins=5, num_random_cuts=10, random_state=7)]
            )
            s_ens_py = ens_py.fit_score(X)
            drift_py = DriftAdaptiveDetector(factory, threshold=50.0)
            s_drift_py = drift_py.fit_score(X)

    assert np.allclose(s_pipe_rs, s_pipe_py, rtol=1e-6, atol=1e-7)
    if stream_kind != "timestamped":
        assert np.allclose(s_ens_rs, s_ens_py, rtol=1e-6, atol=1e-7)
        assert np.allclose(s_drift_rs, s_drift_py, rtol=1e-6, atol=1e-7)

    with use_backend("verify"):
        m_vf = factory()
        for x in X[:25]:
            assert np.isfinite(m_vf.fit_score_partial(x))
        assert np.isfinite(m_vf.score_partial(X[25]))
        m_vf.fit_partial(X[25])


def test_feedback_hst_feedback_and_explain_parity() -> None:
    rng = np.random.RandomState(11)
    X_init = rng.uniform(-0.8, 0.8, size=(10, 2))
    stream = np.vstack([rng.uniform(-0.8, 0.8, size=(20, 2)), rng.uniform(0.6, 0.99, size=(12, 2))])

    def make() -> FeedbackHST:
        return FeedbackHST(
            feature_mins=[-1.0, -1.0],
            feature_maxes=[1.0, 1.0],
            window_size=8,
            num_trees=5,
            max_depth=3,
            feedback_budget=3,
            tau=0.2,
            initial_window_X=X_init,
            max_epochs=15,
            score_transition_window=2,
            random_state=17,
        )

    def run_cycle(m: FeedbackHST):
        q = []
        s = []
        for x in stream:
            s.append(m.fit_score_partial(x))
            q.append(m.request_feedback(x))
        m.provide_feedback(np.array([0.0, 0.0]), 0)
        m.provide_feedback(np.array([0.95, 0.95]), 1)
        post = [m.score_partial(np.array([0.95, 0.95])) for _ in range(3)]
        sc_exp, exp = m.score_explain_partial(np.array([0.95, 0.95]))
        used = m.get_feedback_used()
        m.reset_feedback()
        return np.array(s), q, post, sc_exp, exp, used, m.get_feedback_used()

    with use_backend("python"):
        res_py = run_cycle(make())
    with use_backend("rust"):
        res_rs = run_cycle(make())

    assert np.allclose(res_py[0], res_rs[0], rtol=1e-7, atol=1e-8)
    assert res_py[1] == res_rs[1]
    assert np.allclose(res_py[2], res_rs[2], rtol=1e-7, atol=1e-8)
    assert res_rs[3] == pytest.approx(res_py[3], rel=1e-7, abs=1e-8)
    assert np.allclose(res_py[4], res_rs[4], rtol=1e-7, atol=1e-8)
    assert res_py[5] == res_rs[5] == 2
    assert res_py[6] == res_rs[6] == 0


def test_wave_b_snapshot_roundtrip_and_corruption() -> None:
    engines = [
        (_kernels.HtmEngine, lambda: _kernels.HtmEngine(-1.0, 2.0, 10, True, 16, 4, 1)),
        (
            _kernels.InqmadEngine,
            lambda: _kernels.InqmadEngine(3, 8, 1.0, 4, 0.05, 0.1, 1e-3, 1),
        ),
        (
            _kernels.FeedbackHstEngine,
            lambda: _kernels.FeedbackHstEngine(np.zeros(3), np.ones(3), 8, 4, 3, 2, 0.1, seed=1),
        ),
    ]
    X = np.random.RandomState(5).normal(0.5, 0.3, size=(12, 3)).astype(np.float64)
    for cls, factory in engines:
        eng = factory()
        if cls is _kernels.HtmEngine:
            pts = np.column_stack([3600.0 * np.arange(12), X[:, 0]]).astype(np.float64)
            eng.fit_score_batch(pts)
            probe = pts[-1]
        else:
            eng.fit_score_batch(X)
            probe = X[-1]
        snap = eng.to_bytes()
        restored = cls.from_bytes(snap)
        assert restored.score_partial(probe) == pytest.approx(eng.score_partial(probe), abs=1e-12)
        bad = bytearray(snap)
        bad[-1] ^= 0xFF
        with pytest.raises(ValueError):
            cls.from_bytes(bytes(bad))


def test_inqmad_auto_backend_threshold() -> None:
    with use_backend("auto"):
        assert Inqmad(input_shape=3, dim_x=256)._rust_engine is not None
        assert Inqmad(input_shape=3, dim_x=512)._rust_engine is None
    with use_backend("rust"):
        assert Inqmad(input_shape=3, dim_x=512)._rust_engine is not None


_WAVE_C_SKIP = pytest.mark.skipif(
    _kernels.GngaEngine is None,
    reason="Wave C native engines require compiled pysad_kernels",
)


@_WAVE_C_SKIP
@pytest.mark.parametrize(
    ("name", "factory", "stream_kind"),
    [
        ("GNGA", lambda: GNGA(k=5, max_age=8, max_neurons=16, random_state=42), "multivariate"),
        (
            "IDKS",
            lambda: IDKS(
                input_shape=3,
                window_size=20,
                num_partitions=12,
                num_samples=4,
                random_state=42,
            ),
            "multivariate",
        ),
        ("MatrixProfile", lambda: MatrixProfile(window_length=4, history_size=24), "univariate"),
        (
            "PCBIsolationForest",
            lambda: PCBIsolationForest(num_trees=12, window_size=20, stat_size=5, random_state=42),
            "multivariate",
        ),
    ],
)
def test_wave_c_rust_python_parity(name: str, factory, stream_kind: str) -> None:
    if stream_kind == "univariate":
        raw = np.sin(np.arange(55) * 0.4) + 0.05 * np.random.RandomState(11).normal(size=55)
        raw[35] = 6.0
        X = raw.reshape(-1, 1).astype(np.float64)
    else:
        rng = np.random.RandomState(23)
        X = rng.normal(0.0, 0.5, size=(55, 3)).astype(np.float64)
        X[35:] += 4.0  # induce concept drift for GNGA & PCBIsolationForest
    X_f32 = X.astype(np.float32)

    with use_backend("python"):
        m_py = factory()
        s_py = np.array([m_py.fit_score_partial(x) for x in X], dtype=np.float64)
        pre_py = factory().score_partial(X[0])

    with use_backend("rust"):
        pre_rs = factory().score_partial(X[0])
        m_rs = factory()
        s_rs = np.array([m_rs.fit_score_partial(x) for x in X], dtype=np.float64)
        s_batch = factory().fit_score(X)
        s_f32 = factory().fit_score(X_f32)
        m_split = factory()
        s_split = []
        for x in X[:28]:
            s_split.append(m_split.score_partial(x))
            m_split.fit_partial(x)

        assert abs(pre_py - pre_rs) <= 1e-12, f"{name} initial score_partial mismatch"
        assert np.allclose(s_py, s_rs, rtol=1e-7, atol=1e-8), f"{name} partial mismatch"
        assert np.allclose(s_py, s_batch, rtol=1e-7, atol=1e-8), f"{name} batch mismatch"
        assert s_f32.shape == (len(X),) and np.all(np.isfinite(s_f32))
        assert np.allclose(s_py[:28], np.array(s_split), rtol=1e-7, atol=1e-8)

        restored = pickle.loads(pickle.dumps(m_split))
        for x in X[28:40]:
            assert abs(m_split.score_partial(x) - restored.score_partial(x)) <= 1e-11
            assert abs(m_split.fit_score_partial(x) - restored.fit_score_partial(x)) <= 1e-11

        pipe_rs = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        assert pipe_rs._fused_engines() is not None
        s_pipe_rs = pipe_rs.fit_score(X)

    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        s_pipe_py = pipe_py.fit_score(X)
    assert np.allclose(s_pipe_py, s_pipe_rs, rtol=1e-7, atol=1e-8)

    with use_backend("verify"):
        s_ver = factory().fit_score(X)
        assert np.allclose(s_py, s_ver, rtol=1e-7, atol=1e-8)


@_WAVE_C_SKIP
def test_wave_c_gnga_predict_and_pcb_explain_parity() -> None:
    X = np.random.RandomState(7).normal(0.0, 0.4, size=(40, 3)).astype(np.float64)
    X[25:] += 5.0

    with use_backend("python"):
        g_py = GNGA(k=4, max_age=8, max_neurons=16, random_state=5)
        preds_py = g_py.fit_predict(X)
        pcb_py = PCBIsolationForest(num_trees=8, window_size=20, stat_size=5, random_state=5)
        pcb_py.fit(X[:24])
        sc_py, sh_py = pcb_py.score_explain_partial(X[25])

    with use_backend("rust"):
        g_rs = GNGA(k=4, max_age=8, max_neurons=16, random_state=5)
        preds_rs = g_rs.fit_predict(X)
        pcb_rs = PCBIsolationForest(num_trees=8, window_size=20, stat_size=5, random_state=5)
        pcb_rs.fit(X[:24])
        sc_rs, sh_rs = pcb_rs.score_explain_partial(X[25])

    np.testing.assert_array_equal(preds_py, preds_rs)
    assert sc_rs == pytest.approx(sc_py, rel=1e-10, abs=1e-12)
    np.testing.assert_allclose(sh_rs, sh_py, rtol=1e-10, atol=1e-12)


@_WAVE_C_SKIP
def test_wave_c_snapshot_roundtrip_and_corruption() -> None:
    engines = [
        (_kernels.GngaEngine, lambda: _kernels.GngaEngine(5, 10, 20, 42)),
        (_kernels.IdksEngine, lambda: _kernels.IdksEngine(3, 12, 8, 4, 42)),
        (_kernels.MatrixProfileEngine, lambda: _kernels.MatrixProfileEngine(4, 24)),
        (
            _kernels.PcbIsolationForestEngine,
            lambda: _kernels.PcbIsolationForestEngine(8, 12, 4, 0.05, 42),
        ),
    ]
    X = np.random.RandomState(5).normal(0.5, 0.3, size=(16, 3)).astype(np.float64)
    for cls, factory in engines:
        eng = factory()
        if cls is _kernels.MatrixProfileEngine:
            pts = X[:, :1].copy()
            eng.fit_score_batch(pts)
            probe = pts[-1]
        else:
            eng.fit_score_batch(X)
            probe = X[-1]
        snap = eng.to_bytes()
        restored = cls.from_bytes(snap)
        assert restored.score_partial(probe) == pytest.approx(eng.score_partial(probe), abs=1e-12)
        bad = bytearray(snap)
        bad[-1] ^= 0xFF
        with pytest.raises(ValueError):
            cls.from_bytes(bytes(bad))


_WAVE_D_SKIP = pytest.mark.skipif(
    _kernels.OesnnUadEngine is None,
    reason="Wave D native engines require compiled pysad_kernels",
)


@_WAVE_D_SKIP
@pytest.mark.parametrize(
    ("name", "factory", "stream_kind"),
    [
        (
            "OeSNNUAD",
            lambda: OeSNNUAD(
                window_size=16,
                num_input_neurons=5,
                num_output_neurons=10,
                random_state=42,
            ),
            "univariate",
        ),
        (
            "SedanSpot",
            lambda: SedanSpot(sample_size=20, tick_size=2, num_walks=8, random_state=42),
            "edge",
        ),
        (
            "ChangeFinder-cp",
            lambda: ChangeFinder(order=2, discount=0.1, window_size=4, change_point=True),
            "univariate",
        ),
        (
            "ChangeFinder-outlier",
            lambda: ChangeFinder(order=3, discount=0.05, window_size=1, change_point=False),
            "univariate",
        ),
        (
            "StreamingAutoregressiveDetector-1",
            lambda: StreamingAutoregressiveDetector(order=1, discount=0.05),
            "univariate",
        ),
        (
            "StreamingAutoregressiveDetector-3",
            lambda: StreamingAutoregressiveDetector(order=3, discount=0.05),
            "univariate",
        ),
        (
            "SpectralResidual",
            lambda: SpectralResidual(
                window_size=24,
                filter_size=3,
                num_average_points=8,
                num_estimated_points=5,
                num_gradient_points=4,
            ),
            "univariate",
        ),
    ],
)
def test_wave_d_rust_python_parity(name: str, factory, stream_kind: str) -> None:
    if stream_kind == "edge":
        rng = np.random.RandomState(23)
        X = rng.randint(0, 6, size=(55, 2)).astype(np.float64)
        X[35] = [0.0, 99.0]
    else:
        raw = np.sin(np.arange(55) * 0.4) + 0.05 * np.random.RandomState(11).normal(size=55)
        raw[35] = 6.0
        X = raw.reshape(-1, 1).astype(np.float64)
    X_f32 = X.astype(np.float32)

    with use_backend("python"):
        m_py = factory()
        s_py = np.array([m_py.fit_score_partial(x) for x in X], dtype=np.float64)
        pre_py = factory().score_partial(X[0])

    with use_backend("rust"):
        pre_rs = factory().score_partial(X[0])
        m_rs = factory()
        s_rs = np.array([m_rs.fit_score_partial(x) for x in X], dtype=np.float64)
        s_batch = factory().fit_score(X)
        s_f32 = factory().fit_score(X_f32)
        m_split = factory()
        s_split = []
        for x in X[:28]:
            s_split.append(m_split.score_partial(x))
            m_split.fit_partial(x)

        assert abs(pre_py - pre_rs) <= 1e-12, f"{name} initial score_partial mismatch"
        assert np.allclose(s_py, s_rs, rtol=1e-7, atol=1e-8), f"{name} partial mismatch"
        assert np.allclose(s_py, s_batch, rtol=1e-7, atol=1e-8), f"{name} batch mismatch"
        assert s_f32.shape == (len(X),) and np.all(np.isfinite(s_f32))
        assert np.allclose(s_py[:28], np.array(s_split), rtol=1e-7, atol=1e-8)

        restored = pickle.loads(pickle.dumps(m_split))
        for x in X[28:40]:
            assert abs(m_split.score_partial(x) - restored.score_partial(x)) <= 1e-11
            assert abs(m_split.fit_score_partial(x) - restored.fit_score_partial(x)) <= 1e-11

        pipe_rs = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        assert pipe_rs._fused_engines() is not None
        s_pipe_rs = pipe_rs.fit_score(X)

    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        s_pipe_py = pipe_py.fit_score(X)
    assert np.allclose(s_pipe_py, s_pipe_rs, rtol=1e-7, atol=1e-8)

    with use_backend("verify"):
        s_ver = factory().fit_score(X)
        assert np.allclose(s_py, s_ver, rtol=1e-7, atol=1e-8)


@_WAVE_D_SKIP
def test_wave_d_oesnn_predict_and_sedanspot_reservoir_parity() -> None:
    from pysad.utils import fix_seed

    X_uni = np.random.RandomState(7).normal(0.0, 0.3, size=(40, 1)).astype(np.float64)
    X_uni[30] = 5.0
    X_edge = np.random.RandomState(9).randint(0, 6, size=(45, 2)).astype(np.float64)

    with use_backend("python"):
        o_py = OeSNNUAD(window_size=12, num_input_neurons=5, epsilon=2.0, random_state=5)
        preds_py = o_py.fit_predict(X_uni)
        fix_seed(17)
        s_py = SedanSpot(sample_size=15, random_state=None)
        scores_py = s_py.fit_score(X_edge)
        res_py = list(s_py.reservoir_)

    with use_backend("rust"):
        o_rs = OeSNNUAD(window_size=12, num_input_neurons=5, epsilon=2.0, random_state=5)
        preds_rs = o_rs.fit_predict(X_uni)
        fix_seed(17)
        s_rs = SedanSpot(sample_size=15, random_state=None)
        scores_rs = s_rs.fit_score(X_edge)
        res_rs = list(s_rs.reservoir_)

    np.testing.assert_array_equal(preds_py, preds_rs)
    np.testing.assert_allclose(scores_py, scores_rs, rtol=1e-10, atol=1e-12)
    assert res_rs == res_py


@_WAVE_D_SKIP
def test_wave_d_snapshot_roundtrip_and_corruption() -> None:
    engines = [
        (
            _kernels.OesnnUadEngine,
            lambda: _kernels.OesnnUadEngine(12, 5, 8, 0.17, 0.6, 0.6, 0.9, 4.0, 42),
        ),
        (_kernels.SedanSpotEngine, lambda: _kernels.SedanSpotEngine(12, 1, 5, 0.15, 42)),
        (_kernels.ChangeFinderEngine, lambda: _kernels.ChangeFinderEngine(2, 0.1, 3, True)),
        (
            _kernels.StreamingAutoregressiveEngine,
            lambda: _kernels.StreamingAutoregressiveEngine(2, 0.05),
        ),
        (_kernels.SpectralResidualEngine, lambda: _kernels.SpectralResidualEngine(16, 3, 4, 3, 3)),
    ]
    X_uni = np.random.RandomState(5).normal(0.5, 0.3, size=(20, 1)).astype(np.float64)
    X_edge = np.random.RandomState(5).randint(0, 6, size=(20, 2)).astype(np.float64)
    for cls, factory in engines:
        eng = factory()
        pts = X_edge if cls is _kernels.SedanSpotEngine else X_uni
        eng.fit_score_batch(pts)
        probe = pts[-1]
        snap = eng.to_bytes()
        restored = cls.from_bytes(snap)
        assert restored.score_partial(probe) == pytest.approx(eng.score_partial(probe), abs=1e-12)
        bad = bytearray(snap)
        bad[-1] ^= 0xFF
        with pytest.raises(ValueError):
            cls.from_bytes(bytes(bad))


_WAVE_E_SKIP = pytest.mark.skipif(
    _kernels.LocalPolynomialEngine is None,
    reason="Wave E native engines require compiled pysad_kernels",
)

_WAVE_E_ANCHORS = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


@_WAVE_E_SKIP
@pytest.mark.parametrize(
    ("name", "factory", "stream_kind"),
    [
        (
            "LocalPolynomialDetector-deg1",
            lambda: LocalPolynomialDetector(window_size=12, degree=1),
            "univariate",
        ),
        (
            "LocalPolynomialDetector-deg2",
            lambda: LocalPolynomialDetector(window_size=15, degree=2),
            "univariate",
        ),
        ("ADeMS", lambda: ADeMS(num_components=1, sketch_size=2), "multivariate"),
        ("FRAHST", lambda: FRAHST(random_state=42), "multivariate"),
        (
            "RelativeEntropy",
            lambda: RelativeEntropy(min_val=-2.0, max_val=8.0, num_bins=5, window_size=6, step=1),
            "univariate",
        ),
        (
            "RelativeEntropy-step",
            lambda: RelativeEntropy(min_val=-2.0, max_val=8.0, num_bins=5, window_size=6, step=3),
            "univariate",
        ),
        (
            "HoltWinters",
            lambda: HoltWinters(period=8, window_size=3, threshold=1),
            "univariate",
        ),
        (
            "CostSensitiveStreamModel",
            lambda: CostSensitiveStreamModel(cost_ratio=10.0, learning_rate=0.05),
            "multivariate",
        ),
        (
            "ZeroShotEmbeddingDetector",
            lambda: ZeroShotEmbeddingDetector(semantic_anchors=_WAVE_E_ANCHORS, temperature=0.5),
            "multivariate",
        ),
    ],
)
def test_wave_e_rust_python_parity(name: str, factory, stream_kind: str) -> None:
    if stream_kind == "univariate":
        raw = np.sin(np.arange(55) * 0.5) + 0.05 * np.random.RandomState(11).normal(size=55)
        raw[35] = 6.0
        X = raw.reshape(-1, 1).astype(np.float64)
    else:
        rng = np.random.RandomState(23)
        X = rng.normal(0.0, 0.5, size=(55, 3)).astype(np.float64)
        X[35:] += 4.0
    X_f32 = X.astype(np.float32)

    with use_backend("python"):
        m_py = factory()
        s_py = np.array([m_py.fit_score_partial(x) for x in X], dtype=np.float64)
        pre_py = factory().score_partial(X[0])

    with use_backend("rust"):
        pre_rs = factory().score_partial(X[0])
        m_rs = factory()
        s_rs = np.array([m_rs.fit_score_partial(x) for x in X], dtype=np.float64)
        s_batch = factory().fit_score(X)
        s_f32 = factory().fit_score(X_f32)
        m_split = factory()
        s_split = []
        for x in X[:28]:
            s_split.append(m_split.score_partial(x))
            m_split.fit_partial(x)

        assert abs(pre_py - pre_rs) <= 1e-12, f"{name} initial score_partial mismatch"
        assert np.allclose(s_py, s_rs, rtol=1e-7, atol=1e-8), f"{name} partial mismatch"
        assert np.allclose(s_py, s_batch, rtol=1e-7, atol=1e-8), f"{name} batch mismatch"
        assert s_f32.shape == (len(X),) and np.all(np.isfinite(s_f32))
        assert np.allclose(s_py[:28], np.array(s_split), rtol=1e-7, atol=1e-8)

        restored = pickle.loads(pickle.dumps(m_split))
        for x in X[28:40]:
            assert abs(m_split.score_partial(x) - restored.score_partial(x)) <= 1e-11
            assert abs(m_split.fit_score_partial(x) - restored.fit_score_partial(x)) <= 1e-11

        pipe_rs = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        assert pipe_rs._fused_engines() is not None
        s_pipe_rs = pipe_rs.fit_score(X)

    with use_backend("python"):
        pipe_py = StreamPipeline(
            preprocessors=(),
            model=factory(),
            postprocessors=(ZScorePostprocessor(window_size=10),),
        )
        s_pipe_py = pipe_py.fit_score(X)
    assert np.allclose(s_pipe_py, s_pipe_rs, rtol=1e-7, atol=1e-8)

    with use_backend("verify"):
        s_ver = factory().fit_score(X)
        assert np.allclose(s_py, s_ver, rtol=1e-7, atol=1e-8)


@_WAVE_E_SKIP
def test_wave_e_labeled_initial_and_decision_parity() -> None:
    rng = np.random.RandomState(19)
    X_mv = rng.normal(0.0, 0.4, size=(40, 3)).astype(np.float64)
    y_bin = (np.arange(40) % 7 == 0).astype(np.int32)
    X_mv[y_bin == 1] += 3.0
    X_uni = np.tile(np.sin(np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)), 4).reshape(-1, 1)
    X_uni[28] = 8.0
    init_X = np.tile([1.0, 0.0, 0.0], (8, 1))

    with use_backend("python"):
        cs_py = CostSensitiveStreamModel(cost_ratio=20.0, learning_rate=0.05)
        cs_scores_py = cs_py.fit_score(X_mv, y_bin)
        ad_py = ADeMS(num_components=1, sketch_size=2, threshold=0.5, initial_X=init_X)
        ad_scores_py = ad_py.fit_score(X_mv)
        hw_py = HoltWinters(period=8, window_size=2, threshold=1)
        hw_preds_py = hw_py.fit_predict(X_uni)
        fr_py = FRAHST(random_state=5)
        fr_preds_py = fr_py.fit_predict(X_mv)
        re_py = RelativeEntropy(min_val=-2.0, max_val=9.0, window_size=6)
        re_preds_py = re_py.fit_predict(X_uni)

    with use_backend("rust"):
        cs_rs = CostSensitiveStreamModel(cost_ratio=20.0, learning_rate=0.05)
        cs_scores_rs = cs_rs.fit_score(X_mv, y_bin)
        ad_rs = ADeMS(num_components=1, sketch_size=2, threshold=0.5, initial_X=init_X)
        ad_scores_rs = ad_rs.fit_score(X_mv)
        hw_rs = HoltWinters(period=8, window_size=2, threshold=1)
        hw_preds_rs = hw_rs.fit_predict(X_uni)
        fr_rs = FRAHST(random_state=5)
        fr_preds_rs = fr_rs.fit_predict(X_mv)
        re_rs = RelativeEntropy(min_val=-2.0, max_val=9.0, window_size=6)
        re_preds_rs = re_rs.fit_predict(X_uni)

    np.testing.assert_allclose(cs_scores_py, cs_scores_rs, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ad_scores_py, ad_scores_rs, rtol=1e-7, atol=1e-8)
    np.testing.assert_array_equal(hw_preds_py, hw_preds_rs)
    np.testing.assert_array_equal(fr_preds_py, fr_preds_rs)
    np.testing.assert_array_equal(re_preds_py, re_preds_rs)


@_WAVE_E_SKIP
def test_wave_e_snapshot_roundtrip_and_corruption() -> None:
    engines = [
        (_kernels.LocalPolynomialEngine, lambda: _kernels.LocalPolynomialEngine(12, 1)),
        (_kernels.AdemsEngine, lambda: _kernels.AdemsEngine(1, 2, None)),
        (_kernels.FrahstEngine, lambda: _kernels.FrahstEngine(0.96, 0.96, 0.98, 42)),
        (
            _kernels.RelativeEntropyEngine,
            lambda: _kernels.RelativeEntropyEngine(-2.0, 8.0, 5, 6, 1, 1, 0.01),
        ),
        (
            _kernels.HoltWintersEngine,
            lambda: _kernels.HoltWintersEngine(8, 0.1, 0.0035, 0.1, 2.0, 3, 1),
        ),
        (
            _kernels.CostSensitiveStreamEngine,
            lambda: _kernels.CostSensitiveStreamEngine(10.0, 0.05),
        ),
        (
            _kernels.ZeroShotEmbeddingEngine,
            lambda: _kernels.ZeroShotEmbeddingEngine(_WAVE_E_ANCHORS, 1.0, True),
        ),
    ]
    X_uni = np.random.RandomState(5).normal(0.5, 0.3, size=(20, 1)).astype(np.float64)
    X_mv = np.random.RandomState(5).normal(0.5, 0.3, size=(20, 3)).astype(np.float64)
    for cls, factory in engines:
        eng = factory()
        pts = (
            X_uni
            if cls
            in (
                _kernels.LocalPolynomialEngine,
                _kernels.RelativeEntropyEngine,
                _kernels.HoltWintersEngine,
            )
            else X_mv
        )
        eng.fit_score_batch(pts)
        probe = pts[-1]
        snap = eng.to_bytes()
        restored = cls.from_bytes(snap)
        assert restored.score_partial(probe) == pytest.approx(eng.score_partial(probe), abs=1e-12)
        bad = bytearray(snap)
        bad[-1] ^= 0xFF
        with pytest.raises(ValueError):
            cls.from_bytes(bytes(bad))


_WAVE_F_SKIP = pytest.mark.skipif(
    _kernels.SpotCalibratorEngine is None or _kernels.ShingleTransformerEngine is None,
    reason="Wave F Rust engines not built into installed pysad_kernels",
)


@_WAVE_F_SKIP
@pytest.mark.parametrize(
    ("name", "factory", "stream_kind"),
    [
        ("MinMaxScaler", MinMaxScaler, "pre"),
        ("InstanceStandardScaler", InstanceStandardScaler, "pre"),
        ("InstanceUnitNormScaler", lambda: InstanceUnitNormScaler(pow=2.0), "pre"),
        ("ShingleTransformer", lambda: ShingleTransformer(3), "pre"),
        ("SeasonalTrendDecomposer", lambda: SeasonalTrendDecomposer(4), "pre"),
        ("StreamhashProjector", lambda: StreamhashProjector(num_components=4), "pre"),
        ("MedianPostprocessor", lambda: MedianPostprocessor(window_size=6), "post"),
        ("ThresholdFilter", lambda: ThresholdFilter(threshold=0.5), "post"),
        ("QuantileFilter", lambda: QuantileFilter(q=0.8), "post"),
        (
            "NonparametricDynamicThreshold",
            lambda: NonparametricDynamicThresholdPostprocessor(window_size=25, span=3),
            "post_nonneg",
        ),
        (
            "GaussianTailProbabilityCalibrator",
            lambda: GaussianTailProbabilityCalibrator(window_size=12, short_window_size=3),
            "post",
        ),
        (
            "AnomalyLikelihoodProbabilityCalibrator",
            lambda: AnomalyLikelihoodProbabilityCalibrator(
                learning_period=4,
                num_estimation_samples=4,
                window_size=20,
                reestimation_period=4,
                short_window_size=3,
            ),
            "post",
        ),
        (
            "SPOTProbabilityCalibrator",
            lambda: SPOTProbabilityCalibrator(q=0.05, num_init=12, level=0.7, depth=4),
            "post",
        ),
        (
            "ConformalTSFMCalibrator",
            lambda: ConformalTSFMCalibrator(
                alpha=0.1, gamma=0.05, window_size=12, method="momentum"
            ),
            "post",
        ),
    ],
)
def test_wave_f_rust_python_parity(name: str, factory, stream_kind: str) -> None:
    rng = np.random.RandomState(31)
    if stream_kind == "pre":
        X = rng.normal(1.0, 0.5, size=(30, 3)).astype(np.float64)
        with use_backend("python"):
            p_py = factory()
            o_py = np.array([p_py.fit_transform_partial(x) for x in X], dtype=np.float64)
            f_py = p_py.transform(X[:8])
        with use_backend("rust"):
            p_rs = factory()
            o_rs = np.array([p_rs.fit_transform_partial(x) for x in X], dtype=np.float64)
            o_batch = factory().fit_transform(X)
            f_rs = p_rs.transform(X[:8])
            restored = pickle.loads(pickle.dumps(p_rs))
            np.testing.assert_allclose(
                p_rs.transform_partial(X[0]), restored.transform_partial(X[0]), atol=1e-11
            )
        np.testing.assert_allclose(o_py, o_rs, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(o_py, o_batch, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(f_py, f_rs, rtol=1e-9, atol=1e-10)
    else:
        scores = (
            np.abs(rng.normal(0.0, 1.0, size=40))
            if stream_kind == "post_nonneg"
            else rng.normal(0.0, 1.0, size=40)
        )
        scores[28] = 6.0
        with use_backend("python"):
            c_py = factory()
            o_py = np.array(
                [c_py.fit_transform_partial(float(s)) for s in scores], dtype=np.float64
            )
            t_py = c_py.transform(scores[:10])
        with use_backend("rust"):
            c_rs = factory()
            o_rs = np.array(
                [c_rs.fit_transform_partial(float(s)) for s in scores], dtype=np.float64
            )
            o_batch = factory().fit_transform(scores)
            t_rs = c_rs.transform(scores[:10])
            restored = pickle.loads(pickle.dumps(c_rs))
            assert (
                abs(
                    c_rs.transform_partial(float(scores[0]))
                    - restored.transform_partial(float(scores[0]))
                )
                <= 1e-11
            )
        np.testing.assert_allclose(o_py, o_rs, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(o_py, o_batch, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(t_py, t_rs, rtol=1e-9, atol=1e-10)

    X_pipe = np.abs(rng.normal(0.5, 0.5, size=(35, 3))).astype(np.float64)
    with use_backend("rust"):
        pre_stage = factory() if stream_kind == "pre" else MinMaxScaler()
        posts_rs: tuple[object, ...] = (
            (ConformalProbabilityCalibrator(window_size=12), factory())
            if stream_kind == "post_nonneg"
            else ((factory(),) if stream_kind != "pre" else (ThresholdFilter(0.5),))
        )
        pipe_rs = StreamPipeline(
            preprocessors=(pre_stage,),
            model=LODA(random_state=7),
            postprocessors=posts_rs,  # type: ignore[arg-type]
        )
        assert pipe_rs._fused_engines() is not None
        p_out_rs = pipe_rs.fit_score(X_pipe)
    with use_backend("python"):
        pre_py = factory() if stream_kind == "pre" else MinMaxScaler()
        posts_py: tuple[object, ...] = (
            (ConformalProbabilityCalibrator(window_size=12), factory())
            if stream_kind == "post_nonneg"
            else ((factory(),) if stream_kind != "pre" else (ThresholdFilter(0.5),))
        )
        pipe_py = StreamPipeline(
            preprocessors=(pre_py,),
            model=LODA(random_state=7),
            postprocessors=posts_py,  # type: ignore[arg-type]
        )
        p_out_py = pipe_py.fit_score(X_pipe)
    np.testing.assert_allclose(p_out_py, p_out_rs, rtol=1e-8, atol=1e-9)


@_WAVE_F_SKIP
def test_wave_f_snapshot_roundtrip_and_corruption() -> None:
    pre_engines = [
        (_kernels.MinMaxScalerEngine, lambda: _kernels.MinMaxScalerEngine()),
        (_kernels.InstanceStandardScalerEngine, lambda: _kernels.InstanceStandardScalerEngine()),
        (_kernels.InstanceUnitNormScalerEngine, lambda: _kernels.InstanceUnitNormScalerEngine(2.0)),
        (_kernels.ShingleTransformerEngine, lambda: _kernels.ShingleTransformerEngine(3)),
        (
            _kernels.SeasonalTrendDecomposerEngine,
            lambda: _kernels.SeasonalTrendDecomposerEngine(4, None),
        ),
        (
            _kernels.StreamhashProjectorEngine,
            lambda: _kernels.StreamhashProjectorEngine(4, 1.0 / 3.0),
        ),
    ]
    X = np.random.RandomState(7).normal(0.5, 0.3, size=(16, 3)).astype(np.float64)
    for cls, factory in pre_engines:
        eng = factory()
        for row in X:
            eng.fit_transform_partial(row)
        snap = eng.to_bytes()
        restored = cls.from_bytes(snap)
        np.testing.assert_allclose(
            eng.transform_partial(X[-1]), restored.transform_partial(X[-1]), atol=1e-12
        )
        bad = bytearray(snap)
        bad[-1] ^= 0xFF
        with pytest.raises(ValueError):
            cls.from_bytes(bytes(bad))

    post_engines = [
        (_kernels.MedianPostprocessorEngine, lambda: _kernels.MedianPostprocessorEngine(6)),
        (_kernels.ThresholdFilterEngine, lambda: _kernels.ThresholdFilterEngine(0.5)),
        (_kernels.QuantileFilterEngine, lambda: _kernels.QuantileFilterEngine(0.8)),
        (
            _kernels.NonparametricDynamicThresholdEngine,
            lambda: _kernels.NonparametricDynamicThresholdEngine(20, 3.0, 0.13, None),
        ),
        (
            _kernels.GaussianTailCalibratorEngine,
            lambda: _kernels.GaussianTailCalibratorEngine(12, 3),
        ),
        (
            _kernels.AnomalyLikelihoodCalibratorEngine,
            lambda: _kernels.AnomalyLikelihoodCalibratorEngine(4, 4, 20, 4, 3),
        ),
        (
            _kernels.SpotCalibratorEngine,
            lambda: _kernels.SpotCalibratorEngine(0.05, 10, 0.7, 2, 50),
        ),
        (
            _kernels.ConformalTsfmCalibratorEngine,
            lambda: _kernels.ConformalTsfmCalibratorEngine(0.1, 0.05, 12, "simple", 0.95, True),
        ),
    ]
    scores = np.abs(np.random.RandomState(9).normal(0.5, 0.3, size=25)).astype(np.float64)
    for cls, factory in post_engines:
        eng = factory()
        for s in scores:
            eng.fit_transform_partial(float(s))
        snap = eng.to_bytes()
        restored = cls.from_bytes(snap)
        assert restored.transform_partial(float(scores[-1])) == pytest.approx(
            eng.transform_partial(float(scores[-1])), abs=1e-12
        )
        bad = bytearray(snap)
        bad[-1] ^= 0xFF
        with pytest.raises(ValueError):
            cls.from_bytes(bytes(bad))
