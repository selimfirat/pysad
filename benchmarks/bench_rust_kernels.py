"""Benchmark all 63 Rust-accelerated detectors (89 engines), pipeline fusion, and multi-stream parallelism."""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from pysad import use_backend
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


def _bench(fn: Callable[[], Any], repeats: int = 3) -> float:
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(statistics.median(times))


def _make_streams(seed: int = 42, d: int = 8) -> dict[str, Any]:
    rng = np.random.RandomState(seed)
    n_fast = 2000
    n_quad = 500

    mv_fast = rng.normal(0.0, 1.0, size=(n_fast, d)).astype(np.float64)
    mv_quad = mv_fast[:n_quad].copy()
    uv_fast = (
        5.0 + 2.0 * np.sin(2.0 * np.pi * np.arange(n_fast) / 24.0) + 0.1 * rng.normal(size=n_fast)
    ).reshape(-1, 1)
    uv_quad = uv_fast[:n_quad].copy()
    ts_fast = np.column_stack([np.arange(n_fast, dtype=np.float64) * 3600.0, uv_fast[:, 0]])
    ts_quad = ts_fast[:n_quad].copy()
    pos_fast = np.abs(mv_fast) + 0.25
    edge_fast = np.column_stack(
        [
            rng.randint(0, 64, size=n_fast),
            rng.randint(0, 64, size=n_fast),
        ]
    ).astype(np.float64)
    cal_fast = rng.normal(0.0, 1.0, size=n_fast).astype(np.float64)
    cal_pos = np.abs(cal_fast)
    bin_fast = (rng.rand(n_fast) > 0.9).astype(np.float64)
    logs_fast = [
        f"2026-01-01 00:{i % 60:02d}:00 INFO worker-{i % 8} processed item={i % 100} latency={(i % 17) + 1}ms"
        for i in range(n_fast)
    ]

    return {
        "mv_fast": mv_fast,
        "mv_quad": mv_quad,
        "uv_fast": uv_fast,
        "uv_quad": uv_quad,
        "ts_fast": ts_fast,
        "ts_quad": ts_quad,
        "pos_fast": pos_fast,
        "edge_fast": edge_fast,
        "cal_fast": cal_fast,
        "cal_pos": cal_pos,
        "bin_fast": bin_fast,
        "logs_fast": logs_fast,
    }


def _component_specs(d: int = 8, seed: int = 7) -> list[tuple[str, str, Callable[[], Any], str]]:
    return [
        (
            "LODA",
            "detector",
            lambda: LODA(num_bins=12, num_random_cuts=50, window_size=128, random_state=seed),
            "mv_fast",
        ),
        (
            "HalfSpaceTrees",
            "detector",
            lambda: HalfSpaceTrees(
                feature_mins=np.full(d, -5.0),
                feature_maxes=np.full(d, 5.0),
                window_size=128,
                num_trees=25,
                max_depth=6,
                random_state=seed,
            ),
            "mv_fast",
        ),
        (
            "RobustRandomCutForest",
            "detector",
            lambda: RobustRandomCutForest(
                num_trees=12, shingle_size=1, tree_size=64, time_decay=0.01, random_state=seed
            ),
            "mv_quad",
        ),
        (
            "StreamKMPlusPlus",
            "detector",
            lambda: StreamKMPlusPlus(
                num_clusters=5, coreset_size=32, num_iterations=10, random_state=seed
            ),
            "mv_quad",
        ),
        ("ExactStorm", "detector", lambda: ExactStorm(window_size=128, max_radius=2.5), "mv_fast"),
        ("PEWMA", "detector", lambda: PEWMA(alpha=0.95, beta=1.0, training_period=20), "uv_fast"),
        (
            "MedianAbsoluteDeviation",
            "detector",
            lambda: MedianAbsoluteDeviation(window_size=128),
            "uv_fast",
        ),
        (
            "StandardAbsoluteDeviation",
            "detector",
            lambda: StandardAbsoluteDeviation(window_size=128),
            "uv_fast",
        ),
        ("KNNCAD", "detector", lambda: KNNCAD(probationary_period=100), "uv_quad"),
        (
            "ConformalProbabilityCalibrator",
            "calibrator",
            lambda: ConformalProbabilityCalibrator(window_size=256),
            "cal_fast",
        ),
        (
            "DrainLogParser",
            "parser",
            lambda: DrainLogParser(depth=4, st=0.4, max_child=100),
            "logs_fast",
        ),
        (
            "OneShotSTL",
            "transformer",
            lambda: OneShotSTL(
                period=24, lam=1.0, num_init_periods=4, num_iterations=6, shift_window=4
            ),
            "uv_fast",
        ),
        (
            "RSHash",
            "detector",
            lambda: RSHash(
                feature_mins=np.full(d, -5.0),
                feature_maxes=np.full(d, 5.0),
                num_components=20,
                num_hash_fns=4,
                hash_range=256,
                random_state=seed,
            ),
            "mv_fast",
        ),
        (
            "xStream",
            "detector",
            lambda: xStream(
                num_components=25, n_chains=25, depth=8, window_size=128, random_state=seed
            ),
            "mv_fast",
        ),
        (
            "OnlineIsolationForest",
            "detector",
            lambda: OnlineIsolationForest(
                num_trees=20, max_leaf_samples=8, window_size=128, subsample=0.8, random_state=seed
            ),
            "mv_fast",
        ),
        (
            "DAMP",
            "detector",
            lambda: DAMP(window_length=12, history_size=256, probationary_period=48),
            "uv_fast",
        ),
        (
            "SAND",
            "detector",
            lambda: SAND(
                subsequence_length=8,
                centroid_length=12,
                num_clusters=6,
                batch_size=64,
                random_state=seed,
            ),
            "uv_fast",
        ),
        (
            "EXPoSE",
            "detector",
            lambda: EXPoSE(num_random_features=128, gamma=0.5, decay=0.05, random_state=seed),
            "mv_fast",
        ),
        ("StandardScaler", "transformer", lambda: StandardScaler(), "mv_fast"),
        (
            "SDOstream",
            "detector",
            lambda: SDOstream(
                num_observers=64,
                num_neighbors=5,
                idle_fraction=0.3,
                time_param=100.0,
                random_state=seed,
            ),
            "mv_fast",
        ),
        (
            "LocalOutlierProbability",
            "detector",
            lambda: LocalOutlierProbability(
                initial_X=np.random.RandomState(seed).normal(size=(40, d)), num_neighbors=8
            ),
            "mv_quad",
        ),
        ("TEDA", "detector", lambda: TEDA(), "uv_fast"),
        (
            "MStream",
            "detector",
            lambda: MStream(
                num_hash_fns=2,
                num_buckets=128,
                alpha=0.85,
                tick_size=20,
                log_transform=True,
                random_state=seed,
            ),
            "pos_fast",
        ),
        (
            "IncrementalLOF",
            "detector",
            lambda: IncrementalLOF(num_neighbors=6, window_size=64),
            "mv_quad",
        ),
        (
            "OnlineOneClassSVM",
            "detector",
            lambda: OnlineOneClassSVM(nu=0.2, learning_rate=0.05, window_size=64),
            "mv_quad",
        ),
        (
            "MIDAS",
            "detector",
            lambda: MIDAS(num_hash_fns=2, num_buckets=128, tick_size=20, random_state=seed),
            "edge_fast",
        ),
        (
            "FluxEV",
            "detector",
            lambda: FluxEV(window_size=8, period=24, num_periods=5, drift=2, calibration_size=100),
            "uv_fast",
        ),
        (
            "DenStream",
            "detector",
            lambda: DenStream(
                decaying_factor=0.05, epsilon=2.5, beta=0.5, mu=3.0, init_samples=40, stream_speed=1
            ),
            "mv_fast",
        ),
        (
            "KitNet",
            "detector",
            lambda: KitNet(
                max_size_ae=4,
                grace_feature_mapping=40,
                grace_anomaly_detector=120,
                random_state=seed,
            ),
            "mv_fast",
        ),
        (
            "ABSAD",
            "detector",
            lambda: ABSAD(window_size=64, num_neighbors=16, num_references=12),
            "mv_quad",
        ),
        (
            "DILOF",
            "detector",
            lambda: DILOF(num_neighbors=6, window_size=64, threshold=1.5),
            "mv_quad",
        ),
        (
            "MiLOF",
            "detector",
            lambda: MiLOF(num_neighbors=6, window_size=64, num_summaries=8, random_state=seed),
            "mv_quad",
        ),
        (
            "ThreshLEAP",
            "detector",
            lambda: ThreshLEAP(window_size=128, max_radius=2.5, num_neighbors=10),
            "mv_fast",
        ),
        (
            "NETS",
            "detector",
            lambda: NETS(window_size=128, max_radius=2.5),
            "mv_fast",
        ),
        (
            "MCOD",
            "detector",
            lambda: MCOD(window_size=128, max_radius=2.5, num_neighbors=5),
            "mv_fast",
        ),
        (
            "CPOD",
            "detector",
            lambda: CPOD(window_size=128, max_radius=2.5),
            "mv_fast",
        ),
        (
            "KELOS",
            "detector",
            lambda: KELOS(window_size=128, radius=1.5, num_neighbors=10),
            "mv_quad",
        ),
        (
            "STARE",
            "detector",
            lambda: STARE(
                window_size=120, slide_size=20, num_neighbors=5, cell_size=0.8, skip_threshold=0.1
            ),
            "mv_fast",
        ),
        (
            "AnyOut",
            "detector",
            lambda: AnyOut(max_height=4, decay=0.01, snapshot_interval=50),
            "mv_fast",
        ),
        (
            "ApproxStorm",
            "detector",
            lambda: ApproxStorm(
                window_size=128,
                max_radius=2.5,
                num_neighbors=5,
                sample_fraction=0.1,
                random_state=seed,
            ),
            "mv_fast",
        ),
        (
            "D3",
            "detector",
            lambda: D3(window_size=128, sample_fraction=0.1, max_radius=0.5, random_state=seed),
            "mv_fast",
        ),
        (
            "OnlineKMeans",
            "detector",
            lambda: OnlineKMeans(num_clusters=5, max_centers=50, random_state=seed),
            "mv_fast",
        ),
        (
            "StreamingRHF",
            "detector",
            lambda: StreamingRHF(window_size=50, num_trees=30, height=5, random_state=seed),
            "mv_fast",
        ),
        (
            "RSForest",
            "detector",
            lambda: RSForest(window_size=128, num_trees=20, max_depth=10, random_state=seed),
            "mv_fast",
        ),
        (
            "MemStream",
            "detector",
            lambda: MemStream(window_size=64, num_epochs=200, random_state=seed),
            "mv_fast",
        ),
        (
            "SmartSifter",
            "detector",
            lambda: SmartSifter(num_components=2, random_state=seed),
            "mv_fast",
        ),
        (
            "SeasonalESD",
            "detector",
            lambda: SeasonalESD(period=24, window_size=96),
            "uv_quad",
        ),
        (
            "SeasonalHybridESD",
            "detector",
            lambda: SeasonalHybridESD(period=24, window_size=96),
            "uv_quad",
        ),
        (
            "HTM",
            "detector",
            lambda: HTM(min_val=0.0, max_val=10.0, probationary_period=100, random_state=seed),
            "ts_quad",
        ),
        (
            "Inqmad",
            "detector",
            lambda: Inqmad(input_shape=d, dim_x=128, initial_size=64, random_state=seed),
            "mv_quad",
        ),
        (
            "FeedbackHST",
            "detector",
            lambda: FeedbackHST(
                feature_mins=np.full(d, -5.0),
                feature_maxes=np.full(d, 5.0),
                window_size=128,
                num_trees=20,
                max_depth=8,
                random_state=seed,
            ),
            "mv_fast",
        ),
        ("GNGA", "detector", lambda: GNGA(random_state=seed), "mv_fast"),
        (
            "IDKS",
            "detector",
            lambda: IDKS(input_shape=d, window_size=100, random_state=seed),
            "mv_fast",
        ),
        ("MatrixProfile", "detector", lambda: MatrixProfile(window_length=16), "uv_fast"),
        (
            "PCBIsolationForest",
            "detector",
            lambda: PCBIsolationForest(num_trees=50, window_size=128, random_state=seed),
            "mv_fast",
        ),
        (
            "OeSNNUAD",
            "detector",
            lambda: OeSNNUAD(
                window_size=100, num_input_neurons=10, num_output_neurons=50, random_state=seed
            ),
            "uv_fast",
        ),
        (
            "SedanSpot",
            "detector",
            lambda: SedanSpot(sample_size=50, tick_size=10, num_walks=10, random_state=seed),
            "edge_fast",
        ),
        ("ChangeFinder", "detector", lambda: ChangeFinder(order=1, window_size=5), "uv_fast"),
        (
            "StreamingAutoregressiveDetector",
            "detector",
            lambda: StreamingAutoregressiveDetector(order=1, discount=0.01),
            "uv_fast",
        ),
        ("SpectralResidual", "detector", lambda: SpectralResidual(window_size=64), "uv_fast"),
        (
            "LocalPolynomialDetector",
            "detector",
            lambda: LocalPolynomialDetector(window_size=50, degree=1),
            "uv_fast",
        ),
        ("ADeMS", "detector", lambda: ADeMS(num_components=4, sketch_size=8), "mv_fast"),
        ("FRAHST", "detector", lambda: FRAHST(alpha=0.96, random_state=seed), "mv_fast"),
        (
            "RelativeEntropy",
            "detector",
            lambda: RelativeEntropy(min_val=0.0, max_val=10.0, num_bins=5, window_size=52),
            "uv_fast",
        ),
        ("HoltWinters", "detector", lambda: HoltWinters(period=24), "uv_fast"),
        ("CostSensitiveStreamModel", "detector", lambda: CostSensitiveStreamModel(), "mv_fast"),
        (
            "ZeroShotEmbeddingDetector",
            "detector",
            lambda: ZeroShotEmbeddingDetector(
                semantic_anchors=np.random.RandomState(seed).normal(size=(10, d))
            ),
            "mv_fast",
        ),
        ("MinMaxScaler", "transformer", lambda: MinMaxScaler(), "mv_fast"),
        ("InstanceStandardScaler", "transformer", lambda: InstanceStandardScaler(), "mv_fast"),
        ("InstanceUnitNormScaler", "transformer", lambda: InstanceUnitNormScaler(), "mv_fast"),
        (
            "ShingleTransformer",
            "transformer",
            lambda: ShingleTransformer(shingle_size=4),
            "uv_fast",
        ),
        (
            "SeasonalTrendDecomposer",
            "transformer",
            lambda: SeasonalTrendDecomposer(season_length=24),
            "uv_fast",
        ),
        (
            "StreamhashProjector",
            "transformer",
            lambda: StreamhashProjector(num_components=8),
            "mv_fast",
        ),
        (
            "AveragePostprocessor",
            "calibrator",
            lambda: AveragePostprocessor(window_size=128),
            "cal_fast",
        ),
        ("MaxPostprocessor", "calibrator", lambda: MaxPostprocessor(window_size=128), "cal_fast"),
        (
            "MedianPostprocessor",
            "calibrator",
            lambda: MedianPostprocessor(window_size=128),
            "cal_fast",
        ),
        (
            "ZScorePostprocessor",
            "calibrator",
            lambda: ZScorePostprocessor(window_size=128),
            "cal_fast",
        ),
        ("ThresholdFilter", "calibrator", lambda: ThresholdFilter(threshold=0.5), "cal_fast"),
        ("QuantileFilter", "calibrator", lambda: QuantileFilter(q=0.95), "cal_fast"),
        (
            "NonparametricDynamicThresholdPostprocessor",
            "calibrator",
            lambda: NonparametricDynamicThresholdPostprocessor(window_size=256, span=32.0),
            "cal_pos",
        ),
        (
            "GaussianTailProbabilityCalibrator",
            "calibrator",
            lambda: GaussianTailProbabilityCalibrator(window_size=256),
            "cal_fast",
        ),
        (
            "AnomalyLikelihoodProbabilityCalibrator",
            "calibrator",
            lambda: AnomalyLikelihoodProbabilityCalibrator(
                learning_period=48,
                num_estimation_samples=20,
                window_size=256,
                reestimation_period=25,
            ),
            "cal_fast",
        ),
        (
            "SPOTProbabilityCalibrator",
            "calibrator",
            lambda: SPOTProbabilityCalibrator(q=0.01, num_init=100, level=0.95),
            "cal_fast",
        ),
        (
            "ConformalTSFMCalibrator",
            "calibrator",
            lambda: ConformalTSFMCalibrator(alpha=0.1, gamma=0.05, window_size=256),
            "cal_fast",
        ),
        ("ADWINMeter", "meter", lambda: ADWINMeter(delta=0.002, max_buckets=5), "cal_fast"),
        ("DDMMeter", "meter", lambda: DDMMeter(), "bin_fast"),
        ("EDDMMeter", "meter", lambda: EDDMMeter(), "bin_fast"),
        (
            "PageHinkleyMeter",
            "meter",
            lambda: PageHinkleyMeter(delta=0.05, threshold=25.0, min_instances=20),
            "cal_fast",
        ),
    ]


def _run_partial(factory: Callable[[], Any], kind: str, data: Any) -> None:
    comp = factory()
    if kind == "detector":
        for i in range(len(data)):
            comp.fit_score_partial(data[i])
    elif kind == "transformer":
        for i in range(len(data)):
            comp.fit_transform_partial(data[i])
    elif kind == "calibrator":
        for x in data:
            comp.fit_transform_partial(float(x))
    elif kind == "parser":
        for line in data:
            comp.fit_transform_partial(line)
    elif kind == "meter":
        for x in data:
            comp.update(float(x))
    else:
        raise ValueError(kind)


def _run_batch(factory: Callable[[], Any], kind: str, data: Any) -> None:
    comp = factory()
    if kind == "detector":
        comp.fit_score(data)
    elif kind in ("transformer", "calibrator", "parser"):
        comp.fit_transform(data)
    elif kind == "meter":
        if hasattr(comp, "update_batch"):
            comp.update_batch(data)
        else:
            for x in data:
                comp.update(float(x))
    else:
        raise ValueError(kind)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark all 89 PySAD Rust engines vs Python fallback."
    )
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats after warmup.")
    parser.add_argument("--dims", type=int, default=8, help="Multivariate feature dimensionality.")
    args = parser.parse_args()

    streams = _make_streams(d=args.dims)
    specs = _component_specs(d=args.dims)

    print(
        f"{'Component':<32} | {'N':>5} | {'Partial Py':>10} | {'Partial Rs':>10} | {'Part x':>7} | "
        f"{'Batch Py':>10} | {'Batch Rs':>10} | {'Batch x':>7}"
    )
    print("-" * 114)

    partial_speedups: list[float] = []
    batch_speedups: list[float] = []

    for name, kind, factory, stream_key in specs:
        data = streams[stream_key]
        n = len(data)
        if name == "LocalOutlierProbability":
            init_x = data[:40].copy()
            factory = lambda ix=init_x: LocalOutlierProbability(initial_X=ix, num_neighbors=8)  # noqa: E731

        with use_backend("python"):
            t_part_py = _bench(
                lambda f=factory, k=kind, d=data: _run_partial(f, k, d), repeats=args.repeats
            )
            t_batch_py = _bench(
                lambda f=factory, k=kind, d=data: _run_batch(f, k, d), repeats=args.repeats
            )

        with use_backend("rust"):
            t_part_rs = _bench(
                lambda f=factory, k=kind, d=data: _run_partial(f, k, d), repeats=args.repeats
            )
            t_batch_rs = _bench(
                lambda f=factory, k=kind, d=data: _run_batch(f, k, d), repeats=args.repeats
            )

        part_py_ps = n / t_part_py
        part_rs_ps = n / t_part_rs
        batch_py_ps = n / t_batch_py
        batch_rs_ps = n / t_batch_rs
        part_x = t_part_py / t_part_rs
        batch_x = t_batch_py / t_batch_rs
        partial_speedups.append(part_x)
        batch_speedups.append(batch_x)

        print(
            f"{name:<32} | {n:>5} | {part_py_ps:>8.0f}/s | {part_rs_ps:>8.0f}/s | {part_x:>6.2f}x | "
            f"{batch_py_ps:>8.0f}/s | {batch_rs_ps:>8.0f}/s | {batch_x:>6.2f}x"
        )

    print("\nPipeline Fusion & Multi-Stream Rayon Parallelism")
    print("-" * 80)

    pipelines = [
        (
            "Pipeline[StandardScaler|ExactStorm|Conformal]",
            lambda: StreamPipeline(
                preprocessors=[StandardScaler()],
                model=ExactStorm(window_size=128, max_radius=2.5),
                postprocessors=[ConformalProbabilityCalibrator(window_size=256)],
            ),
            streams["mv_fast"],
        ),
        (
            "Pipeline[OneShotSTL|DAMP|Conformal]",
            lambda: StreamPipeline(
                preprocessors=[
                    OneShotSTL(
                        period=24, lam=1.0, num_init_periods=4, num_iterations=6, shift_window=4
                    )
                ],
                model=DAMP(window_length=12, history_size=256, probationary_period=48),
                postprocessors=[ConformalProbabilityCalibrator(window_size=256)],
            ),
            streams["uv_fast"],
        ),
    ]

    for label, p_factory, p_data in pipelines:
        n = len(p_data)
        with use_backend("python"):
            tp_py = _bench(
                lambda f=p_factory, d=p_data: _run_partial(f, "detector", d), repeats=args.repeats
            )
            tb_py = _bench(
                lambda f=p_factory, d=p_data: _run_batch(f, "detector", d), repeats=args.repeats
            )
        with use_backend("rust"):
            tp_rs = _bench(
                lambda f=p_factory, d=p_data: _run_partial(f, "detector", d), repeats=args.repeats
            )
            tb_rs = _bench(
                lambda f=p_factory, d=p_data: _run_batch(f, "detector", d), repeats=args.repeats
            )
        print(
            f"{label:<46} | part {tp_py / tp_rs:>6.2f}x ({n / tp_rs:>9.0f}/s) | "
            f"batch {tb_py / tb_rs:>6.2f}x ({n / tb_rs:>9.0f}/s)"
        )

    multi_streams = [streams["mv_fast"].copy() for _ in range(8)]
    total_pts = sum(len(s) for s in multi_streams)
    with use_backend("python"):
        tm_py = _bench(
            lambda: run_multi_stream_fit_score(
                [ExactStorm(window_size=128, max_radius=2.5) for _ in range(8)],
                multi_streams,
            ),
            repeats=args.repeats,
        )
    with use_backend("rust"):
        tm_rs = _bench(
            lambda: run_multi_stream_fit_score(
                [ExactStorm(window_size=128, max_radius=2.5) for _ in range(8)],
                multi_streams,
            ),
            repeats=args.repeats,
        )
    print(
        f"{'Rayon 8-stream ExactStorm':<46} | batch {tm_py / tm_rs:>6.2f}x ({total_pts / tm_rs:>9.0f}/s vs {total_pts / tm_py:>8.0f}/s)"
    )

    # Ensemble fusion, DriftAdaptiveDetector fusion, float32 throughput & metrics
    ens_data = streams["mv_fast"]
    n_ens = len(ens_data)

    def make_ens():
        return ModelEnsemble(
            models=[
                LODA(num_bins=12, num_random_cuts=50, window_size=128, random_state=7),
                xStream(num_components=25, n_chains=25, depth=8, window_size=128, random_state=7),
                RobustRandomCutForest(
                    num_trees=12, shingle_size=1, tree_size=64, time_decay=0.01, random_state=7
                ),
            ]
        )

    with use_backend("python"):
        te_py = _bench(lambda: make_ens().fit_score(ens_data), repeats=args.repeats)
        td_py = _bench(
            lambda: DriftAdaptiveDetector(
                model_factory=lambda: ExactStorm(window_size=128, max_radius=2.5),
                threshold=50.0,
            ).fit_score(ens_data),
            repeats=args.repeats,
        )
    with use_backend("rust"):
        te_rs = _bench(lambda: make_ens().fit_score(ens_data), repeats=args.repeats)
        td_rs = _bench(
            lambda: DriftAdaptiveDetector(
                model_factory=lambda: ExactStorm(window_size=128, max_radius=2.5),
                threshold=50.0,
            ).fit_score(ens_data),
            repeats=args.repeats,
        )
        ens_f32 = ens_data.astype(np.float32)
        tf32_loda = _bench(
            lambda: LODA(
                num_bins=12, num_random_cuts=50, window_size=128, random_state=7
            ).fit_score(ens_f32),
            repeats=args.repeats,
        )
        tf32_ss = _bench(lambda: StandardScaler().fit_transform(ens_f32), repeats=args.repeats)

    print(
        f"{'ModelEnsemble[LODA & xStream & RRCF]':<46} | batch {te_py / te_rs:>6.2f}x ({n_ens / te_rs:>9.0f}/s)"
    )
    print(
        f"{'DriftAdaptiveDetector[ExactStorm]':<46} | batch {td_py / td_rs:>6.2f}x ({n_ens / td_rs:>9.0f}/s)"
    )
    print(
        f"{'float32 throughput (LODA / StandardScaler)':<46} | {n_ens / tf32_loda:>8.0f}/s | {n_ens / tf32_ss:>9.0f}/s"
    )

    y_bin = np.array([0, 1] * (len(ens_data) // 2), dtype=np.int64)
    y_sc = streams["cal_fast"][: len(y_bin)]
    with use_backend("python"):
        tm1_py = _bench(
            lambda: TimeDecayedAUROCMetric(0.99).update_batch(y_bin, y_sc).get(),
            repeats=args.repeats,
        )
        tm2_py = _bench(
            lambda: WindowedMetric(AUROCMetric, window_size=100).update_batch(y_bin, y_sc).get(),
            repeats=args.repeats,
        )
    with use_backend("rust"):
        tm1_rs = _bench(
            lambda: TimeDecayedAUROCMetric(0.99).update_batch(y_bin, y_sc).get(),
            repeats=args.repeats,
        )
        tm2_rs = _bench(
            lambda: WindowedMetric(AUROCMetric, window_size=100).update_batch(y_bin, y_sc).get(),
            repeats=args.repeats,
        )
    print(
        f"{'TimeDecayedAUROCMetric':<46} | batch {tm1_py / tm1_rs:>6.2f}x ({len(y_bin) / tm1_rs:>9.0f}/s)"
    )
    print(
        f"{'WindowedMetric[AUROCMetric]':<46} | batch {tm2_py / tm2_rs:>6.2f}x ({len(y_bin) / tm2_rs:>9.0f}/s)"
    )

    print(
        f"\nMedian partial speedup: {statistics.median(partial_speedups):.2f}x | "
        f"Median batch speedup: {statistics.median(batch_speedups):.2f}x"
    )


if __name__ == "__main__":
    main()
