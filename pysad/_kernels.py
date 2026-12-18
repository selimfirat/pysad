"""Load optional PyO3 kernels for streaming detectors."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    import numpy as np
    from numpy.typing import NDArray

    HalfSpaceTreesPathFn = Callable[
        [NDArray[np.float64], NDArray[np.uint16], NDArray[np.float64], int],
        NDArray[np.int64],
    ]
    RRCFRouteToLeafFn = Callable[
        [
            NDArray[np.float64],
            NDArray[np.int32],
            NDArray[np.int32],
            NDArray[np.float64],
            NDArray[np.int32],
            NDArray[np.int32],
        ],
        NDArray[np.int32],
    ]
    RRCFCodispSumFn = Callable[
        [
            NDArray[np.int32],
            NDArray[np.int32],
            NDArray[np.int32],
            NDArray[np.int32],
            NDArray[np.int32],
        ],
        float,
    ]
    LODADensitiesFn = Callable[
        [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int],
        NDArray[np.float64],
    ]
    StreamKMLloydFn = Callable[
        [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int],
        NDArray[np.float64],
    ]


def _load_module() -> ModuleType | None:
    try:
        return importlib.import_module("pysad_kernels")
    except ImportError:  # pragma: no cover - optional native extension
        return None


def _load_kernel(module: ModuleType | None, name: str) -> Any:
    if module is None:
        return None
    return getattr(module, name, None)


_mod = _load_module()

half_space_trees_path = cast(
    "HalfSpaceTreesPathFn | None",
    _load_kernel(_mod, "half_space_trees_path"),
)
rrcf_route_to_leaf = cast(
    "RRCFRouteToLeafFn | None",
    _load_kernel(_mod, "rrcf_route_to_leaf"),
)
rrcf_codisp_sum = cast(
    "RRCFCodispSumFn | None",
    _load_kernel(_mod, "rrcf_codisp_sum"),
)
loda_neg_log_densities = cast(
    "LODADensitiesFn | None",
    _load_kernel(_mod, "loda_neg_log_densities"),
)
streamkm_lloyd = cast(
    "StreamKMLloydFn | None",
    _load_kernel(_mod, "streamkm_lloyd"),
)

_ORIG_HALF_SPACE_TREES_PATH = half_space_trees_path
_ORIG_RRCF_ROUTE_TO_LEAF = rrcf_route_to_leaf
_ORIG_RRCF_CODISP_SUM = rrcf_codisp_sum
_ORIG_LODA_NEG_LOG_DENSITIES = loda_neg_log_densities
_ORIG_STREAMKM_LLOYD = streamkm_lloyd

# Stateful Rust engine classes (version 0.2.0+)
_DETECTOR_ENGINE_NAMES: tuple[str, ...] = (
    "LodaEngine",
    "HalfSpaceTreesEngine",
    "RrcfEngine",
    "StreamKmPlusPlusEngine",
    "ExactStormEngine",
    "PewmaEngine",
    "MadEngine",
    "SadEngine",
    "KnnCadEngine",
    "RsHashEngine",
    "XStreamEngine",
    "OnlineIsolationForestEngine",
    "DampEngine",
    "SandEngine",
    "ExposeEngine",
    "SdoStreamEngine",
    "LoopEngine",
    "TedaEngine",
    "MStreamEngine",
    "IncrementalLofEngine",
    "OnlineOcsvmEngine",
    "MidasEngine",
    "FluxEvEngine",
    "DenStreamEngine",
    "KitNetEngine",
    "AbsadEngine",
    "DilofEngine",
    "MilofEngine",
    "ThreshLeapEngine",
    "NetsEngine",
    "McodEngine",
    "CpodEngine",
    "KelosEngine",
    "StareEngine",
    "AnyOutEngine",
    "ApproxStormEngine",
    "D3Engine",
    "OnlineKMeansEngine",
    "StreamingRhfEngine",
    "RsForestEngine",
    "MemStreamEngine",
    "SmartSifterEngine",
    "SeasonalEsdEngine",
    "HtmEngine",
    "InqmadEngine",
    "FeedbackHstEngine",
    "GngaEngine",
    "IdksEngine",
    "MatrixProfileEngine",
    "PcbIsolationForestEngine",
    "OesnnUadEngine",
    "SedanSpotEngine",
    "ChangeFinderEngine",
    "StreamingAutoregressiveEngine",
    "SpectralResidualEngine",
    "LocalPolynomialEngine",
    "AdemsEngine",
    "FrahstEngine",
    "RelativeEntropyEngine",
    "HoltWintersEngine",
    "CostSensitiveStreamEngine",
    "ZeroShotEmbeddingEngine",
)
LodaEngine = _load_kernel(_mod, "LodaEngine")
HalfSpaceTreesEngine = _load_kernel(_mod, "HalfSpaceTreesEngine")
RrcfEngine = _load_kernel(_mod, "RrcfEngine")
StreamKmPlusPlusEngine = _load_kernel(_mod, "StreamKmPlusPlusEngine")
ExactStormEngine = _load_kernel(_mod, "ExactStormEngine")
PewmaEngine = _load_kernel(_mod, "PewmaEngine")
MadEngine = _load_kernel(_mod, "MadEngine")
SadEngine = _load_kernel(_mod, "SadEngine")
KnnCadEngine = _load_kernel(_mod, "KnnCadEngine")
RsHashEngine = _load_kernel(_mod, "RsHashEngine")
XStreamEngine = _load_kernel(_mod, "XStreamEngine")
OnlineIsolationForestEngine = _load_kernel(_mod, "OnlineIsolationForestEngine")
DampEngine = _load_kernel(_mod, "DampEngine")
SandEngine = _load_kernel(_mod, "SandEngine")
ExposeEngine = _load_kernel(_mod, "ExposeEngine")
SdoStreamEngine = _load_kernel(_mod, "SdoStreamEngine")
LoopEngine = _load_kernel(_mod, "LoopEngine")
TedaEngine = _load_kernel(_mod, "TedaEngine")
MStreamEngine = _load_kernel(_mod, "MStreamEngine")
IncrementalLofEngine = _load_kernel(_mod, "IncrementalLofEngine")
OnlineOcsvmEngine = _load_kernel(_mod, "OnlineOcsvmEngine")
MidasEngine = _load_kernel(_mod, "MidasEngine")
FluxEvEngine = _load_kernel(_mod, "FluxEvEngine")
DenStreamEngine = _load_kernel(_mod, "DenStreamEngine")
KitNetEngine = _load_kernel(_mod, "KitNetEngine")
AbsadEngine = _load_kernel(_mod, "AbsadEngine")
DilofEngine = _load_kernel(_mod, "DilofEngine")
MilofEngine = _load_kernel(_mod, "MilofEngine")
ThreshLeapEngine = _load_kernel(_mod, "ThreshLeapEngine")
NetsEngine = _load_kernel(_mod, "NetsEngine")
McodEngine = _load_kernel(_mod, "McodEngine")
CpodEngine = _load_kernel(_mod, "CpodEngine")
KelosEngine = _load_kernel(_mod, "KelosEngine")
StareEngine = _load_kernel(_mod, "StareEngine")
AnyOutEngine = _load_kernel(_mod, "AnyOutEngine")
ApproxStormEngine = _load_kernel(_mod, "ApproxStormEngine")
D3Engine = _load_kernel(_mod, "D3Engine")
OnlineKMeansEngine = _load_kernel(_mod, "OnlineKMeansEngine")
StreamingRhfEngine = _load_kernel(_mod, "StreamingRhfEngine")
RsForestEngine = _load_kernel(_mod, "RsForestEngine")
MemStreamEngine = _load_kernel(_mod, "MemStreamEngine")
SmartSifterEngine = _load_kernel(_mod, "SmartSifterEngine")
SeasonalEsdEngine = _load_kernel(_mod, "SeasonalEsdEngine")
HtmEngine = _load_kernel(_mod, "HtmEngine")
InqmadEngine = _load_kernel(_mod, "InqmadEngine")
FeedbackHstEngine = _load_kernel(_mod, "FeedbackHstEngine")
GngaEngine = _load_kernel(_mod, "GngaEngine")
IdksEngine = _load_kernel(_mod, "IdksEngine")
MatrixProfileEngine = _load_kernel(_mod, "MatrixProfileEngine")
PcbIsolationForestEngine = _load_kernel(_mod, "PcbIsolationForestEngine")
OesnnUadEngine = _load_kernel(_mod, "OesnnUadEngine")
SedanSpotEngine = _load_kernel(_mod, "SedanSpotEngine")
ChangeFinderEngine = _load_kernel(_mod, "ChangeFinderEngine")
StreamingAutoregressiveEngine = _load_kernel(_mod, "StreamingAutoregressiveEngine")
SpectralResidualEngine = _load_kernel(_mod, "SpectralResidualEngine")
LocalPolynomialEngine = _load_kernel(_mod, "LocalPolynomialEngine")
AdemsEngine = _load_kernel(_mod, "AdemsEngine")
FrahstEngine = _load_kernel(_mod, "FrahstEngine")
RelativeEntropyEngine = _load_kernel(_mod, "RelativeEntropyEngine")
HoltWintersEngine = _load_kernel(_mod, "HoltWintersEngine")
CostSensitiveStreamEngine = _load_kernel(_mod, "CostSensitiveStreamEngine")
ZeroShotEmbeddingEngine = _load_kernel(_mod, "ZeroShotEmbeddingEngine")
DETECTOR_ENGINES: tuple[Any, ...] = tuple(
    cls for name in _DETECTOR_ENGINE_NAMES if (cls := globals().get(name)) is not None
)
ConformalEngine = _load_kernel(_mod, "ConformalEngine")
GaussianTailCalibratorEngine = _load_kernel(_mod, "GaussianTailCalibratorEngine")
AnomalyLikelihoodCalibratorEngine = _load_kernel(_mod, "AnomalyLikelihoodCalibratorEngine")
SpotCalibratorEngine = _load_kernel(_mod, "SpotCalibratorEngine")
ConformalTsfmCalibratorEngine = _load_kernel(_mod, "ConformalTsfmCalibratorEngine")
DrainEngine = _load_kernel(_mod, "DrainEngine")
OneShotStlEngine = _load_kernel(_mod, "OneShotStlEngine")
AveragePostprocessorEngine = _load_kernel(_mod, "AveragePostprocessorEngine")
MaxPostprocessorEngine = _load_kernel(_mod, "MaxPostprocessorEngine")
MedianPostprocessorEngine = _load_kernel(_mod, "MedianPostprocessorEngine")
ThresholdFilterEngine = _load_kernel(_mod, "ThresholdFilterEngine")
QuantileFilterEngine = _load_kernel(_mod, "QuantileFilterEngine")
NonparametricDynamicThresholdEngine = _load_kernel(_mod, "NonparametricDynamicThresholdEngine")
ZScorePostprocessorEngine = _load_kernel(_mod, "ZScorePostprocessorEngine")
StandardScalerEngine = _load_kernel(_mod, "StandardScalerEngine")
MinMaxScalerEngine = _load_kernel(_mod, "MinMaxScalerEngine")
InstanceStandardScalerEngine = _load_kernel(_mod, "InstanceStandardScalerEngine")
InstanceUnitNormScalerEngine = _load_kernel(_mod, "InstanceUnitNormScalerEngine")
ShingleTransformerEngine = _load_kernel(_mod, "ShingleTransformerEngine")
SeasonalTrendDecomposerEngine = _load_kernel(_mod, "SeasonalTrendDecomposerEngine")
StreamhashProjectorEngine = _load_kernel(_mod, "StreamhashProjectorEngine")
AdwinEngine = _load_kernel(_mod, "AdwinEngine")
DdmEngine = _load_kernel(_mod, "DdmEngine")
EddmEngine = _load_kernel(_mod, "EddmEngine")
PageHinkleyEngine = _load_kernel(_mod, "PageHinkleyEngine")
TimeDecayedAurocEngine = _load_kernel(_mod, "TimeDecayedAurocEngine")
WindowedAurocEngine = _load_kernel(_mod, "WindowedAurocEngine")

fused_pipeline_fit_score = _load_kernel(_mod, "fused_pipeline_fit_score")
fused_pipeline_score = _load_kernel(_mod, "fused_pipeline_score")
run_multi_stream_fit_score = _load_kernel(_mod, "run_multi_stream_fit_score")
fused_ensemble_fit_score_batch = _load_kernel(_mod, "fused_ensemble_fit_score_batch")
fused_ensemble_score_batch = _load_kernel(_mod, "fused_ensemble_score_batch")
fused_drift_adaptive_run_segment = _load_kernel(_mod, "fused_drift_adaptive_run_segment")

import contextlib as _contextlib  # noqa: E402
import os as _os  # noqa: E402
from collections.abc import Generator as _Generator  # noqa: E402

import numpy as _np  # noqa: E402

from pysad.core._arrow import maybe_arrow_to_numpy as _maybe_arrow_to_numpy  # noqa: E402

_F64_DTYPE = _np.dtype(_np.float64)
_VALID_BACKENDS = ("auto", "rust", "python", "verify")
_init_backend = _os.environ.get("PYSAD_BACKEND", "auto").strip().lower()
_BACKEND: str = _init_backend if _init_backend in _VALID_BACKENDS else "auto"
_verify_active: bool = _BACKEND == "verify"


def prepare_batch_2d(
    engine: Any,
    X: Any,
    y: Any = None,
    *,
    require_finite: bool = False,
    expected_cols: int | None = None,
) -> NDArray[Any] | None:
    """Return a validated 2-D numeric ndarray for Rust batch execution, or ``None`` for Python."""
    if engine is None or _verify_active:
        return None
    X = _maybe_arrow_to_numpy(X)
    if not (isinstance(X, _np.ndarray) and X.ndim == 2 and X.dtype.kind in "fiu"):
        return None
    if expected_cols is not None and X.shape[1] != expected_cols:
        return None
    if X.dtype.kind == "f":
        if require_finite:
            if not bool(_np.isfinite(X).all()):
                return None
        elif bool(_np.isnan(X).any()):
            return None
    if y is not None and len(X) != len(y):
        raise ValueError("X and y must have the same length.")
    return X


def get_backend() -> str:
    """Return the active execution backend mode (``'auto'``, ``'rust'``, ``'python'``, or ``'verify'``)."""
    return _BACKEND


def set_backend(mode: str) -> None:
    """Set the active execution backend mode across PySAD components."""
    global _BACKEND, _verify_active
    if mode not in _VALID_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {mode!r}.")
    if mode == "rust" and _mod is None:
        raise RuntimeError("Cannot select 'rust' backend because pysad_kernels is not installed.")
    _BACKEND = mode
    _verify_active = mode == "verify"


def as_1d_f64(x: Any) -> NDArray[np.float64]:
    """Return `x` zero-copy when already a 1-D C-contiguous float64 ndarray."""
    if type(x) is _np.ndarray and x.ndim == 1 and x.dtype == _F64_DTYPE and x.flags.c_contiguous:
        return x
    return _np.asarray(x, dtype=_np.float64).ravel()


@_contextlib.contextmanager
def use_backend(mode: str) -> _Generator[None, None, None]:
    """Context manager that temporarily switches the active PySAD backend."""
    prev = get_backend()
    set_backend(mode)
    try:
        yield
    finally:
        set_backend(prev)


def should_use_rust(use_rust: bool | None = None, engine_cls: Any = None) -> bool:
    """Decide whether a model or transform should execute with a Rust engine."""
    if use_rust is False:
        return False
    mode = _BACKEND
    if mode == "python":
        return False
    if mode == "rust":
        if engine_cls is None:
            raise RuntimeError("Rust backend requested, but the native engine is unavailable.")
        return True
    return engine_cls is not None


def is_verify_mode() -> bool:
    """Return True when dual Rust-vs-Python runtime verification is enabled."""
    return _BACKEND == "verify"


def seed_from_random_state(random_state: Any) -> int:
    """Derive a deterministic u32 seed from ``int``, ``RandomState``, or global NumPy RNG."""
    import numpy as _np

    if random_state is None:
        return int(_np.random.randint(0, 0x7FFF_FFFF))  # noqa: NPY002
    if isinstance(random_state, (int, _np.integer)):
        return int(random_state) & 0xFFFF_FFFF
    if isinstance(random_state, _np.random.RandomState):
        return int(random_state.randint(0, 0x7FFF_FFFF))
    return int(_np.random.randint(0, 0x7FFF_FFFF))  # noqa: NPY002


def mt_state_from_random_state(random_state: Any) -> tuple[list[int], int, int, float]:
    """Snapshot NumPy MT19937 ``(keys, pos, has_gauss, gauss)`` without advancing the RNG."""
    from sklearn.utils import check_random_state

    st = check_random_state(random_state).get_state()
    return [int(w) for w in st[1].tolist()], int(st[2]), int(st[3]), float(st[4])


def sync_rust_rng(model: Any, engine: Any) -> None:
    """Sync an uninitialized Rust engine's MT19937 state from NumPy once."""
    if getattr(model, "_rng_synced", True) is False:
        if engine is not None and hasattr(engine, "set_mt_state"):
            engine.set_mt_state(*mt_state_from_random_state(None))
        model._rng_synced = True
