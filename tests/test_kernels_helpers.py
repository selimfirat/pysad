"""Pure-Python unit tests for _kernels helpers, BaseModel edge paths, and parallel runner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pysad import _kernels
from pysad.core.base_model import BaseModel, _has_nan, _to_int_decision
from pysad.models import PEWMA, ExactStorm
from pysad.utils import run_multi_stream_fit_score


class _DecisionDummyModel(BaseModel):
    _output_kind = "decision"

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def fit_partial(self, X: np.ndarray, y: int | None = None) -> _DecisionDummyModel:
        self.seen.append(np.asarray(X, dtype=np.float64))
        return self

    def score_partial(self, X: np.ndarray) -> float:
        return float(np.asarray(X, dtype=np.float64).sum())


class _SubArray(np.ndarray):
    pass


def test_kernels_helper_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _kernels._load_kernel(None, "anything") is None

    # prepare_batch_2d branches
    assert _kernels.prepare_batch_2d(None, np.zeros((4, 2))) is None
    with _kernels.use_backend("python"):
        assert _kernels.prepare_batch_2d(object(), np.zeros((4, 2))) is not None
    with _kernels.use_backend("verify"):
        assert _kernels.prepare_batch_2d(object(), np.zeros((4, 2))) is None
    with _kernels.use_backend("auto"):
        engine_sentinel = object()
        assert _kernels.prepare_batch_2d(engine_sentinel, np.zeros(4)) is None
        assert _kernels.prepare_batch_2d(engine_sentinel, np.array([["a", "b"]])) is None
        assert _kernels.prepare_batch_2d(engine_sentinel, np.zeros((4, 2)), expected_cols=3) is None
        assert (
            _kernels.prepare_batch_2d(
                engine_sentinel, np.array([[1.0, np.inf]]), require_finite=True
            )
            is None
        )
        assert (
            _kernels.prepare_batch_2d(
                engine_sentinel, np.array([[1.0, np.nan]]), require_finite=False
            )
            is None
        )
        with pytest.raises(ValueError, match="same length"):
            _kernels.prepare_batch_2d(engine_sentinel, np.zeros((3, 2)), np.zeros(2))
        ok = np.zeros((3, 2), dtype=np.float64)
        assert _kernels.prepare_batch_2d(engine_sentinel, ok, expected_cols=2) is ok

    # as_1d_f64 zero-copy and fallback
    c1 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert _kernels.as_1d_f64(c1) is c1
    converted = _kernels.as_1d_f64([1, 2, 3])
    assert converted.dtype == np.float64 and converted.shape == (3,)

    # set_backend error when _mod is None
    prev_backend = _kernels.get_backend()
    try:
        with pytest.raises(ValueError, match="backend must be"):
            _kernels.set_backend("invalid")
        with monkeypatch.context() as m:
            m.setattr(_kernels, "_mod", None)
            with pytest.raises(RuntimeError, match="pysad_kernels is not installed"):
                _kernels.set_backend("rust")
            m.setattr(_kernels, "_BACKEND", "rust")
            with pytest.raises(RuntimeError, match="native engine is unavailable"):
                _kernels.should_use_rust(None, None)
    finally:
        _kernels.set_backend(prev_backend)

    assert _kernels.should_use_rust(False, object) is False

    # seed_from_random_state and sync_rust_rng
    s_none = _kernels.seed_from_random_state(None)
    assert isinstance(s_none, int)
    assert _kernels.seed_from_random_state(42) == 42
    assert _kernels.seed_from_random_state(np.int64(7)) == 7
    assert _kernels.seed_from_random_state(np.random.RandomState(3)) == np.random.RandomState(
        3
    ).randint(0, 0x7FFF_FFFF)
    assert isinstance(_kernels.seed_from_random_state("fallback"), int)

    captured: list[tuple[Any, ...]] = []

    class _FakeEngine:
        def set_mt_state(self, *args: Any) -> None:
            captured.append(args)

    class _Model:
        _rng_synced = False

    m_obj = _Model()
    _kernels.sync_rust_rng(m_obj, _FakeEngine())
    assert len(captured) == 1
    assert m_obj._rng_synced is True


def test_base_model_nan_decision_and_iterable_branches() -> None:
    assert _has_nan(float("nan")) is True
    assert _has_nan(1.25) is False
    assert _has_nan(7) is False
    assert _has_nan(np.array([1, 2], dtype=np.int64)) is False
    assert _has_nan(np.array([np.nan], dtype=np.float64)) is True

    sub_int = np.array([1, 2], dtype=np.int64).view(_SubArray)
    sub_one_nan = np.array([np.nan], dtype=np.float64).view(_SubArray)
    sub_multi = np.array([1.0, np.nan], dtype=np.float64).view(_SubArray)
    assert _has_nan(sub_int) is False
    assert _has_nan(sub_one_nan) is True
    assert _has_nan(sub_multi) is True

    assert _to_int_decision(True) == 1
    assert _to_int_decision(np.int64(0)) == 0
    with pytest.raises(ValueError, match="binary decision"):
        _to_int_decision(np.int64(2))
    with pytest.raises(ValueError, match="single decision"):
        _to_int_decision(np.array([0, 1]))
    with pytest.raises(ValueError, match="binary decision"):
        _to_int_decision(np.array([5]))

    model = _DecisionDummyModel()
    with pytest.raises(ValueError, match="same length"):
        model.fit(np.zeros((3, 2)), np.zeros(2, dtype=np.int64))
    with pytest.raises(ValueError, match="same length"):
        model.fit_predict(np.zeros((3, 2)), np.zeros(2, dtype=np.int64))

    # Non-array iterable fallback for fit, predict, fit_predict
    model.fit([[0.0, 0.0], [1.0, 2.0]])
    preds = model.predict([[0.0, 0.0], [1.0, 2.0]])
    assert preds.tolist() == [0, 1]
    fit_preds = model.fit_predict([[0.0, 0.0], [1.0, 2.0]])
    assert fit_preds.tolist() == [0, 1]


def test_run_multi_stream_fit_score_fallbacks() -> None:
    assert run_multi_stream_fit_score([], []) == []
    with pytest.raises(ValueError, match="must match streams length"):
        run_multi_stream_fit_score([PEWMA()], [])

    s1 = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)
    with _kernels.use_backend("python"):
        out_py = run_multi_stream_fit_score([PEWMA()], [s1])
        assert len(out_py) == 1 and out_py[0].shape == (3,)

    # Non-finite input and pure-Python model force Python fallback even outside python mode.
    s_nonfinite = np.array([[0.0, 0.0], [np.inf, 1.0]], dtype=np.float64)
    out_dummy = run_multi_stream_fit_score(
        [_DecisionDummyModel()],
        [np.array([[1.0, 2.0], [3.0, 4.0]])],
    )
    assert out_dummy[0].shape == (2,)
    out_inf = run_multi_stream_fit_score([ExactStorm(window_size=5, max_radius=1.0)], [s_nonfinite])
    assert out_inf[0].shape == (2,)


def test_fusable_detector_engines_match_kernels_registry() -> None:
    from pysad.models.stream_pipeline import _FUSABLE_DET_ENGINES

    non_detector_engines = {
        "ConformalEngine",
        "DrainEngine",
        "OneShotStlEngine",
        "MinMaxScalerEngine",
        "InstanceStandardScalerEngine",
        "InstanceUnitNormScalerEngine",
        "ShingleTransformerEngine",
        "SeasonalTrendDecomposerEngine",
        "StreamhashProjectorEngine",
        "AveragePostprocessorEngine",
        "MaxPostprocessorEngine",
        "ZScorePostprocessorEngine",
        "MedianPostprocessorEngine",
        "ThresholdFilterEngine",
        "QuantileFilterEngine",
        "NonparametricDynamicThresholdEngine",
        "GaussianTailCalibratorEngine",
        "AnomalyLikelihoodCalibratorEngine",
        "SpotCalibratorEngine",
        "ConformalTsfmCalibratorEngine",
        "StandardScalerEngine",
        "AdwinEngine",
        "DdmEngine",
        "EddmEngine",
        "PageHinkleyEngine",
        "TimeDecayedAurocEngine",
        "WindowedAurocEngine",
    }
    expected_names = {
        attr
        for attr in vars(_kernels)
        if attr.endswith("Engine") and attr not in non_detector_engines
    }
    assert set(_kernels._DETECTOR_ENGINE_NAMES) == expected_names
    assert _FUSABLE_DET_ENGINES == _kernels.DETECTOR_ENGINES
