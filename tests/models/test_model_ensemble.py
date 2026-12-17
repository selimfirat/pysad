from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import ArrayLike

from pysad.core import BaseScoreEnsembler
from pysad.evaluation import AUROCMetric, evaluate_stream
from pysad.models import LODA, ModelEnsemble, RandomModel, StreamPipeline, xStream
from pysad.transform.ensemble import MaximumScoreEnsembler
from pysad.transform.postprocessing import ZScorePostprocessor
from pysad.transform.preprocessing import ShingleTransformer
from pysad.transform.probability_calibration import ConformalProbabilityCalibrator
from pysad.utils import fix_seed


class _RunningSumEnsembler(BaseScoreEnsembler):
    """Stateful test ensembler that weights detectors by their cumulative score sums."""

    def __init__(self) -> None:
        self.totals: np.ndarray | None = None

    def fit_partial(self, scores: ArrayLike) -> _RunningSumEnsembler:
        row = np.asarray(scores, dtype=np.float64)
        if self.totals is None:
            self.totals = np.abs(row).copy() + 1.0
        else:
            self.totals += np.abs(row)
        return self

    def transform_partial(self, scores: ArrayLike) -> float:
        row = np.asarray(scores, dtype=np.float64)
        if self.totals is None:
            return float(row.mean())
        return float((row @ self.totals) / self.totals.sum())


def test_ampersand_operator_flattens_default_ensembles_and_matches_manual_loop() -> None:
    X = np.random.RandomState(42).rand(120, 4)

    def make_submodels():
        return [
            LODA(random_state=0) | ZScorePostprocessor(window_size=25),
            xStream(random_state=1, window_size=25) | ZScorePostprocessor(window_size=25),
            LODA(random_state=2) | ZScorePostprocessor(window_size=25),
        ]

    m1, m2, m3 = make_submodels()
    ens = m1 & m2 & m3
    assert isinstance(ens, ModelEnsemble)
    assert ens.models == (m1, m2, m3)

    # Manual loop must match both partial and batch fit_score bit-for-bit.
    ref_models = make_submodels()
    expected = np.array(
        [np.mean([m.fit_score_partial(x) for m in ref_models]) for x in X], dtype=np.float64
    )

    a, b, c = make_submodels()
    ens_stream = a & b & c
    streamed = np.array([ens_stream.fit_score_partial(x) for x in X])
    np.testing.assert_array_equal(streamed, expected)
    np.testing.assert_array_equal(ens.fit_score(X), expected)

    # Non-default ensembler is preserved rather than flattened when combined with &.
    custom = ModelEnsemble([m1, m2], ensembler=MaximumScoreEnsembler())
    nested = custom & m3
    assert nested.models == (custom, m3)


def test_model_ensemble_composes_with_pipe_and_evaluate_stream() -> None:
    rng = np.random.RandomState(7)
    X = rng.normal(size=(150, 3))
    y = np.zeros(150, dtype=np.int32)
    y[[60, 90, 120, 140]] = 1
    X[y == 1] += 6.0

    pipeline = (
        ShingleTransformer(shingle_size=2)
        | (
            (LODA(random_state=0) | ZScorePostprocessor(window_size=30))
            & (xStream(random_state=1, window_size=30) | ZScorePostprocessor(window_size=30))
        )
        | ConformalProbabilityCalibrator(window_size=40)
    )
    assert isinstance(pipeline, StreamPipeline)
    results = evaluate_stream(pipeline, X, y, {"AUROC": AUROCMetric()})
    assert results["AUROC"] > 0.7


def test_model_ensemble_stateful_ensembler_and_global_rng_batch_parity() -> None:
    X = np.random.RandomState(11).rand(50, 3)

    # Stateful custom BaseScoreEnsembler agrees between partial and batch fit/score/fit_score.
    def make_stateful() -> ModelEnsemble:
        return ModelEnsemble(
            [LODA(random_state=0), xStream(random_state=1, window_size=15)],
            ensembler=_RunningSumEnsembler(),
        )

    e_batch = make_stateful()
    e_stream = make_stateful()
    np.testing.assert_allclose(
        e_batch.fit_score(X),
        [e_stream.fit_score_partial(x) for x in X],
    )

    f_batch = make_stateful().fit(X[:30])
    f_stream = make_stateful()
    for x in X[:30]:
        f_stream.fit_partial(x)
    np.testing.assert_allclose(
        f_batch.score(X[30:]),
        [f_stream.score_partial(x) for x in X[30:]],
    )

    # Multiple unseeded components sharing global RNG fall back cleanly so batch == partial.
    fix_seed(19)
    unseeded_a = RandomModel() & RandomModel()
    fix_seed(23)
    s_batch = unseeded_a.fit_score(X[:15])

    fix_seed(19)
    unseeded_b = RandomModel() & RandomModel()
    fix_seed(23)
    s_stream = np.array([unseeded_b.fit_score_partial(x) for x in X[:15]])
    np.testing.assert_array_equal(s_batch, s_stream)

    with pytest.raises(ValueError, match="at least one model"):
        ModelEnsemble([])


def test_model_ensemble_empty_batch_leaves_ensemble_unchanged():
    import numpy as np

    from pysad.models import LODA, ModelEnsemble

    X = np.empty((0, 3), dtype=np.float64)
    y = np.empty(0, dtype=np.int32)

    ens = ModelEnsemble([LODA(random_state=0), LODA(random_state=1)])
    assert ens.fit(X, y) is ens
    assert ens.score(X).shape == (0,)
    assert ens.score(X).dtype == np.float64
    assert ens.fit_score(X, y).shape == (0,)
    assert ens.fit_score(X, y).dtype == np.float64


def test_model_ensemble_fit_and_fit_score_reject_length_mismatch_without_mutation():
    import numpy as np

    from pysad.models import LODA, ModelEnsemble

    X = np.random.RandomState(0).rand(10, 3)
    ens = ModelEnsemble([LODA(random_state=0)])
    ref = ModelEnsemble([LODA(random_state=0)])

    with pytest.raises(ValueError, match="same length"):
        ens.fit(X, np.zeros(5, dtype=np.int32))
    with pytest.raises(ValueError, match="same length"):
        ens.fit_score(X, np.zeros(5, dtype=np.int32))

    np.testing.assert_allclose(ens.score(X), ref.score(X))


def test_model_ensemble_global_rng_fallback_parity_for_nested_unseeded_models():
    import numpy as np

    from pysad.models import LODA, ModelEnsemble
    from pysad.utils import fix_seed

    X = np.random.RandomState(5).rand(40, 3)

    def make_ens() -> ModelEnsemble:
        return ModelEnsemble([ModelEnsemble([LODA(), LODA()]), LODA()])

    # A nested ensemble of unseeded models draws from NumPy's global RNG, so
    # batching is disabled and fit/score fall back to the partial-instance loop.
    fix_seed(11)
    e_batch = make_ens().fit(X[:20])
    fix_seed(11)
    e_stream = make_ens()
    for x in X[:20]:
        e_stream.fit_partial(x)
    np.testing.assert_allclose(
        e_batch.score(X[20:]),
        [e_stream.score_partial(x) for x in X[20:]],
    )


def test_model_ensemble_model_storing_global_rng_fits_in_batch():
    import numpy as np

    from pysad.models import ModelEnsemble
    from pysad.models.robust_random_cut_forest import RobustRandomCutForest as RRCF

    X = np.random.RandomState(0).rand(20, 3)
    y = np.zeros(20, dtype=np.int32)
    # RRCF(random_state=None) stores NumPy's global RandomState directly, so
    # _uses_global_rng is True; a single such model keeps batching on and the
    # stateless default ensembler fits each model on the whole batch.
    ens = ModelEnsemble([RRCF(random_state=None)])
    assert ens.fit(X, y) is ens
    scores = ens.score(X)
    assert scores.shape == (20,) and scores.dtype == np.float64 and np.isfinite(scores).all()


def test_model_ensemble_nested_fit_score_fallback_matches_partial_loop():
    import numpy as np

    from pysad.models import LODA, ModelEnsemble
    from pysad.utils import fix_seed

    X = np.random.RandomState(4).rand(30, 3)

    # A nested ensemble of unseeded models draws NumPy's global RNG, so batching
    # is disabled and fit/score/fit_score fall back to the partial-instance loop.
    # Batch results must match the prequential partial loop bit for bit. Reseed
    # before the stream computation so both start from the same RNG state.
    fix_seed(8)
    batch_ens = ModelEnsemble([ModelEnsemble([LODA(), LODA()]), LODA()])
    batch_scores = batch_ens.fit_score(X[:15])
    fix_seed(8)
    stream_ens = ModelEnsemble([ModelEnsemble([LODA(), LODA()]), LODA()])
    stream_scores = [stream_ens.fit_score_partial(x) for x in X[:15]]
    np.testing.assert_array_equal(batch_scores, stream_scores)

    fix_seed(8)
    batch_ens = ModelEnsemble([ModelEnsemble([LODA(), LODA()]), LODA()])
    batch_ens.fit(X[:15])  # advance state to match the stream ensemble below
    fix_seed(8)
    stream_ens = ModelEnsemble([ModelEnsemble([LODA(), LODA()]), LODA()])
    for x in X[:15]:
        stream_ens.fit_partial(x)
    np.testing.assert_array_equal(
        batch_ens.score(X[15:]),
        [stream_ens.score_partial(x) for x in X[15:]],
    )


def test_model_ensemble_fused_combiners_and_weighted_average_validation() -> None:
    from pysad.transform.ensemble import (
        AverageScoreEnsembler,
        MaximumScoreEnsembler,
        MedianScoreEnsembler,
    )

    X = np.random.RandomState(13).rand(30, 3)

    for ensembler_cls, combine_fn in (
        (MaximumScoreEnsembler, lambda m: m.max(axis=1)),
        (MedianScoreEnsembler, lambda m: np.median(m, axis=1)),
    ):
        ens_fit = ModelEnsemble(
            [LODA(random_state=0), LODA(random_state=1)], ensembler=ensembler_cls()
        )
        m0_ref, m1_ref = LODA(random_state=0), LODA(random_state=1)
        expected_fit_score = combine_fn(np.column_stack([m0_ref.fit_score(X), m1_ref.fit_score(X)]))
        np.testing.assert_allclose(ens_fit.fit_score(X), expected_fit_score)
        expected_score = combine_fn(np.column_stack([m0_ref.score(X), m1_ref.score(X)]))
        np.testing.assert_allclose(ens_fit.score(X), expected_score)

    weights = np.array([0.25, 0.75], dtype=np.float64)
    w_ens = ModelEnsemble(
        [LODA(random_state=0), LODA(random_state=1)],
        ensembler=AverageScoreEnsembler(estimator_weights=weights),
    )
    m0_w, m1_w = LODA(random_state=0), LODA(random_state=1)
    expected_w = 0.25 * m0_w.fit_score(X) + 0.75 * m1_w.fit_score(X)
    np.testing.assert_allclose(w_ens.fit_score(X), expected_w)
    np.testing.assert_allclose(w_ens.score(X), 0.25 * m0_w.score(X) + 0.75 * m1_w.score(X))

    for bad_weights in (
        np.array([0.5, 0.3, 0.2]),
        np.array([1.0, np.nan]),
        np.array([0.0, 0.0]),
    ):
        bad_ens = ModelEnsemble(
            [LODA(random_state=0), LODA(random_state=1)],
            ensembler=AverageScoreEnsembler(estimator_weights=bad_weights),
        )
        with pytest.raises(ValueError):
            bad_ens.score(X[:5])
        with pytest.raises(ValueError):
            bad_ens.fit_score(X[:5])
