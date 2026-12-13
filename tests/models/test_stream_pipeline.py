import pytest


def _stages():
    from pysad.models import LODA
    from pysad.transform.postprocessing import ZScorePostprocessor
    from pysad.transform.preprocessing import ShingleTransformer
    from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

    return {
        "model": LODA(random_state=0),
        "preprocessors": [ShingleTransformer(shingle_size=3)],
        "postprocessors": [
            ZScorePostprocessor(window_size=50),
            ConformalProbabilityCalibrator(window_size=50),
        ],
    }


def test_stream_pipeline_fit_predict_matches_partial_loop_for_decision_rule_postprocessor():
    import numpy as np

    from pysad.models import LODA, StreamPipeline
    from pysad.transform.postprocessing import NonparametricDynamicThresholdPostprocessor
    from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

    X = np.random.RandomState(0).rand(40, 3)
    X[-3:] += 6.0

    def make_pipe() -> StreamPipeline:
        return StreamPipeline(
            model=LODA(random_state=0),
            postprocessors=[
                ConformalProbabilityCalibrator(window_size=15),
                NonparametricDynamicThresholdPostprocessor(window_size=15),
            ],
        )

    # fit_predict over the whole batch must equal the prequential partial loop.
    p_batch = make_pipe()
    p_stream = make_pipe()
    batch_preds = p_batch.fit_predict(X)
    stream_preds = np.array([p_stream.fit_predict_partial(x) for x in X], dtype=np.int64)
    assert batch_preds.dtype == np.int64
    np.testing.assert_array_equal(batch_preds, stream_preds)

    # predict over the batch must equal the partial predict loop without mutating state.
    p_frozen = make_pipe().fit(X)
    batch_preds = p_frozen.predict(X)
    stream_preds = np.array([p_frozen.predict_partial(x) for x in X], dtype=np.int64)
    assert batch_preds.dtype == np.int64
    np.testing.assert_array_equal(batch_preds, stream_preds)


def test_stream_pipeline_decision_pipeline_without_postprocessors():
    import numpy as np

    from pysad.models import FRAHST
    from pysad.transform.preprocessing import InstanceStandardScaler

    X = np.random.RandomState(0).rand(30, 3)
    X[-3:] += 6.0

    p_batch = InstanceStandardScaler() | FRAHST(random_state=0)
    p_stream = InstanceStandardScaler() | FRAHST(random_state=0)
    assert p_batch.output_kind == "decision"
    assert not p_batch.postprocessors

    batch = p_batch.fit_predict(X)
    stream = np.array([p_stream.fit_predict_partial(x) for x in X], dtype=np.int64)
    assert batch.dtype == np.int64
    np.testing.assert_array_equal(batch, stream)

    p_frozen = (InstanceStandardScaler() | FRAHST(random_state=0)).fit(X)
    batch_pred = p_frozen.predict(X)
    stream_pred = np.array([p_frozen.predict_partial(x) for x in X], dtype=np.int64)
    assert batch_pred.dtype == np.int64
    np.testing.assert_array_equal(batch_pred, stream_pred)


def test_stream_pipeline_fit_predict_length_mismatch_raises_without_mutation():
    import numpy as np

    from pysad.models import FRAHST
    from pysad.transform.preprocessing import InstanceStandardScaler

    X = np.random.RandomState(0).rand(20, 3)
    pipe = InstanceStandardScaler() | FRAHST(random_state=0)
    ref = InstanceStandardScaler() | FRAHST(random_state=0)

    with pytest.raises(ValueError, match="same length"):
        pipe.fit_predict(X, np.zeros(5, dtype=np.int32))

    np.testing.assert_allclose(pipe.fit_score(X), ref.fit_score(X))


def test_stream_pipeline_pipe_operator_rejects_unsupported_operands():
    from pysad.models import LODA
    from pysad.transform.preprocessing import InstanceStandardScaler

    pipe = InstanceStandardScaler() | LODA(random_state=0)

    with pytest.raises(TypeError):
        pipe | 5
    with pytest.raises(TypeError):
        5 | pipe


def test_stream_pipeline_pipe_operator_composition_and_batch_parity():
    import numpy as np
    import pytest

    from pysad.models import LODA, StreamPipeline
    from pysad.transform.postprocessing import ThresholdFilter, ZScorePostprocessor
    from pysad.transform.preprocessing import InstanceStandardScaler, ShingleTransformer
    from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

    X = np.random.RandomState(7).rand(150, 3)

    t1 = InstanceStandardScaler()
    t2 = ShingleTransformer(shingle_size=3)
    m = LODA(random_state=0)
    p1 = ZScorePostprocessor(window_size=30)
    p2 = ConformalProbabilityCalibrator(window_size=30)

    # Left-to-right, parenthesized chains, and incremental composition flatten identically.
    pipe_flat = t1 | t2 | m | p1 | p2
    assert isinstance(pipe_flat, StreamPipeline)
    assert pipe_flat.model is m
    assert pipe_flat.preprocessors == (t1, t2)
    assert pipe_flat.postprocessors == (p1, p2)

    pipe_grouped = (t1 | t2) | m | (p1 | p2)
    assert pipe_grouped.preprocessors == (t1, t2)
    assert pipe_grouped.postprocessors == (p1, p2)

    pipe_prepend = t1 | (t2 | (m | p1) | p2)
    assert pipe_prepend.preprocessors == (t1, t2)
    assert pipe_prepend.postprocessors == (p1, p2)

    # Batch fit_score matches partial fit_score_partial bit-for-bit.
    def make_pipe():
        return (
            InstanceStandardScaler()
            | ShingleTransformer(shingle_size=3)
            | LODA(random_state=0)
            | ZScorePostprocessor(window_size=30)
            | ConformalProbabilityCalibrator(window_size=30)
        )

    p_batch = make_pipe()
    p_stream = make_pipe()
    streamed = np.array([p_stream.fit_score_partial(x) for x in X])
    np.testing.assert_array_equal(p_batch.fit_score(X), streamed)

    # Batch fit + score matches partial fit_partial + score_partial bit-for-bit.
    p_fit_batch = make_pipe().fit(X[:100])
    p_fit_stream = make_pipe()
    for x in X[:100]:
        p_fit_stream.fit_partial(x)
    np.testing.assert_array_equal(
        p_fit_batch.score(X[100:]),
        np.array([p_fit_stream.score_partial(x) for x in X[100:]]),
    )

    # Standalone _TransformerChain and _PostprocessorChain parity with partial loops.
    t_chain_b = InstanceStandardScaler() | ShingleTransformer(shingle_size=3)
    t_chain_s = InstanceStandardScaler() | ShingleTransformer(shingle_size=3)
    np.testing.assert_array_equal(
        t_chain_b.fit_transform(X),
        np.array([t_chain_s.fit_transform_partial(x) for x in X]),
    )
    np.testing.assert_array_equal(
        t_chain_b.transform(X[:20]),
        np.array([t_chain_s.transform_partial(x) for x in X[:20]]),
    )

    raw_scores = np.random.RandomState(9).rand(80)
    p_chain_b = ZScorePostprocessor(window_size=15) | ThresholdFilter(threshold=1.0)
    p_chain_s = ZScorePostprocessor(window_size=15) | ThresholdFilter(threshold=1.0)
    np.testing.assert_array_equal(
        p_chain_b.fit_transform(raw_scores),
        np.array([p_chain_s.fit_transform_partial(float(s)) for s in raw_scores]),
    )
    np.testing.assert_array_equal(
        p_chain_b.transform(raw_scores[:20]),
        np.array([p_chain_s.transform_partial(float(s)) for s in raw_scores[:20]]),
    )

    # Length mismatch in fit_score raises before mutating stages.
    fresh = make_pipe()
    with pytest.raises(ValueError, match="same length"):
        fresh.fit_score(X[:5], np.zeros(3, dtype=np.int32))
    np.testing.assert_array_equal(fresh.fit_score(X[:10]), make_pipe().fit_score(X[:10]))


def test_stream_pipeline_normalizes_stage_iterables_to_tuples():
    import numpy as np

    from pysad.models import LODA, StreamPipeline
    from pysad.transform.postprocessing import ZScorePostprocessor
    from pysad.transform.preprocessing import InstanceStandardScaler

    pipe = StreamPipeline(
        model=LODA(random_state=0),
        preprocessors=(s for s in [InstanceStandardScaler()]),
        postprocessors=(p for p in [ZScorePostprocessor(window_size=10)]),
    )
    assert isinstance(pipe.preprocessors, tuple)
    assert isinstance(pipe.postprocessors, tuple)
    X = np.random.RandomState(0).rand(10, 2)
    assert pipe.fit_score(X).shape == (10,)
    assert pipe.score(X).shape == (10,)


def _pipeline_chain_cases():
    import numpy as np

    from pysad.models import LODA, RelativeEntropy
    from pysad.transform.postprocessing import (
        ThresholdFilter,
        ZScorePostprocessor,
    )
    from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

    X = np.random.RandomState(0).rand(120, 3)

    def loda():
        return LODA(random_state=0)

    def rel_ent():
        return RelativeEntropy(min_val=0.0, max_val=1.0)

    def zscore():
        return ZScorePostprocessor(window_size=20)

    def calibrator():
        return ConformalProbabilityCalibrator(window_size=30)

    def threshold():
        return ThresholdFilter(threshold=0.5)

    return [
        pytest.param(loda, X, (zscore,), id="score"),
        pytest.param(loda, X, (calibrator,), id="probability"),
        pytest.param(loda, X, (threshold,), id="decision"),
        pytest.param(rel_ent, X[:, :1], (zscore,), id="decision-to-score"),
        pytest.param(loda, X, (zscore, calibrator), id="score-to-probability"),
        pytest.param(loda, X, (calibrator, zscore), id="probability-to-score"),
        pytest.param(loda, X, (calibrator, threshold), id="probability-to-decision"),
        pytest.param(loda, X, (zscore, threshold), id="score-to-decision"),
    ]


@pytest.mark.parametrize("model_factory,X,stage_factories", _pipeline_chain_cases())
def test_stream_pipeline_stage_chains_match_manual_loop(model_factory, X, stage_factories):
    _assert_pipeline_matches_manual_loop(model_factory, X, stage_factories)


def _assert_pipeline_matches_manual_loop(model_factory, X, stage_factories):
    import numpy as np

    from pysad.models import StreamPipeline

    def make_pipeline():
        return StreamPipeline(
            model=model_factory(),
            postprocessors=[factory() for factory in stage_factories],
        )

    model = model_factory()
    stages = [factory() for factory in stage_factories]
    stream_pipe = make_pipeline()
    expected = []
    streamed = []
    for x in X:
        score = model.fit_score_partial(x)
        for stage in stages:
            score = stage.fit_transform_partial(score)
        expected.append(score)
        actual = stream_pipe.fit_score_partial(x)
        assert isinstance(actual, float)
        streamed.append(actual)
        stream_pipe.score_partial(x)

    batch_pipe = make_pipeline()
    batch = batch_pipe.fit_score(X)
    assert batch_pipe.output_kind == stages[-1].output_kind
    assert batch.shape == (len(X),)
    assert batch.dtype == np.float64
    assert np.isfinite(batch).all()
    if batch_pipe.output_kind == "probability":
        assert ((batch >= 0.0) & (batch <= 1.0)).all()
    if batch_pipe.output_kind == "decision":
        assert np.isin(batch, [0.0, 1.0]).all()
    np.testing.assert_array_equal(batch, expected)
    np.testing.assert_array_equal(streamed, expected)

    fitted = make_pipeline()
    assert fitted.fit(X) is fitted
    partial_fitted = make_pipeline()
    for x in X:
        assert partial_fitted.fit_partial(x) is partial_fitted

    probes = X[::-1]
    expected_scores = []
    for x in probes:
        score = model.score_partial(x)
        for stage in stages:
            score = stage.transform_partial(score)
        expected_scores.append(score)
    for pipeline in (batch_pipe, stream_pipe, fitted, partial_fitted):
        np.testing.assert_array_equal(pipeline.score(probes), expected_scores)
        np.testing.assert_array_equal([pipeline.score_partial(x) for x in probes], expected_scores)
    continuation = stream_pipe.fit_score(X)
    for pipeline in (batch_pipe, fitted, partial_fitted):
        np.testing.assert_array_equal(pipeline.fit_score(X), continuation)


def test_stream_pipeline_init_raises_valueerror_when_probability_postprocessor_follows_decision_model():
    from pysad.models import FRAHST, StreamPipeline
    from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

    with pytest.raises(ValueError, match="binary decision output"):
        StreamPipeline(
            model=FRAHST(random_state=0),
            postprocessors=[ConformalProbabilityCalibrator(window_size=50)],
        )


def test_stream_pipeline_output_kind_falls_back_to_model_when_no_postprocessors():
    from pysad.models import FRAHST, LODA, StreamPipeline

    score_pipe = StreamPipeline(model=LODA(random_state=0))
    assert score_pipe.postprocessors == ()
    assert score_pipe.output_kind == "score"

    decision_pipe = StreamPipeline(model=FRAHST(random_state=0))
    assert decision_pipe.postprocessors == ()
    assert decision_pipe.output_kind == "decision"


def test_stream_pipeline_or_and_ror_return_notimplemented_for_incompatible_operands():
    from pysad.models import LODA
    from pysad.transform.preprocessing import InstanceStandardScaler

    pipe = InstanceStandardScaler() | LODA(random_state=0)

    assert pipe.__or__(5) is NotImplemented
    assert pipe.__ror__(5) is NotImplemented


def test_stream_pipeline_predict_paths_raise_typeerror_on_score_only_pipeline():
    import numpy as np

    from pysad.models import LODA, StreamPipeline

    pipe = StreamPipeline(model=LODA(random_state=0))
    X = np.random.RandomState(0).rand(10, 3)

    with pytest.raises(TypeError):
        pipe.predict_partial(X[0])
    with pytest.raises(TypeError):
        pipe.fit_predict_partial(X[0])
    with pytest.raises(TypeError):
        pipe.predict(X)
    with pytest.raises(TypeError):
        pipe.fit_predict(X)
