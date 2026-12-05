def test_iforest_asd_ignores_labels_without_warning():
    """IForestASD wraps PyOD's unsupervised IForest. Passing labels to fit_partial
    must not reach IForest.fit (which would emit PyOD's "y should not be presented
    in unsupervised learning" UserWarning) and must not change the resulting scores,
    since the model is documented as not needing y.
    """
    import warnings

    import numpy as np

    from pysad.models import IForestASD
    from pysad.utils import fix_seed

    def _scores(with_labels):
        fix_seed(61)
        rng = np.random.RandomState(61)
        X = rng.rand(40, 3)
        y = rng.randint(0, 2, 40)

        model = IForestASD(window_size=16, n_estimators=10)
        scores = []
        for xi, yi in zip(X, y, strict=True):
            scores.append(model.fit_score_partial(xi, yi if with_labels else None))

        return np.array(scores)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="y should not be presented", category=UserWarning)
        scores_with_labels = _scores(with_labels=True)

    scores_without_labels = _scores(with_labels=False)

    np.testing.assert_array_equal(scores_with_labels, scores_without_labels)

    fix_seed(61)
    rng = np.random.RandomState(61)
    X_batch = rng.rand(40, 3)
    y_batch = rng.randint(0, 2, 40)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="y should not be presented", category=UserWarning)
        batch_scores = IForestASD(window_size=16, n_estimators=10).fit_score(X_batch, y_batch)
    np.testing.assert_allclose(batch_scores, scores_with_labels, rtol=1e-12, atol=1e-12)


def test_reference_window(test_path):
    import os

    import numpy as np
    from pyod.models.iforest import IForest
    from sklearn.utils import shuffle

    from pysad.evaluation import AUROCMetric
    from pysad.integrations import ReferenceWindowModel
    from pysad.utils import ArrayStreamer, Data

    data = Data(os.path.join(test_path, "../../examples/data"))

    X_all, y_all = data.get_data("arrhythmia.mat")
    seed = 61
    X_all, y_all = shuffle(X_all, y_all, random_state=seed)

    model = ReferenceWindowModel(
        model_cls=IForest,
        window_size=240,
        sliding_size=30,
        initial_window_X=X_all[:100],
        n_estimators=20,
        random_state=seed,
    )

    iterator = ArrayStreamer(shuffle=False)

    auroc = AUROCMetric()

    for X, y in iterator.iter(X_all[100:], y_all[100:]):
        model.fit_partial(X)
        score = model.score_partial(X)
        assert isinstance(score, float)
        assert np.isfinite(score)

        auroc.update(y, score)

    assert auroc.get() > 0.7


def test_one_fit(test_path):
    import os

    import numpy as np
    from pyod.models.iforest import IForest
    from sklearn.utils import shuffle

    from pysad.evaluation import AUROCMetric
    from pysad.integrations import OneFitModel
    from pysad.utils import ArrayStreamer, Data

    data = Data(os.path.join(test_path, "../../examples/data"))

    X_all, y_all = data.get_data("arrhythmia.mat")
    seed = 61
    X_all, y_all = shuffle(X_all, y_all, random_state=seed)

    model = OneFitModel(
        model_cls=IForest, initial_X=X_all[:100], n_estimators=20, random_state=seed
    )

    iterator = ArrayStreamer(shuffle=False)

    auroc = AUROCMetric()

    for X, y in iterator.iter(X_all[100:], y_all[100:]):
        model.fit_partial(X)
        score = model.score_partial(X)
        assert isinstance(score, float)
        assert np.isfinite(score)

        auroc.update(y, score)

    assert auroc.get() > 0.7


def test_one_fit_model_batch_score_and_fit_score():
    """OneFitModel.score and OneFitModel.fit_score match point-by-point scoring."""
    import numpy as np
    from pyod.models.iforest import IForest

    from pysad.integrations import OneFitModel

    rng = np.random.default_rng(42)
    initial_X = rng.random((30, 3))
    X = rng.random((20, 3))
    y = rng.integers(0, 2, size=20)

    model = OneFitModel(IForest, initial_X=initial_X, n_estimators=10, random_state=42)
    expected_scores = np.array([model.score_partial(xi) for xi in X])

    np.testing.assert_allclose(model.score(X), expected_scores, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.fit_score(X, y), expected_scores, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(model.score(np.empty((0, 3))), np.empty(0, dtype=np.float64))


def test_reference_window_model_batch_score_and_fit_score():
    """ReferenceWindowModel.score and fit_score match point-by-point evaluation and state."""
    import warnings

    import numpy as np
    from pyod.models.iforest import IForest

    from pysad.integrations import ReferenceWindowModel

    rng = np.random.default_rng(42)
    X = rng.random((25, 3))
    y = rng.integers(0, 2, size=25)
    initial_X = rng.random((12, 3))
    initial_y = rng.integers(0, 2, size=12)

    # Without initial_window_X (including empty and pre-fit score calls, and exact-boundary fit_score)
    unfitted = ReferenceWindowModel(
        IForest, window_size=8, sliding_size=4, n_estimators=10, random_state=42
    )
    np.testing.assert_array_equal(unfitted.score(np.empty((0, 3))), np.empty(0, dtype=np.float64))
    np.testing.assert_array_equal(
        unfitted.fit_score(np.empty((0, 3))), np.empty(0, dtype=np.float64)
    )
    np.testing.assert_array_equal(unfitted.score(X[:5]), np.zeros(5, dtype=np.float64))

    for n in (16, 25):
        batch_model = ReferenceWindowModel(
            IForest, window_size=8, sliding_size=4, n_estimators=10, random_state=42
        )
        partial_model = ReferenceWindowModel(
            IForest, window_size=8, sliding_size=4, n_estimators=10, random_state=42
        )

        batch_scores = batch_model.fit_score(X[:n])
        partial_scores = np.array([partial_model.fit_score_partial(xi) for xi in X[:n]])

        np.testing.assert_allclose(batch_scores, partial_scores, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            batch_model.score(X),
            np.array([partial_model.score_partial(xi) for xi in X]),
            rtol=1e-12,
            atol=1e-12,
        )

    # With initial_window_X and labels y provided
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="y should not be presented in unsupervised learning"
        )
        batch_labeled = ReferenceWindowModel(
            IForest,
            window_size=10,
            sliding_size=4,
            initial_window_X=initial_X,
            initial_window_y=initial_y,
            n_estimators=10,
            random_state=42,
        )
        partial_labeled = ReferenceWindowModel(
            IForest,
            window_size=10,
            sliding_size=4,
            initial_window_X=initial_X,
            initial_window_y=initial_y,
            n_estimators=10,
            random_state=42,
        )

        batch_scores = batch_labeled.fit_score(X, y)
        partial_scores = np.array(
            [partial_labeled.fit_score_partial(xi, yi) for xi, yi in zip(X, y, strict=True)]
        )

    np.testing.assert_allclose(batch_scores, partial_scores, rtol=1e-12, atol=1e-12)


def test_reference_window_model_pickle_round_trip():
    """A pickled ReferenceWindowModel that already retrained scores the next instances
    as the original model does."""
    import pickle

    import numpy as np
    from pyod.models.iforest import IForest

    from pysad.integrations import ReferenceWindowModel

    rng = np.random.default_rng(0)
    initial_X = rng.random((16, 3))
    X = rng.random((60, 3))

    model = ReferenceWindowModel(
        model_cls=IForest,
        window_size=16,
        sliding_size=8,
        initial_window_X=initial_X,
        n_estimators=10,
        random_state=0,
    )
    for x in X[:40]:
        model.fit_partial(x)

    restored = pickle.loads(pickle.dumps(model))

    original_scores = [model.fit_score_partial(x) for x in X[40:]]
    restored_scores = [restored.fit_score_partial(x) for x in X[40:]]
    np.testing.assert_allclose(restored_scores, original_scores)


def test_reference_window_model_fit_score_no_initial_window():
    """fit_score without initial_window_X: prequential scores match fit_score_partial."""
    import numpy as np
    from pyod.models.iforest import IForest

    from pysad.integrations import ReferenceWindowModel

    rng = np.random.default_rng(42)
    X = rng.random((20, 3))
    y = rng.integers(0, 2, size=20)

    # Two identical models: one for fit_score, one for fit_score_partial iteration
    batch_model = ReferenceWindowModel(
        IForest, window_size=8, sliding_size=5, n_estimators=10, random_state=42
    )
    partial_model = ReferenceWindowModel(
        IForest, window_size=8, sliding_size=5, n_estimators=10, random_state=42
    )

    # fit_score should produce the same scores as fit_score_partial iterated
    batch_scores = batch_model.fit_score(X, y)
    partial_scores = np.array(
        [partial_model.fit_score_partial(xi, yi) for xi, yi in zip(X, y, strict=True)]
    )

    np.testing.assert_allclose(batch_scores, partial_scores, rtol=1e-12, atol=1e-12)


def test_one_fit_model_pickle_round_trip():
    """A pickled OneFitModel scores the next instances as the original model does."""
    import pickle

    import numpy as np
    from pyod.models.knn import KNN

    from pysad.integrations import OneFitModel

    rng = np.random.default_rng(0)
    initial_X = rng.random((30, 3))
    X = rng.random((20, 3))

    model = OneFitModel(model_cls=KNN, initial_X=initial_X)

    restored = pickle.loads(pickle.dumps(model))

    original_scores = [model.fit_score_partial(x) for x in X]
    restored_scores = [restored.fit_score_partial(x) for x in X]
    np.testing.assert_allclose(restored_scores, original_scores)


def test_sklearn_outlier_estimators_score_higher_for_anomalies():
    """Native scikit-learn OutlierMixin estimators work in OneFitModel and ReferenceWindowModel
    with negated decision_function so higher scores mean more anomalous."""
    import numpy as np
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM

    from pysad.integrations import OneFitModel, ReferenceWindowModel

    rng = np.random.default_rng(0)
    inliers = rng.normal(loc=0.0, scale=0.2, size=(60, 2))
    stream = np.vstack([rng.normal(loc=0.0, scale=0.2, size=(12, 2)), [[8.0, 8.0], [-8.0, -8.0]]])

    one_fit_svm = OneFitModel(OneClassSVM, initial_X=inliers, gamma="scale", nu=0.05)
    svm_batch = one_fit_svm.fit_score(stream)
    svm_partial = np.array([one_fit_svm.score_partial(xi) for xi in stream])
    np.testing.assert_allclose(svm_batch, svm_partial, rtol=1e-12, atol=1e-12)
    assert svm_batch[-2:].min() > svm_batch[:-2].max()

    one_fit_lof = OneFitModel(
        LocalOutlierFactor, initial_X=inliers, n_neighbors=10, novelty=True, contamination=0.05
    )
    lof_scores = one_fit_lof.score(stream)
    assert lof_scores[-2:].min() > lof_scores[:-2].max()

    rw_iforest_batch = ReferenceWindowModel(
        IsolationForest,
        window_size=32,
        sliding_size=8,
        initial_window_X=inliers,
        n_estimators=25,
        random_state=0,
    )
    rw_iforest_partial = ReferenceWindowModel(
        IsolationForest,
        window_size=32,
        sliding_size=8,
        initial_window_X=inliers,
        n_estimators=25,
        random_state=0,
    )
    batch_scores = rw_iforest_batch.fit_score(stream)
    partial_scores = np.array([rw_iforest_partial.fit_score_partial(xi) for xi in stream])
    np.testing.assert_allclose(batch_scores, partial_scores, rtol=1e-12, atol=1e-12)
    assert batch_scores[-2:].min() > batch_scores[:-2].max()
