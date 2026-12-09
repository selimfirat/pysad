def test_spot_grimshaw_matches_scipy_fit():
    import numpy as np
    from scipy.stats import genpareto

    from pysad.transform.probability_calibration import SPOTProbabilityCalibrator

    rng = np.random.RandomState(0)
    for shape in [-0.3, 0.0, 0.3]:
        peaks = genpareto.rvs(shape, scale=2.0, size=300, random_state=rng)
        # The 0.7 quantile of the scores is 0, so the peaks are the GPD sample.
        scores = np.r_[np.zeros(701), peaks]
        calibrator = SPOTProbabilityCalibrator(num_init=len(scores), level=0.7).fit(scores)

        expected_shape, _, expected_scale = genpareto.fit(peaks, floc=0)
        assert calibrator.t_ == 0.0
        np.testing.assert_allclose(calibrator.gamma_, expected_shape, atol=1e-3)
        np.testing.assert_allclose(calibrator.sigma_, expected_scale, rtol=1e-3)


def test_spot_threshold_matches_exponential_quantile():
    import numpy as np
    import pytest

    from pysad.transform.probability_calibration import SPOTProbabilityCalibrator

    q = 1e-4
    scores = np.random.RandomState(0).exponential(size=20000)
    calibrator = SPOTProbabilityCalibrator(q=q, num_init=20000).fit(scores)

    # The 1 - q quantile of the standard exponential distribution is -log(q).
    assert calibrator.threshold_ == pytest.approx(-np.log(q), rel=0.1)
    # A score at the threshold has the calibrated value 1 - q.
    assert calibrator.transform_partial(calibrator.threshold_) == pytest.approx(1 - q)
    assert calibrator.transform_partial(calibrator.t_) == 0.0
    assert calibrator.transform_partial(calibrator.threshold_ + 1) > 1 - q


def test_spot_constant_scores():
    import numpy as np

    from pysad.transform.probability_calibration import SPOTProbabilityCalibrator

    calibrator = SPOTProbabilityCalibrator(num_init=50)
    calibrated = calibrator.fit_transform(np.full(200, 0.3))
    assert np.all(calibrated == 0.0)
    assert calibrator.transform_partial(1.0) == 1.0
    assert calibrator.transform(np.array([1.0]))[0] == 1.0


def test_spot_keeps_only_the_last_max_peaks():
    import numpy as np

    from pysad.transform.probability_calibration import SPOTProbabilityCalibrator

    calibrator = SPOTProbabilityCalibrator(q=1e-4, num_init=10, level=0.5, max_peaks=5)
    scores = np.r_[np.arange(10, dtype=np.float64), np.arange(5.0, 7.5, 0.25)]
    calibrated = np.array([calibrator.fit_transform_partial(score) for score in scores])

    assert list(calibrator.peaks_) == [1.75, 2.0, 2.25, 2.5, 2.75]
    assert np.isfinite(calibrated).all()
    assert np.all((0.0 <= calibrated) & (calibrated <= 1.0))


def test_spot_rejects_risk_above_initial_level():
    import pytest

    from pysad.transform.probability_calibration import SPOTProbabilityCalibrator

    for q in [0.0, 0.03, 0.5]:
        with pytest.raises(ValueError, match="q must be between 0 and 1 - level"):
            SPOTProbabilityCalibrator(q=q, level=0.98)


def test_anomaly_likelihood_matches_nupic():
    import numpy as np

    from pysad.transform.probability_calibration import AnomalyLikelihoodProbabilityCalibrator

    rng = np.random.RandomState(0)
    scores = rng.beta(0.5, 5, 300)
    scores[150:160] = 1.0
    scores[250] = 0.0
    calibrator = AnomalyLikelihoodProbabilityCalibrator(
        learning_period=40, num_estimation_samples=30, window_size=100, reestimation_period=20
    )
    likelihoods = calibrator.fit_transform(scores)

    # The values of AnomalyLikelihood.anomalyProbability in NuPIC 1.0.5 on the same scores.
    expected = {
        69: 0.5,
        70: 0.5988556426282219,
        71: 0.6945526496941197,
        150: 0.9997448042202933,
        151: 0.9999999996520234,
        152: 0.999,
        200: 0.5238192980493048,
        250: 0.7297238102116057,
        299: 0.6638713747866467,
    }
    # NuPIC approximates the square root of 2 with 1.4142.
    np.testing.assert_allclose(likelihoods[list(expected)], list(expected.values()), atol=1e-5)
    assert np.all(likelihoods[:70] == 0.5)


def test_unfitted_and_custom_window_calibrators_match_partial():
    import numpy as np

    from pysad.transform.probability_calibration import (
        AnomalyLikelihoodProbabilityCalibrator,
        ConformalProbabilityCalibrator,
        GaussianTailProbabilityCalibrator,
        SPOTProbabilityCalibrator,
    )

    rng = np.random.default_rng(99)
    train = rng.exponential(size=120)
    probes = rng.exponential(size=40)
    for cls, kwargs in [
        (ConformalProbabilityCalibrator, {"window_size": 30}),
        (GaussianTailProbabilityCalibrator, {"window_size": 40, "short_window_size": 5}),
        (
            AnomalyLikelihoodProbabilityCalibrator,
            {"learning_period": 20, "num_estimation_samples": 20, "reestimation_period": 10},
        ),
        (SPOTProbabilityCalibrator, {"num_init": 40, "level": 0.9}),
    ]:
        cal_u = cls(**kwargs)
        np.testing.assert_allclose(
            cal_u.transform(probes),
            [cal_u.transform_partial(float(p)) for p in probes],
        )

    # Extra parameterizations not covered by test_component_contracts defaults.
    for cls, kwargs in [
        (GaussianTailProbabilityCalibrator, {"window_size": None, "short_window_size": 1}),
        (SPOTProbabilityCalibrator, {"num_init": 40, "level": 0.9, "depth": 5}),
    ]:
        cal_u = cls(**kwargs)
        np.testing.assert_allclose(
            cal_u.transform(probes),
            [cal_u.transform_partial(float(p)) for p in probes],
        )
        cal_f = cls(**kwargs).fit(train)
        np.testing.assert_allclose(
            cal_f.transform(probes),
            [cal_f.transform_partial(float(p)) for p in probes],
        )


def test_spot_fits_peaks_that_are_almost_zero():
    from pysad.transform.probability_calibration import SPOTProbabilityCalibrator

    calibrator = SPOTProbabilityCalibrator(num_init=5, max_peaks=10)
    for score in [-2.4e-236] * 5 + [1.0, 0.0]:
        calibrator.fit_partial(score)

    assert 0.0 <= calibrator.transform_partial(0.0) <= 1.0


def test_conformal_calibrators_non_1d_batches_match_1d():
    import numpy as np

    from pysad.transform.probability_calibration import (
        ConformalProbabilityCalibrator,
        ConformalTSFMCalibrator,
        GroupConditionalConformalCalibrator,
    )

    train = np.array([0.1, 0.4, 0.2, 0.9, 0.5, 0.7], dtype=np.float64)
    probes = np.array([0.0, 0.3, 0.6, 1.0], dtype=np.float64)
    for cls, kwargs in [
        (ConformalProbabilityCalibrator, {"window_size": 4}),
        (ConformalTSFMCalibrator, {"alpha": 0.1, "gamma": 0.05, "window_size": 4}),
        (GroupConditionalConformalCalibrator, {"window_size": 4}),
    ]:
        unfitted = cls(**kwargs)
        np.testing.assert_array_equal(unfitted.transform(probes), np.zeros(len(probes)))
        np.testing.assert_array_equal(
            unfitted.transform(probes.reshape(-1, 1)), np.zeros(len(probes))
        )

        cal_1d = cls(**kwargs).fit(train)
        cal_2d = cls(**kwargs).fit(train.reshape(-1, 1))
        expected = cal_1d.transform(probes)
        np.testing.assert_allclose(cal_2d.transform(probes), expected)
        np.testing.assert_allclose(cal_1d.transform(probes.reshape(-1, 1)), expected)


def test_conformal_tsfm_invalid_parameters_and_threshold():
    import numpy as np
    import pytest

    from pysad.transform.probability_calibration import ConformalTSFMCalibrator

    for kwargs, match in [
        ({"alpha": 0.0, "gamma": 0.05}, "alpha"),
        ({"alpha": 1.0, "gamma": 0.05}, "alpha"),
        ({"alpha": 0.1, "gamma": 0.0}, "gamma"),
        ({"alpha": 0.1, "gamma": -0.1}, "gamma"),
        ({"alpha": 0.1, "gamma": 0.05, "method": "other"}, "method"),
        ({"alpha": 0.1, "gamma": 0.05, "momentum_bw": 0.0}, "momentum_bw"),
        ({"alpha": 0.1, "gamma": 0.05, "momentum_bw": 1.0}, "momentum_bw"),
    ]:
        with pytest.raises(ValueError, match=match):
            ConformalTSFMCalibrator(**kwargs)

    calibrator = ConformalTSFMCalibrator(alpha=0.2, gamma=0.05, window_size=5)
    assert calibrator.threshold_ == 0.0
    calibrator.fit(np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64))
    assert 1.0 <= calibrator.threshold_ <= 5.0
