.. meta::
   :description: Calibrate raw streaming anomaly scores with ConformalProbabilityCalibrator and SPOTProbabilityCalibrator, choose alert thresholds, and avoid poisoning the model.

Turn scores into alerts
=======================

Calibrate raw scores to a 0-to-1 scale, then compare them with an alert threshold.

The examples on this page use a synthetic stream. Replace ``X`` with your own data:

.. code-block:: python

   import numpy as np

   from pysad.utils import ArrayStreamer

   X = np.random.default_rng(42).normal(size=(2000, 4))
   streamer = ArrayStreamer()

Calibrate with conformal prediction
-----------------------------------

:class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator` converts each score into the fraction of recent scores that are lower than it. One minus the output is the conformal p-value. An alert at ``calibrated >= 0.95`` means the p-value is at most 0.05.

.. code-block:: python

   from pysad.models import LODA
   from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

   model = LODA()
   calibrator = ConformalProbabilityCalibrator(window_size=1000)

   for t, x in enumerate(streamer.iter(X)):
       score = model.fit_score_partial(x)
       calibrated = calibrator.fit_transform_partial(score)
       if t >= 1000 and calibrated >= 0.99:
           print(f"alert at t={t}")

``fit_transform_partial`` adds the score to the window and then ranks it, so the current score counts in its own rank. Skip the first ``window_size`` points while the window fills. After that, the rank is stable.

``window_size`` sets the calibration history. A larger window gives more stable ranks. A smaller window adapts faster. With 1,000 scores, only the highest reaches 0.999. For a 0.999 threshold, use ``window_size`` of 5,000 or more.

:class:`~pysad.transform.postprocessing.ThresholdFilter` produces 0/1 labels for metrics such as :class:`~pysad.evaluation.PrecisionMetric`: 1 at or above the threshold, 0 otherwise:

.. code-block:: python

   from pysad.transform.postprocessing import ThresholdFilter

   threshold_filter = ThresholdFilter(threshold=0.99)
   label = threshold_filter.transform_partial(calibrated)

Each model and postprocessor exposes ``output_kind`` (``"score"``, ``"probability"``, or ``"decision"``). Pipelines that end with :class:`~pysad.transform.postprocessing.ThresholdFilter`, :class:`~pysad.transform.postprocessing.QuantileFilter`, or :class:`~pysad.transform.postprocessing.NonparametricDynamicThresholdPostprocessor`, as well as detectors with a paper-defined decision rule (:class:`~pysad.models.FluxEV`, :class:`~pysad.models.FRAHST`, :class:`~pysad.models.GNGA`, :class:`~pysad.models.OeSNNUAD`, :class:`~pysad.models.RelativeEntropy`), support ``predict_partial`` and ``fit_predict_partial`` returning ``0`` or ``1``. Score-only pipelines and probability calibrators raise ``TypeError`` on ``predict_partial``, and piping a ``"decision"`` stage into a ``"probability"`` calibrator raises ``ValueError``.

Choose the threshold
--------------------

These approximate rates assume stable normal scores with few ties. Drift, dependence and anomalies in the window affect the rates. Validate your threshold on labeled data using :doc:`evaluate`.

.. list-table::
   :header-rows: 1

   * - Threshold
     - Approximate normal-point alert rate
   * - 0.95
     - About 1 in 20
   * - 0.99
     - About 1 in 100
   * - 0.999
     - About 1 in 1,000

Raise the threshold to reduce false alerts on normal points. With 1,000 scores, only the highest reaches 0.999. For a 0.999 threshold, use ``window_size`` of 5,000 or more.

``window_size`` sets the calibration history. Smaller windows adapt faster. Larger windows give more stable ranks.

Calibrate with a Gaussian fit
-----------------------------

:class:`~pysad.transform.probability_calibration.GaussianTailProbabilityCalibrator` updates a windowed mean and variance:

.. code-block:: python

   from pysad.transform.probability_calibration import GaussianTailProbabilityCalibrator

   calibrator = GaussianTailProbabilityCalibrator(window_size=1000)

This calibrator computes the anomaly likelihood of Ahmad et al. (2017) from the short-term average of recent scores rather than from a single raw score. Because averaging lowers the variance of the numerator while the denominator uses the full-window standard deviation, a threshold :math:`\tau` is not a nominal false-alert rate of :math:`1 - \tau`; on stationary normal scores with ``short_window_size > 1``, the empirical false-alert rate is much lower than :math:`1 - \tau`. When raw detector scores are bounded above (for example, non-positive scores from :class:`~pysad.models.HalfSpaceTrees`), the standardized ratio can also remain below high thresholds such as 0.99 or 0.995. Use conformal calibration or SPOT when you need a threshold tied directly to a nominal false-alert rate.

Calibrate with extreme value theory
------------------------------------

:class:`~pysad.transform.probability_calibration.SPOTProbabilityCalibrator` fits a Generalized Pareto distribution to the scores above a high quantile of the first ``num_init`` scores. It makes no assumption about the score distribution. You set the risk ``q``, which is the probability that a normal score raises an alert:

.. code-block:: python

   from pysad.transform.probability_calibration import SPOTProbabilityCalibrator

   calibrator = SPOTProbabilityCalibrator(q=1e-3, num_init=500)

   alerts = []
   for t, x in enumerate(streamer.iter(X)):
       score = model.fit_score_partial(x)
       calibrated = calibrator.fit_transform_partial(score)
       if calibrated >= 1 - 1e-3:
           alerts.append(t)

A score at the alarm threshold gets ``1 - q``. You can also alert on the raw score: ``score > calibrator.threshold_``. Scores above ``threshold_`` are anomalies, and the calibrator does not learn from them.

The calibrator returns 0 for the first ``num_init`` scores while it initializes. After initialization, scores at or below the initial threshold return 0. ``q`` is the expected alert rate on normal points: ``q=1e-3`` expects about 1 alert in 1,000 normal points. The fitted tail extends beyond observed scores, so small ``q`` values do not require large windows.

For drifting scores, set ``depth``, for example ``depth=10``. This runs DSPOT on the difference between each score and the mean of the last ``depth`` scores that are not anomalies.

Conformal or SPOT?
------------------

Use conformal calibration when you want a rank-based alert rate without a distribution assumption, and you can keep a window of recent scores. The alert rate follows the threshold directly: 0.99 alerts about 1 in 100 normal points. Conformal works best when the score distribution is stable over the window.

Use SPOT when you need very rare alerts, for example q = 1e-4 or smaller. SPOT fits the tail beyond the observed scores, so a small q does not require a large window. It needs ``num_init`` scores to start, and it stops learning from scores above the alarm threshold. Use ``depth`` for DSPOT when the scores drift.

Calibrate with the anomaly likelihood of HTM
--------------------------------------------

:class:`~pysad.transform.probability_calibration.AnomalyLikelihoodProbabilityCalibrator` gives the anomaly likelihood that the HTM detector of Numenta uses in NAB. It averages the last 10 scores, fits a Gaussian to these averages, and gives a value near 1 when the newest average is far from their mean. A single high score changes the average only a little, so the calibrator reacts to a sustained increase of the scores more than to one noisy point. Its bounds on the fitted Gaussian expect scores between 0 and 1. The paper alerts at a likelihood of at least ``1 - 1e-5``:

.. code-block:: python

   from pysad.transform.probability_calibration import AnomalyLikelihoodProbabilityCalibrator

   calibrator = AnomalyLikelihoodProbabilityCalibrator()

   alerts = []
   for t, x in enumerate(streamer.iter(X)):
       if calibrator.fit_transform_partial(model.fit_score_partial(x)) >= 1 - 1e-5:
           alerts.append(t)

The calibrator returns 0.5 for the first ``learning_period + num_estimation_samples`` scores, 388 by default. During a run of anomalous scores, only the first score reaches ``1 - 1e-5``. The next scores of the run get ``0.999``.

Threshold the scores of a window without a risk level
-----------------------------------------------------

:class:`~pysad.transform.postprocessing.NonparametricDynamicThresholdPostprocessor` is the threshold of Telemanom. It smooths the scores and picks the threshold that removes the most of the mean and the standard deviation of the recent scores with the fewest anomalies. Then it drops the anomalous sequences whose maximum is close to the next lower maximum. The output is 0 for a normal point, so an alert is a score above 0. The scores must be nonnegative, for example prediction errors:

.. code-block:: python

   from pysad.transform.postprocessing import NonparametricDynamicThresholdPostprocessor

   threshold = NonparametricDynamicThresholdPostprocessor()

   alerts = []
   for t, x in enumerate(streamer.iter(X)):
       if threshold.fit_transform_partial(model.fit_score_partial(x)) > 0:
           alerts.append(t)

Label the scores with a running quantile
----------------------------------------

:class:`~pysad.transform.postprocessing.QuantileFilter` gives a score the label 1 if the score is at least the ``q`` quantile of the previous scores, and 0 otherwise. It keeps an estimate of the quantile in constant memory, so it uses every score since the start of the stream. This is the ``QuantileFilter`` of River:

.. code-block:: python

   from pysad.transform.postprocessing import QuantileFilter

   quantile_filter = QuantileFilter(q=0.99)

   alerts = []
   for t, x in enumerate(streamer.iter(X)):
       if quantile_filter.fit_transform_partial(model.fit_score_partial(x)):
           alerts.append(t)

For stable scores with few ties, about 1 in 100 gets label 1 even without anomalies. The filter retains old information, so it adapts slowly to score changes.

Smooth noisy scores
-------------------

If single noisy points raise alerts, average the scores over a short window before you calibrate them:

.. code-block:: python

   from pysad.transform.postprocessing import AveragePostprocessor

   model = LODA()
   smoother = AveragePostprocessor(window_size=5)
   calibrator = ConformalProbabilityCalibrator(window_size=1000)

   for x in streamer.iter(X):
       score = model.fit_score_partial(x)
       smoothed = smoother.fit_transform_partial(score)
       calibrated = calibrator.fit_transform_partial(smoothed)

Smoothing can delay alerts and hide isolated anomalies. Use it for sustained anomalies, such as level shifts.

Keep anomalies out of the model
-------------------------------

``fit_score_partial`` learns from anomalies too, so sustained anomalies can become normal to the model. To exclude flagged points, score first and learn only when no alert is raised:

.. code-block:: python

   model = LODA()
   calibrator = ConformalProbabilityCalibrator(window_size=1000)

   alerts = []
   for t, x in enumerate(streamer.iter(X)):
       if t < 200:  # warm-up: learn from every point
           calibrator.fit_partial(model.fit_score_partial(x))
           continue

       score = model.score_partial(x)
       if calibrator.fit_transform_partial(score) >= 0.99:
           alerts.append(t)  # alert, and keep the point out of the model
       else:
           model.fit_partial(x)

This filter can prevent learning a permanent change, such as a deployment. If that happens, reset the model or resume learning from all points.

Plot the alerts
---------------

``examples/calibration_and_alerts.ipynb`` in :doc:`../examples` plots calibrated scores, alert thresholds, and false-alert rates across calibrators. Install matplotlib separately with ``pip install matplotlib``.

Next steps
----------

- :doc:`evaluate` shows how to measure how well the alerts work.
- :doc:`production` covers warm start, saved state and latency.
