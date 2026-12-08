Evaluate a detector
===================

Evaluate scores against labels: 1 for an anomaly, 0 for normal. Only the metrics use labels. The detector learns without them.

Choose a metric
---------------

Some metrics need a threshold. A point with a score at or above the threshold raises an alert.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Metric
     - Use it to
   * - :class:`~pysad.evaluation.AUROCMetric`
     - Measure how well the scores rank anomalies above normal points. AUROC is the area under the ROC curve. A perfect ranking gets 1.0 and a random ranking gets 0.5. AUROC does not need a threshold.
   * - :class:`~pysad.evaluation.TimeDecayedAUROCMetric`
     - Measure how well scores rank anomalies with exponential weights that favor recent points. Set ``decay_factor`` in ``(0, 1]``.
   * - :class:`~pysad.evaluation.AUPRMetric`
     - Measure the ranking when anomalies are rare. AUPR is the area under the precision-recall curve. A random detector gets the fraction of anomalies in the stream, so compare AUPR only on the same data.
   * - :class:`~pysad.evaluation.PrecisionMetric`
     - Measure the fraction of alerts that are true anomalies, for a given threshold.
   * - :class:`~pysad.evaluation.F1Metric`
     - Measure the harmonic mean of precision and recall for a given threshold. Returns 0.0 for an empty stream or when there are no true or predicted anomalies.
   * - :class:`~pysad.evaluation.MatthewsCorrelationMetric`
     - Measure binary predictions when class sizes differ. It uses all four confusion counts and supports a score threshold.
   * - :class:`~pysad.evaluation.RecallMetric`
     - Measure the fraction of anomalies that raise an alert, for a given threshold.
   * - :class:`~pysad.evaluation.BalancedAccuracyMetric`
     - Give normal points and anomalies equal weight through their mean recall. Set a threshold for scores, or pass 0/1 predictions.
   * - :class:`~pysad.evaluation.BrierScoreMetric`
     - Measure the mean squared error of predicted anomaly probabilities in ``[0, 1]``. Lower values mean better probability estimates, and 0.0 is perfect.
   * - :class:`~pysad.evaluation.ExpectedCalibrationErrorMetric`
     - Measure how closely predicted anomaly probabilities match observed anomaly rates across equal-width bins. Lower values mean better calibration.
   * - :class:`~pysad.evaluation.LogLossMetric`
     - Measure the logarithmic loss of predicted anomaly probabilities :cite:`cesabianchi2001worst`. Lower is better (0.0 represents perfect prediction).

Measure several metrics at once
-------------------------------

:func:`~pysad.evaluation.evaluate_stream` evaluates raw detector scores. It scores before learning, updates each metric, and returns their final values.

``X`` and ``y`` accept arrays, lists or single-use generators and are consumed once in order. Instances have shape ``(num_features,)``. Labels are 1 for anomalies or 0 for normal points. Unequal lengths raise ``ValueError`` after retaining earlier model and metric updates.

These generators avoid copying the arrays. The evaluation loop does not retain the stream. Metrics retain labels and scores:

.. code-block:: python

   from pysad.evaluation import AUPRMetric, AUROCMetric, F1Metric, evaluate_stream
   from pysad.models import LODA
   from pysad.utils import Data

   X, y = Data().get_data("cardio.mat")

   results = evaluate_stream(
       model=LODA(random_state=0),
       X=(x for x in X),
       y=(int(label) for label in y),
       metrics={
           "AUROC": AUROCMetric(),
           "AUPR": AUPRMetric(),
           "F1": F1Metric(threshold=3.0),
       },
   )

The F1 threshold 3.0 is illustrative. Choose yours on prior validation data. Equality counts as anomalous. With ``threshold=None``, pass binary predictions.

For transformed scores, you can pass the calibrator or postprocessor directly to :func:`~pysad.evaluation.evaluate_stream` instead of writing your own loop. The postprocessor learns from each score prequentially, so calibration stays aligned with the detector:

.. code-block:: python

   from pysad.evaluation import AUPRMetric, AUROCMetric, PrecisionMetric, RecallMetric, evaluate_stream
   from pysad.models import LODA
   from pysad.transform.probability_calibration import ConformalProbabilityCalibrator
   from pysad.utils import Data

   X, y = Data().get_data("cardio.mat")

   model = LODA(random_state=0)
   calibrator = ConformalProbabilityCalibrator(window_size=1000)
   metrics = {
       "AUROC": AUROCMetric(),
       "AUPR": AUPRMetric(),
       "Precision": PrecisionMetric(threshold=0.95),
       "Recall": RecallMetric(threshold=0.95),
   }

   results = evaluate_stream(
       model=model,
       X=X,
       y=y,
       metrics=metrics,
       postprocessor=calibrator,
   )

   for name, metric in metrics.items():
       print(f"{name:>9}: {results[name]:.3f}")

The AUROC of the calibrated scores is lower than the AUROC of the raw scores (0.936 in :doc:`/getting_started`). In ``cardio``, the 176 anomalies are the last points of the file. The calibrator compares each score with recent scores. During this final run of anomalies, most of the recent scores are from anomalies too.

Evaluate a calibrator on pre-computed scores
--------------------------------------------

If you already have the raw scores of a detector, use :func:`~pysad.evaluation.evaluate_postprocessor` to transform them through a calibrator prequentially and measure calibration quality with :class:`~pysad.evaluation.BrierScoreMetric`, :class:`~pysad.evaluation.ExpectedCalibrationErrorMetric`, or :class:`~pysad.evaluation.LogLossMetric`:

.. code-block:: python

   from pysad.evaluation import (
       BrierScoreMetric,
       ExpectedCalibrationErrorMetric,
       evaluate_postprocessor,
   )
   from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

   calibrator = ConformalProbabilityCalibrator(window_size=50)
   results = evaluate_postprocessor(
       scores=raw_scores,
       y=y,
       metrics={"Brier": BrierScoreMetric(), "ECE": ExpectedCalibrationErrorMetric()},
       postprocessor=calibrator,
   )

``PrecisionMetric``, ``RecallMetric``, ``F1Metric``, ``BalancedAccuracyMetric`` and :class:`~pysad.evaluation.MatthewsCorrelationMetric` retain four confusion counts, giving constant update and read costs. ``AUROCMetric`` and ``AUPRMetric`` retain all labels and scores. Their ``get`` cost grows with the stream. Read them periodically or at the end.

Follow the performance over time
--------------------------------

Full-stream metrics can hide performance changes after drift. Evaluate consecutive windows separately by starting a new metric every 300 points:

.. code-block:: python

   from pysad.evaluation import AUROCMetric
   from pysad.models import LODA
   from pysad.utils import ArrayStreamer, Data

   X, y = Data().get_data("cardio.mat")
   model = LODA(random_state=0)
   metric = AUROCMetric()
   per_window = []

   stream = ArrayStreamer(shuffle=True, random_state=0).iter(X, y)
   for t, (x, label) in enumerate(stream, start=1):
       metric.update(label, model.fit_score_partial(x))
       if t % 300 == 0:  # close the window and start a new metric
           per_window.append(round(metric.get(), 2))
           metric = AUROCMetric()

   print(per_window)

.. code-block:: text

   [0.9, 0.92, 0.92, 0.94, 0.91, 0.94]

The first window includes the detector’s warm-up and has the lowest AUROC. We shuffle ``cardio`` because its anomalies are all at the end. AUROC requires both classes in each window. Otherwise ``get`` raises an error.

:class:`~pysad.evaluation.WindowedMetric` returns their equally weighted average, here 0.923. For AUPR, a window without anomalies contributes 0.

Track recent performance
------------------------

:class:`~pysad.evaluation.RollingMetric` evaluates only the most recent label-score pairs.
Each update drops the oldest pair when the window is full.
It differs from ``WindowedMetric``, which averages results from consecutive windows that do not overlap.

.. code-block:: python

   from pysad.evaluation import RecallMetric, RollingMetric

   metric = RollingMetric(RecallMetric, window_size=100, threshold=0.5)
   print(metric.get())  # None, because the window is empty.
   metric.update(1, 0.8)
   metric.update(1, 0.2)
   print(metric.get())  # 0.5, from the two available pairs.

An empty window returns ``None`` for every metric class.
A nonempty window follows the selected metric's behavior, including errors for undefined results.
For example, ``AUROCMetric`` needs both label classes in the recent window.
Updates take O(1) time, and storage holds at most ``window_size`` pairs.
Each ``get()`` creates a fresh metric, replays the window, and reads its result.
AUROC and AUPR reads take O(window_size * log(window_size)) time because they sort scores.
Read less often to reduce this cost.
See ``examples/prequential_evaluation.ipynb`` in :doc:`../examples` for a complete stream example.

Choose between WindowedMetric and RollingMetric
-----------------------------------------------

Use :class:`~pysad.evaluation.WindowedMetric` to evaluate non-overlapping stream chunks, and
:class:`~pysad.evaluation.RollingMetric` to track only the most recent pairs:

- ``WindowedMetric`` creates a fresh metric instance after every ``window_size`` instances and
  averages completed windows that contain both classes. Before the first window completes, it
  returns the value of the partial window when that window contains both classes. Set
  ``ignore_nonempty_last=False`` to also include a partial last window in the average. It returns
  ``None`` when no window with both classes is available.
- ``RollingMetric`` keeps a sliding buffer of the most recent ``window_size`` label-score pairs and
  drops the oldest pair on each update. It returns ``None`` only for an empty window.

Use ``RollingMetric`` to follow recent performance after drift. Use ``WindowedMetric`` for a stable
average over completed chunks. Both keep ``O(window_size)`` storage and ``O(1)`` updates.

Report a stable result
----------------------

For randomized detectors, report the mean and standard deviation over several ``random_state`` seeds:

.. code-block:: python

   import numpy as np

   results = []
   for seed in range(5):
       model = LODA(random_state=seed)
       auroc = evaluate_stream(model=model, X=X, y=y, metrics={"AUROC": AUROCMetric()})["AUROC"]
       results.append(auroc)

   print(f"AUROC: {np.mean(results):.3f} ± {np.std(results):.3f}")

.. code-block:: text

   AUROC: 0.935 ± 0.014

Compare detectors on identical points in identical order. ``evaluate_stream`` scores before learning. See :doc:`/concepts`.

Export evaluation reports
-------------------------

Use :func:`~pysad.evaluation.export_report` to save metric results from :func:`~pysad.evaluation.evaluate_stream` or :func:`~pysad.evaluation.evaluate_postprocessor` as JSON, CSV, or Markdown files. Pass ``"json"``, ``"csv"``, or ``"markdown"`` to ``format``. Pass ``format="auto"`` to infer the format from a ``.json``, ``.csv``, ``.md``, or ``.markdown`` suffix:

.. code-block:: python

   from pysad.evaluation import export_report

   metrics_summary = {"AUROC": 0.935, "AUPR": 0.612}

   export_report(
       results=metrics_summary,
       path="reports/cardio_loda.json",
       format="json",
       model="LODA",
       dataset="cardio",
   )
   export_report(
       results=metrics_summary,
       path="reports/cardio_loda.md",
       format="auto",
       model="LODA",
       dataset="cardio",
   )

The default format is ``"json"``. ``export_report`` creates missing parent directories and writes ``None`` values as ``null`` in JSON or empty cells in CSV and Markdown.

Next steps
----------

- :doc:`choose_detector` shows how to compare several detectors.
- :doc:`production` shows how to prepare a detector for a live stream.
