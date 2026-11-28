Examples
========

These scripts come from the `examples folder <https://github.com/selimfirat/pysad/tree/master/examples>`_ on GitHub. The automatic tests run each script end to end on the ``master`` branch. To run a script, download it. Then run ``python <script>.py``. The scripts download the benchmark datasets that they need.

To try PySAD in the browser without an installation, open the `interactive playground <https://huggingface.co/spaces/selimfirat/pysad-playground>`_, the `NYC taxi demo in JupyterLite <https://selimfirat-pysad-playground.static.hf.space/notebooks/lab/index.html?path=nyc_taxi_alerts.ipynb>`_, or the `quick start notebook in Colab <https://colab.research.google.com/github/selimfirat/pysad/blob/master/examples/quickstart.ipynb>`_.

.. container:: example-groups

   - :ref:`examples-start`

     Shortest loop, synthetic streams, and comparing detectors

   - :ref:`examples-pipelines`

     Scaling, shingling, projections, postprocessing, and chaining stages

   - :ref:`examples-alerts`

     Conformal calibration, SPOT, anomaly likelihood, dynamic thresholds, quantiles, and plotting

   - :ref:`examples-detectors`

     Seasonality, forecasting, shapes, change points, timestamps, graphs, bursts, and explanations

   - :ref:`examples-evaluation`

     Prequential metrics, rolling windows, report export, and custom model benchmarks

   - :ref:`examples-statistics`

     Running meters, mergeable sketches, periodicity, ADWIN, Page-Hinkley, HDDM, and KSWIN

   - :ref:`examples-data`

     CSV, pandas, Polars, 1-D series, benchmark datasets, and adversarial streams

   - :ref:`examples-integrations`

     PyOD, River, scikit-learn, Kafka/Redpanda, and Bytewax

.. _examples-start:

Getting started
---------------

Run your first streaming detector on a benchmark or synthetic stream, as introduced in :doc:`guides/quickstart`.

Score a benchmark dataset
~~~~~~~~~~~~~~~~~~~~~~~~~

This script is the shortest complete loop. It streams a dataset, scores each point and measures AUROC. AUROC is a number that shows how well the scores separate anomalies from normal points.

.. literalinclude:: ../examples/example_usage_short.py
   :language: python
   :caption: examples/example_usage_short.py

It prints:

.. code-block:: text

   AUROC: 0.773

Score a synthetic stream
~~~~~~~~~~~~~~~~~~~~~~~~

This script makes a labeled stream with :func:`~pysad.utils.generate_stream` and scores it. The stream has point anomalies, bursts of anomalies and a slow drift. It needs no download, so it suits quick tests.

.. literalinclude:: ../examples/example_generate_stream.py
   :language: python
   :caption: examples/example_generate_stream.py

It prints:

.. code-block:: text

   AUROC: 0.867

Compare detectors on a synthetic stream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script runs several detectors on the same synthetic stream and prints their AUROC scores.

.. literalinclude:: ../examples/example_generate_stream_detectors.py
   :language: python
   :caption: examples/example_generate_stream_detectors.py

It prints:

.. code-block:: text

   Comparing detectors on synthetic stream:
   Stream: 2000 instances, 2 features, 150 anomalies
              LODA: AUROC 0.869
           xStream: AUROC 0.841
    HalfSpaceTrees: AUROC 0.870
          RSForest: AUROC 0.634

.. _examples-pipelines:

Pipelines, transforms, and ensembles
------------------------------------

Transform features, normalize scores, chain stages with ``|``, and combine detectors with ``&``; see :doc:`guides/pipelines`.

Scale features online
~~~~~~~~~~~~~~~~~~~~~

This script scales each incoming feature vector with an instance standard scaler (zero mean, unit variance per instance) before feeding it to a detector.

.. literalinclude:: ../examples/example_preprocessing.py
   :language: python
   :caption: examples/example_preprocessing.py

It prints:

.. code-block:: text

   AUROC: 0.794

Give a detector the recent history
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script turns each point of a univariate NAB series into a window of its 24 most recent points. LODA then scores these multivariate shingles. See :doc:`guides/pipelines`.

.. literalinclude:: ../examples/example_shingles.py
   :language: python
   :caption: examples/example_shingles.py

It prints:

.. code-block:: text

   AUROC: 0.546

Project high-dimensional data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script projects each point into fewer features before scoring it with an online anomaly detector.

.. literalinclude:: ../examples/example_projection.py
   :language: python
   :caption: examples/example_projection.py

It prints:

.. code-block:: text

   AUROC: 0.749

Standardize scores with a running z-score
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script standardizes the streaming anomaly scores of a detector using a running z-score window.

.. literalinclude:: ../examples/example_postprocessing.py
   :language: python
   :caption: examples/example_postprocessing.py

It prints:

.. code-block:: text

   AUROC: 0.778

Chain the stages into one model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script puts a scaler, xStream, a running z-score and a calibrator into one :class:`~pysad.models.StreamPipeline`. Then it scores the stream with the pipeline as with a single detector. See :doc:`guides/pipelines`.

.. literalinclude:: ../examples/example_stream_pipeline.py
   :language: python
   :caption: examples/example_stream_pipeline.py

It prints:

.. code-block:: text

   AUROC: 0.742

Combine detectors in an ensemble
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script normalizes the scores of two detectors. Then it averages them with an ensembler, which combines the scores of several detectors.

.. literalinclude:: ../examples/example_ensemble.py
   :language: python
   :caption: examples/example_ensemble.py

It prints:

.. code-block:: text

   AUROC: 0.819

.. _examples-alerts:

Alerts, calibration, and thresholding
-------------------------------------

Calibrate raw scores and turn them into binary alerts or visual plots; see :doc:`guides/alerts`.

Raise alerts with conformal calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script uses a calibrator to convert each score into a value between 0 and 1. It raises an alert when this value is above a threshold. See :doc:`guides/alerts`.

.. literalinclude:: ../examples/example_probability_calibration.py
   :language: python
   :caption: examples/example_probability_calibration.py

It prints:

.. code-block:: text

   26 alerts, 16 of them true anomalies

Raise alerts at a chosen risk with SPOT
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script fits a Generalized Pareto distribution to the highest scores with SPOT (streaming peaks-over-threshold). You choose the risk ``q``, and the script raises an alert when the calibrated score is above ``1 - q``, so a normal point raises an alert with probability ``q``. See :doc:`guides/alerts`.

.. literalinclude:: ../examples/example_spot_calibration.py
   :language: python
   :caption: examples/example_spot_calibration.py

It prints:

.. code-block:: text

   40 alerts, 30 of them true anomalies
   alarm threshold on the raw scores: 2.937

Raise alerts on sustained shifts with anomaly likelihood
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script converts raw scores between 0 and 1 into the anomaly likelihood of HTM. The likelihood compares the average of the recent scores with the distribution of these averages over a longer window. So a sustained increase of the scores raises an alert, and most single noisy scores do not. See :doc:`guides/alerts`.

.. literalinclude:: ../examples/example_anomaly_likelihood.py
   :language: python
   :caption: examples/example_anomaly_likelihood.py

It prints:

.. code-block:: text

   22 raw scores are at least 0.99
   likelihood alerts at [549, 2620, 4001], the anomaly starts at 4000

Flag anomalies with a dynamic threshold
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores the telemetry value of a SMAP channel with the median absolute deviation. Then it applies the nonparametric dynamic threshold of Telemanom, which outputs 0 for a nominal point and the score of the anomalous sequence for a flagged point. See :doc:`guides/alerts`.

.. literalinclude:: ../examples/example_dynamic_threshold.py
   :language: python
   :caption: examples/example_dynamic_threshold.py

It prints:

.. code-block:: text

   Flagged points: 37, of which in an anomaly range: 25
   AUROC: 0.646

Label scores with a running quantile
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores the cardio dataset with LODA. Then it labels each score 1 if the score is at least the 0.9 quantile of the previous scores, and 0 otherwise. See :doc:`guides/alerts`.

.. literalinclude:: ../examples/example_quantile_filter.py
   :language: python
   :caption: examples/example_quantile_filter.py

It prints:

.. code-block:: text

   Precision: 0.338, recall: 0.597

Plot the alerts
~~~~~~~~~~~~~~~

This script calibrates the scores of LODA on a synthetic stream. Then it plots the features, the calibrated scores with the threshold, and the alerts against the labels. It needs matplotlib, which PySAD does not install. See :doc:`guides/alerts`.

.. literalinclude:: ../examples/example_plot_stream.py
   :language: python
   :caption: examples/example_plot_stream.py

.. _examples-detectors:

Time series and specialized detectors
-------------------------------------

Detect anomalies in seasonal series, subsequences, change points, timestamped streams, graphs, and feature attributions; see :doc:`guides/seasonal` and :doc:`detectors`.

Find anomalies in a seasonal series
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script compares Seasonal ESD and Seasonal Hybrid ESD on a series with a daily cycle. See :doc:`guides/seasonal`.

.. literalinclude:: ../examples/example_seasonal_esd.py
   :language: python
   :caption: examples/example_seasonal_esd.py

It prints:

.. code-block:: text

   SeasonalESD flagged [150, 260, 340], true anomalies [150, 260, 340]
   SeasonalHybridESD flagged [150, 260, 340], true anomalies [150, 260, 340]

Both variants find the three spikes and flag no normal values. :doc:`guides/seasonal` explains when to use each variant.

Detect an outage with Holt-Winters forecasting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script finds a 12-hour drop in a series with a daily cycle with :class:`~pysad.models.HoltWinters`. The model forecasts each value from a baseline, a trend and a seasonal cycle. A value is a violation if it falls outside a band of two seasonal deviations around its forecast. A failure is at least 7 violations among the last 9 values.

.. literalinclude:: ../examples/example_holt_winters.py
   :language: python
   :caption: examples/example_holt_winters.py

It prints:

.. code-block:: text

   Failures from 606 to 625, outage at [600, 612)

The first failure is the 7th value of the outage. The failures go on after the outage ends, because the baseline learned part of the drop, so the normal values are above their forecasts until the baseline adapts again.

Remove a trend and a cycle with OneShotSTL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script removes the trend and the daily cycle of a series with :class:`~pysad.transform.preprocessing.OneShotSTL`. Then :class:`~pysad.models.StandardAbsoluteDeviation` scores the residuals. The level of the series jumps halfway through. See :doc:`guides/seasonal`.

.. literalinclude:: ../examples/example_one_shot_stl.py
   :language: python
   :caption: examples/example_one_shot_stl.py

It prints:

.. code-block:: text

   AUROC: 0.990

Score spikes with the spectral residual
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores a seasonal series with spikes with :class:`~pysad.models.SpectralResidual`. For each value, the model appends estimated values after the window that ends with it. It then scores the value by its saliency in the spectral residual of the window, relative to the saliency of the values before it.

.. literalinclude:: ../examples/example_spectral_residual.py
   :language: python
   :caption: examples/example_spectral_residual.py

It prints:

.. code-block:: text

   AUROC: 0.856

Find an unusual shape with the matrix profile
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores a sine series with :class:`~pysad.models.MatrixProfile`. One cycle has twice the frequency, but each of its values is in the normal range. The subsequence that ends at a value gets a high score if no earlier subsequence has a similar shape.

.. literalinclude:: ../examples/example_matrix_profile.py
   :language: python
   :caption: examples/example_matrix_profile.py

It prints:

.. code-block:: text

   Highest score at 1237, anomalous cycle at [1200, 1250)

Find a change point with ChangeFinder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script finds a level shift in a noisy series with ChangeFinder. ChangeFinder learns an autoregressive model of the series online and scores each value by its negative log-likelihood under the model. A second model learns the moving average of these scores, and its smoothed scores are the change point scores.

.. literalinclude:: ../examples/example_change_finder.py
   :language: python
   :caption: examples/example_change_finder.py

It prints:

.. code-block:: text

   Highest change point score at 604, level shift at 600

Detect anomalies in a timestamped series with HTM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script runs HTM, the detector of Numenta in NAB, on the New York City taxi series of NAB. HTM takes each point with its timestamp and learns the sequence of the values and of the times of day. It scores each point by the anomaly likelihood of the fraction of its active columns that it did not predict.

.. literalinclude:: ../examples/example_htm.py
   :language: python
   :caption: examples/example_htm.py

It prints:

.. code-block:: text

   15 alerts, 3 of them in the 5 anomaly windows

Explain an anomaly with LODA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script shifts two features of a point and asks :class:`~pysad.models.LODA` which features make the point anomalous. For each feature, :meth:`~pysad.models.LODA.explain_partial` compares the projections that use the feature with the projections that do not.

.. literalinclude:: ../examples/example_loda_explanation.py
   :language: python
   :caption: examples/example_loda_explanation.py

It prints:

.. code-block:: text

   Score: 2.81
   Features by contribution: [2, 5, 0, 1, 4, 3, 7, 6]

Calibrate on normal data with MemStream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MemStream trains a denoising autoencoder on a small normal calibration block, then scores each new point against its bounded memory of accepted encodings. The calibration block must be normal; the labels are used here only to select that block. Monitoring starts after the calibration segment.

.. literalinclude:: ../examples/example_memstream.py
   :language: python
   :caption: examples/example_memstream.py

It prints:

.. code-block:: text

   AUROC: 0.766

Detect a burst of graph edges
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores a small, reproducible edge stream with :class:`~pysad.models.MIDAS`. Each row is ``[source, destination]``, where the two integers identify the nodes of a directed edge. Keep the same ID for a node throughout the stream; these values are categorical identifiers.

``tick_size=4`` groups every four consecutive edges into one tick. PySAD uses edge counts to define ticks, so no timestamp column is needed. The first 20 ticks contain each of four edges once. The final tick repeats the edge ``[0, 1]`` four times, creating a burst. The fixed ``random_state`` makes the sketch hashes reproducible.

.. literalinclude:: ../examples/example_midas.py
   :language: python
   :caption: examples/example_midas.py

It prints:

.. code-block:: text

   Maximum regular score: 0.000
   Last burst edge score: 7.500

Higher scores mean more anomalous edges. As the repeated edge accumulates within the final tick, its score rises above the regular scores. All edges in the first tick score zero because MIDAS needs an earlier tick for comparison.

Detect bursts in a multi-aspect stream with MStream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores the http connections of KDD Cup 1999 in time order with MStream. MStream counts the records in buckets of each feature and of the whole record. A record scores high when its buckets hold many more records in the current time tick than in an average earlier tick, as in a burst of similar connections.

.. literalinclude:: ../examples/example_mstream.py
   :language: python
   :caption: examples/example_mstream.py

It prints:

.. code-block:: text

   AUROC: 0.992

.. _examples-evaluation:

Evaluation and benchmarking
---------------------------

Measure detectors prequentially, track rolling windows, export reports, and benchmark custom models; see :doc:`guides/evaluate`.

Evaluate with several metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script runs :func:`~pysad.evaluation.evaluate_stream` once and gets four metrics. The function scores each point before the detector learns from it.

.. literalinclude:: ../examples/example_evaluate_stream.py
   :language: python
   :caption: examples/example_evaluate_stream.py

It prints:

.. code-block:: text

   AUROC: 0.768
   AUPR: 0.489
   F1: 0.252
   Windowed AUROC: 0.756

Evaluate over a rolling window
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script wraps :class:`~pysad.evaluation.RecallMetric` in :class:`~pysad.evaluation.RollingMetric` to track recall over only the 100 most recent labeled instances. See :doc:`guides/evaluate`.

.. literalinclude:: ../examples/example_rolling_metric.py
   :language: python
   :caption: examples/example_rolling_metric.py

It prints:

.. code-block:: text

   Empty window: None
   Recall over the last 100 instances: 0.000

Evaluate and export a report (ADTK migration)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ADTK validates a whole series and runs ``fit_detect`` on it, then summarizes anomalies after the run. PySAD scores each point when it arrives, then learns from it, and evaluates prequentially with :func:`~pysad.evaluation.evaluate_stream`. This script shows the PySAD equivalent of ADTK's ``summarize_anomalies``: score a stream with several metrics and export the results with :func:`~pysad.evaluation.export_report`.

.. literalinclude:: ../examples/example_migrate_adtk.py
   :language: python
   :caption: examples/example_migrate_adtk.py

It prints:

.. code-block:: text

   AUROC: 0.936
   AUPR: 0.610

Benchmark a custom model
~~~~~~~~~~~~~~~~~~~~~~~~

This script defines a custom streaming detector as a subclass of :class:`~pysad.core.BaseModel` and runs it through the benchmark runner. The runner loads the detector from ``path.py:ClassName`` with ``--custom`` and scores it on the datasets whose part matches its input kind. See :doc:`/benchmarks/run` for the full usage, including the constructor arguments the runner fills in automatically.

.. literalinclude:: ../examples/example_custom_model_benchmark.py
   :language: python
   :caption: examples/example_custom_model_benchmark.py

.. _examples-statistics:

Statistics and drift detection
------------------------------

Track running summaries, mergeable sketches, periodicity, and concept drift meters; see :doc:`guides/statistics`.

Track running statistics
~~~~~~~~~~~~~~~~~~~~~~~~

This script tracks the mean, the variance and the 99th percentile of a stream. Running statistics update with each new value.

.. literalinclude:: ../examples/example_statistics.py
   :language: python
   :caption: examples/example_statistics.py

It prints:

.. code-block:: text

   mean: -0.048, standard deviation: 0.977
   99th percentile: 2.248 (exact: 2.227)

Merge quantile sketches across partitions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script builds a :class:`~pysad.statistics.DDSketchMeter` on each partition of a stream and merges them into one summary without replaying observations.

.. literalinclude:: ../examples/example_ddsketch_merge.py
   :language: python
   :caption: examples/example_ddsketch_merge.py

It prints:

.. code-block:: text

   Observations: 10000
   99th percentile: 102.525 (exact: 101.771)

Estimate a stream period online
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script estimates the period of a sine stream online using :class:`~pysad.statistics.OnlinePeriodicityMeter`.

.. literalinclude:: ../examples/example_online_periodicity_meter.py
   :language: python
   :caption: examples/example_online_periodicity_meter.py

It prints:

.. code-block:: text

   estimated period: 24 (true period: 24)

Track the mean with an adaptive window
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script streams 1,000 values with mean 0.25 followed by 1,000 values with mean 0.75. It updates :class:`~pysad.statistics.ADWINMeter` directly. ADWIN assumes values in [0, 1], so this example uses uniform samples within that range. For values in a known range ``[a, b]``, use ``(value - a) / (b - a)`` before each update.

.. literalinclude:: ../examples/example_adwin.py
   :language: python
   :caption: examples/example_adwin.py

The mean changes at index 1000. The first drift occurs at index 1020, when the window shrinks to 381 values. Later updates can shrink the window again as ADWIN removes older values. The script ends with:

.. code-block:: text

   Final window size 992, mean 0.740

``drift_detected`` reports whether the last update shrank the window. ``width`` gives the number of values in the current window, and ``get()`` returns their mean. ADWIN selects its own window, so call ``update`` directly without ``remove`` or :class:`~pysad.statistics.RunningStatistic`.

Detect a change in the mean
~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script streams 500 values with mean 0 followed by 500 values with mean 1. It updates :class:`~pysad.statistics.PageHinkleyMeter` directly and raises an alarm when its two-sided cumulative statistic exceeds a fixed threshold. The ``delta`` parameter discounts small deviations; the threshold controls when the accumulated evidence triggers an alarm.

.. literalinclude:: ../examples/example_page_hinkley.py
   :language: python
   :caption: examples/example_page_hinkley.py

It prints:

.. code-block:: text

   First change detected at index 549 (zero-based)

The mean changes at index 500; the alarm follows once enough evidence accumulates. This meter uses the full stream history and cannot remove observations, so it cannot be wrapped in :class:`~pysad.statistics.RunningStatistic`.

Detect a drift with Hoeffding's bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script streams 1,000 bits with an error rate of 0.2 followed by 1,000 bits with an error rate of 0.5. It updates :class:`~pysad.statistics.HDDMAMeter` and :class:`~pysad.statistics.HDDMWMeter` directly and stops at the first drift. A warning reports a possible drift with a weaker test. Both meters assume that each value is in [0, 1], so they need no threshold.

.. literalinclude:: ../examples/example_hddm.py
   :language: python
   :caption: examples/example_hddm.py

It prints:

.. code-block:: text

   HDDMAMeter: warning at index 1010, drift at index 1011 (zero-based)
   HDDMWMeter: warning at index 1010, drift at index 1014 (zero-based)

The rate changes at index 1000. :class:`~pysad.statistics.HDDMAMeter` compares plain averages, and :class:`~pysad.statistics.HDDMWMeter` compares exponentially weighted averages. After a drift, the next update forgets the earlier values.

Detect a change in the distribution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script streams 1000 values with standard deviation 1 followed by 1000 values with standard deviation 10. Both parts have mean 0, so a meter that tracks the mean does not see the change. :class:`~pysad.statistics.KSWINMeter` compares the newest values of its sliding window with a random sample of the older values by the Kolmogorov-Smirnov test, and sets ``drift_detected`` when the two distributions differ.

.. literalinclude:: ../examples/example_kswin.py
   :language: python
   :caption: examples/example_kswin.py

It prints:

.. code-block:: text

   Drift detected at index 1102 (zero-based), distance 0.60

The spread changes at index 1000. After a drift, the window keeps only its newest values, so the next test compares values of the new distribution only.

.. _examples-data:

Data sources and streamers
--------------------------

Read CSV files, pandas or Polars DataFrames, 1-D series, benchmark datasets, and adversarial streams; see :doc:`guides/stream_data`.

Stream a CSV file
~~~~~~~~~~~~~~~~~

This script streams rows from a CSV file with :class:`~pysad.utils.CSVStreamer`, selecting numeric feature columns and a separate label column.

.. literalinclude:: ../examples/example_csv_streamer.py
   :language: python
   :caption: examples/example_csv_streamer.py

It prints:

.. code-block:: text

   label=0 score=0.0000
   label=0 score=0.0000
   label=0 score=0.7619
   label=1 score=1.5351

Stream a pandas DataFrame
~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores the rows of a DataFrame with a time index. Then it prints the timestamps with the highest scores.

.. literalinclude:: ../examples/example_pandas_streamer.py
   :language: python
   :caption: examples/example_pandas_streamer.py

It prints:

.. code-block:: text

   Highest-scoring anomaly alerts:
   2025-01-01T11:10:00 score=5.8440
   2025-01-01T12:00:00 score=5.8106
   2025-01-01T10:20:00 score=4.8580
   2025-01-01T11:58:00 score=4.2457
   2025-01-01T11:05:00 score=4.2420

Stream a Polars DataFrame
~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores the rows of a Polars DataFrame. It keeps the timestamps in a column outside the features. Then it prints the timestamps with the highest scores.

.. literalinclude:: ../examples/example_polars_streamer.py
   :language: python
   :caption: examples/example_polars_streamer.py

It prints:

.. code-block:: text

   Highest-scoring anomaly alerts:
   2025-01-01T11:10:00 score=5.8440
   2025-01-01T12:00:00 score=5.8106
   2025-01-01T10:20:00 score=4.8580
   2025-01-01T11:58:00 score=4.2457
   2025-01-01T11:05:00 score=4.2420

Integrate a one-dimensional stream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script uses one feature per point. It scores each point before the update and calibrates the raw score. See :ref:`one-dimensional-stream` for input shapes and feature bounds.

.. literalinclude:: ../examples/example_one_dimensional_integration.py
   :language: python
   :caption: examples/example_one_dimensional_integration.py

It prints:

.. code-block:: text

   20 alerts after warm-up

Load credit-card fraud transactions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script loads OpenML 1597 through the shared dataset cache and streams the first five transactions in their original time order. ``Class`` is separate from the 30 features. See :doc:`guides/stream_data` for the source and dataset license.

.. literalinclude:: ../examples/example_creditcard.py
   :language: python
   :caption: examples/example_creditcard.py

It prints:

.. code-block:: text

   Transactions: 284807, features: 30, frauds: 492
   Time: 0, amount: 149.62, fraud: 0
   Time: 0, amount: 2.69, fraud: 0
   Time: 1, amount: 378.66, fraud: 0
   Time: 1, amount: 123.50, fraud: 0
   Time: 2, amount: 69.99, fraud: 0

Load a NASA SMAP or MSL telemetry channel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script loads the test half of a SMAP satellite channel and of an MSL rover channel from the NASA telemetry of Telemanom, then scores each point in its original time order. The labels come from the labeled anomaly ranges of Telemanom, where points in an anomaly range have the label 1. SMAP has 54 channels with 25 features, and MSL has 27 channels with 55 features.

.. literalinclude:: ../examples/example_smap_msl.py
   :language: python
   :caption: examples/example_smap_msl.py

It prints:

.. code-block:: text

   SMAP P-1: points=8505, features=25, anomalies=751
   MSL M-1: points=2277, features=55, anomalies=1141

Load an SMD machine stream
~~~~~~~~~~~~~~~~~~~~~~~~~~

This script loads the test half of machine 1 of group 1 of the Server Machine Dataset (SMD) and streams each point in its original time order. SMD has 28 machines across three groups, each point has 38 features, and one point arrives per minute.

.. literalinclude:: ../examples/example_smd.py
   :language: python
   :caption: examples/example_smd.py

It prints:

.. code-block:: text

   Points: 28479, features: 38, anomalies: 2694

Score adversarial stream generators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script measures detector resilience on adversarial streams built with :class:`~pysad.transform.stream_generators.SlowPoisonStream` and :class:`~pysad.transform.stream_generators.StealthBurstStream`.

.. literalinclude:: ../examples/example_stream_generators.py
   :language: python
   :caption: examples/example_stream_generators.py

It prints:

.. code-block:: text

   slow poison: AUROC 0.989
   stealth burst: AUROC 0.865

.. _examples-integrations:

Integrations and streaming engines
----------------------------------

Connect PySAD with PyOD, River, scikit-learn, Kafka/Redpanda, and Bytewax; see :doc:`guides/pyod` and :doc:`guides/streaming_engines`.

Run a PyOD model
~~~~~~~~~~~~~~~~

This script runs a batch Isolation Forest on a sliding window (the most recent points). A batch detector needs all of its data before it can score. See :doc:`guides/pyod`.

.. literalinclude:: ../examples/example_pyod_integration.py
   :language: python
   :caption: examples/example_pyod_integration.py

It prints:

.. code-block:: text

   AUROC: 0.813

Fit a PyOD model once
~~~~~~~~~~~~~~~~~~~~~

This script fits a batch KNN on the first 100 points, then only scores the rest of the stream. The model does not learn from the stream. See :doc:`guides/pyod`.

.. literalinclude:: ../examples/example_one_fit_model.py
   :language: python
   :caption: examples/example_one_fit_model.py

It prints:

.. code-block:: text

   AUROC: 0.857

Use a River pipeline
~~~~~~~~~~~~~~~~~~~~

This script puts a PySAD detector after a River scaler. It scores each dictionary before learning from it. See :doc:`guides/pipelines` for the fixed feature mapping.

.. literalinclude:: ../examples/example_river_pipeline.py
   :language: python
   :caption: examples/example_river_pipeline.py

It prints:

.. code-block:: text

   AUROC: 0.757

Score forecast errors of a River forecaster
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This script scores a seasonal series with spikes with :class:`~pysad.integrations.PredictiveAnomalyDetector`. A River ``SNARIMAX`` forecaster predicts each value from the last 24 values, and the score is the absolute error of the forecast.

.. literalinclude:: ../examples/example_predictive_anomaly_detector.py
   :language: python
   :caption: examples/example_predictive_anomaly_detector.py

It prints:

.. code-block:: text

   AUROC: 1.000

Use a scikit-learn pipeline
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fit the scaler and PySAD model on historical data before wrapping them. Batch scoring leaves the model unchanged. Lower ``score_samples`` values mean more anomalous instances. The threshold uses PySAD score units. ``predict`` returns -1 above the threshold and 1 at or below it.

.. literalinclude:: ../examples/example_sklearn_pipeline.py
   :language: python
   :caption: examples/example_sklearn_pipeline.py

Consume from Kafka or Redpanda with checkpointing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This recipe shows a streaming anomaly detection worker that consumes JSON messages from a Kafka or Redpanda topic, scores each point with LODA before learning from it, and periodically checkpoints the model state to disk using pickle (zero external dependencies). It resumes from the latest checkpoint on restart. If Kafka is not available, it falls back to a synthetic stream so it runs anywhere for demonstration.

.. literalinclude:: ../examples/example_kafka_consumer.py
   :language: python
   :caption: examples/example_kafka_consumer.py

It prints (when Kafka is unavailable and the synthetic fallback runs):

.. code-block:: text

   No checkpoint found, starting fresh.
   Kafka not available (confluent-kafka not installed or brokers unreachable).
   Running synthetic stream with 1000 points...
     [100] score=1.6280 label=0 AUROC=N/A (single class so far)
     [200] score=1.6046 label=0 AUROC=N/A (single class so far)
     [300] score=2.2207 label=0 AUROC=N/A (single class so far)
     [400] score=1.5719 label=0 AUROC=0.989
     [500] score=1.8456 label=1 AUROC=0.753
     [600] score=1.4624 label=0 AUROC=0.819
     [700] score=3.2501 label=1 AUROC=0.818
     [800] score=1.8571 label=0 AUROC=0.835
     [900] score=2.1205 label=0 AUROC=0.837
   [1000] score=2.1387 label=0 AUROC=0.839
    Finished synthetic stream. Final AUROC: 0.839

Run a detector inside a Bytewax dataflow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This recipe runs a PySAD detector inside a Bytewax dataflow. Bytewax routes each string key to its own state, so the recipe keeps one detector per source key and scores each point before learning from it. Bytewax is not a PySAD dependency; install it in your application environment to run the dataflow. If it is not installed, the script falls back to a synthetic stream so it runs anywhere for demonstration.

.. literalinclude:: ../examples/example_bytewax.py
   :language: python
   :caption: examples/example_bytewax.py

It prints (when bytewax is unavailable and the synthetic fallback runs):

.. code-block:: text

   bytewax is not installed; running a synthetic stream instead.
   Install bytewax in your application environment to run the dataflow recipe.
     [100] score=0.8449 label=0 AUROC=N/A (single class so far)
     [200] score=0.8806 label=0 AUROC=0.978
     [300] score=0.8660 label=0 AUROC=0.977
     [400] score=0.9052 label=0 AUROC=0.980
     [500] score=1.3779 label=1 AUROC=0.842
     [600] score=0.6683 label=0 AUROC=0.855
   Finished synthetic stream. Points: 600, keys: 3, Final AUROC: 0.855

.. auto-examples::
