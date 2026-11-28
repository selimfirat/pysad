.. meta::
   :description: PySAD vs Alibi Detect for outlier and drift detection: compare point-by-point streaming detectors and drift monitors with batch-oriented detectors.

PySAD vs Alibi Detect
=====================

`Alibi Detect <https://github.com/SeldonIO/alibi-detect>`_ does outlier, adversarial and drift detection, on tabular data, images, text and time series. Most of its outlier detectors learn from a batch of points, then score new batches. Its ``Mahalanobis`` detector learns online: it updates its mean and covariance with each batch that it scores. This page compares PySAD with Alibi Detect 0.13.0.

Functions
---------

.. list-table::
   :header-rows: 1
   :stub-columns: 1

   * - Function
     - PySAD
     - Alibi Detect
   * - Data
     - A stream, one point at a time
     - Batches of points
   * - Learn and score
     - ``fit_partial``, ``score_partial`` and ``fit_score_partial``
     - ``fit``, ``score`` and ``predict``. ``Mahalanobis`` learns in ``score``
   * - Outlier detectors
     - Streaming detectors, see :doc:`../detectors`, and every PyOD detector through a sliding window
     - 10: ``IForest``, ``Mahalanobis`` and ``SpectralResidual``, and 7 that need TensorFlow or Prophet, for example ``OutlierVAE`` and ``OutlierProphet``
   * - Drift detectors
     - Streaming drift meters (:class:`~pysad.statistics.ADWINMeter`, :class:`~pysad.statistics.PageHinkleyMeter`, :class:`~pysad.statistics.KSWINMeter`, DDMs, HDDMs, FHDDMs) and :class:`~pysad.models.DriftAdaptiveDetector`
     - Detectors that compare a batch with reference data, and online detectors, for example ``MMDDriftOnline`` and ``CVMDriftOnline``
   * - Adversarial detectors
     - None
     - ``AdversarialAE`` and ``ModelDistillation``
   * - Transformers and projectors
     - Scalers, shingles, seasonal decomposition and random projections, one point at a time
     - None
   * - Score ensemblers
     - 5 rules, one point at a time
     - None
   * - Score postprocessors
     - Running averages, maximums, medians and z-scores of the scores
     - None
   * - Scores to labels
     - Probability calibrators, then a threshold on the probability
     - ``infer_threshold``, which sets the threshold to a percentile of the scores of a batch, then ``predict``
   * - Evaluation
     - Prequential AUROC, AUPR, precision and recall, also on a sliding window
     - None

Both libraries have an isolation forest and the spectral residual. In PySAD, the isolation forests learn from one point at a time: :class:`~pysad.models.IForestASD` and :class:`~pysad.models.OnlineIsolationForest`. Alibi Detect's ``SpectralResidual`` scores a whole time series, and PySAD's :class:`~pysad.models.SpectralResidual` scores each new value. Use Alibi Detect if you need drift or adversarial detection, or deep learning detectors for images and text. Use PySAD if the points arrive one at a time and the detector must follow the changes of the stream.

Results
-------

All detectors run on the |num_datasets| shuffled ODDS datasets of the :doc:`benchmark <../benchmark>` with seed 0, scoring each point before fitting and excluding the first 256 warm-up points. ``Mahalanobis`` uses its default parameters online with batch size 1. View the sortable comparison table (mean rank, mean AUROC, mean AUPR, and latency per point) and Pareto scatter plot on the `PySAD vs Alibi Detect tab <https://selimfirat-pysad-benchmark.static.hf.space/?tab=compare&suite=alibi_detect>`_; the underlying CSV is ``benchmarks/results/comparison_alibi_detect.csv``.

To regenerate the table locally, follow the steps at the end of :doc:`streamad`.
