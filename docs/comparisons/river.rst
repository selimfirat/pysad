.. meta::
   :description: PySAD vs River for streaming anomaly detection in Python: feature matrix and same-hardware AUROC, AUPR, and latency comparison across 17 ODDS datasets.

PySAD vs River
==============

`River <https://riverml.xyz/>`_ does machine learning on streams: classification, regression, clustering, forecasting, drift detection and anomaly detection. Like PySAD, it learns from one point at a time. This page compares PySAD with River 0.26.1.

Functions
---------

.. list-table::
   :header-rows: 1
   :stub-columns: 1

   * - Function
     - PySAD
     - River
   * - Points
     - NumPy arrays of shape ``(num_features,)``
     - Dictionaries from feature names to values
   * - Learn and score
     - ``fit_partial``, ``score_partial`` and ``fit_score_partial``
     - ``learn_one`` and ``score_one``
   * - Streaming detectors
     - See :doc:`../detectors`
     - 7: ``HalfSpaceTrees``, ``LODA``, ``LocalOutlierFactor``, ``OneClassSVM``, ``GaussianScorer``, ``StandardAbsoluteDeviation`` and ``PredictiveAnomalyDetection``
   * - Batch detectors
     - Every PyOD detector, through :class:`~pysad.integrations.ReferenceWindowModel` and :class:`~pysad.integrations.OneFitModel`
     - None
   * - Transformers
     - Scalers, shingles and seasonal decomposition
     - Scalers, imputers, encoders and feature extraction
   * - Projectors
     - Gaussian, sparse and StreamHash random projections
     - Gaussian and sparse random projections
   * - Score ensemblers
     - 5 rules, for example the average and the maximum of the scores
     - None
   * - Score postprocessors
     - Running averages, maximums, medians and z-scores of the scores, and the dynamic threshold of Telemanom
     - None
   * - Scores to labels
     - :class:`~pysad.transform.postprocessing.ThresholdFilter` and :class:`~pysad.transform.postprocessing.QuantileFilter`, also after a probability calibrator
     - ``ThresholdFilter`` and ``QuantileFilter``
   * - Probability calibrators
     - Gaussian tail, conformal and SPOT
     - None
   * - Prequential evaluation
     - ``evaluate_stream``, with AUROC, AUPR, precision and recall, also on a sliding window
     - ``progressive_val_score``, with an approximate ROC AUC

Both libraries have Half-Space Trees, LODA, an incremental local outlier factor and the standard absolute deviation. PySAD has more detectors for anomaly detection, and also the tools around a detector: ensemblers, postprocessors and calibrators. River has the other tasks of machine learning on streams. Use River if anomaly detection is one step of a larger River pipeline.

:class:`~pysad.transform.postprocessing.QuantileFilter` gives the same labels as River's ``QuantileFilter`` from the seventh score on. It does not decide whether the detector learns from a point with the label 1. The loop in :doc:`../guides/alerts` makes that choice.

Results
-------

All detectors run on the |num_datasets| shuffled ODDS datasets of the :doc:`benchmark <../benchmark>` with seed 0, scoring each point before fitting and excluding the first 256 warm-up points. River detectors use default parameters (timings exclude dictionary conversion). River's ``HalfSpaceTrees`` returns 0 for its first 250 points, and ``OneClassSVM`` runs unscaled without ``RBFSampler``. View the sortable table and scatter plot on the `PySAD vs River tab <https://selimfirat-pysad-benchmark.static.hf.space/?tab=compare&suite=river>`_; the underlying CSV is ``benchmarks/results/comparison_river.csv``.

To regenerate the tables locally on Python 3.11 or newer:

.. code-block:: console

   $ pip install -e . --group compare
   $ python benchmarks/compare.py

This writes ``benchmarks/results/comparison_river.csv``, ``benchmarks/results/comparison_pyod.csv``, and ``benchmarks/results/comparison_capymoa.csv``. To compare PySAD detectors wrapped inside :class:`~pysad.integrations.PySADToRiverAdapter`, run ``benchmarks/compare_river_adapter.py`` (see :doc:`../benchmarks/run`).
