.. meta::
   :description: PySAD vs PyOD: compare native streaming anomaly detectors with PyOD batch detectors running on sliding windows via ReferenceWindowModel across 17 ODDS datasets.

PySAD vs PyOD
=============

`PyOD <https://github.com/yzhao062/pyod>`_ does anomaly detection on batch data. A PyOD detector trains on a whole dataset, then scores new points with what it learned. It does not learn from one point at a time. This page compares PySAD with PyOD 3.6.7.

PySAD does not compete with PyOD. It runs PyOD detectors on streams: :class:`~pysad.integrations.ReferenceWindowModel` trains a PyOD detector on a sliding window of recent points, and :class:`~pysad.integrations.OneFitModel` trains it once on the first points. :doc:`../guides/pyod` shows how.

Functions
---------

.. list-table::
   :header-rows: 1
   :stub-columns: 1

   * - Function
     - PySAD
     - PyOD
   * - Data
     - A stream, one point at a time
     - A dataset, all points at once
   * - Learn and score
     - ``fit_partial``, ``score_partial`` and ``fit_score_partial``
     - ``fit``, ``decision_function`` and ``predict``
   * - Detectors
     - Streaming detectors, see :doc:`../detectors`, and every PyOD detector through a sliding window
     - About 60 batch detectors, also deep learning, graph and time series detectors
   * - Memory
     - Bounded: a window or summary statistics
     - Depends on the detector and the size of the training data
   * - Transformers
     - Scalers, shingles and seasonal decomposition, one point at a time
     - None
   * - Projectors
     - Gaussian, sparse and StreamHash random projections
     - None
   * - Score ensemblers
     - 5 rules, one point at a time
     - The average, maximum, median, AOM and MOA of a score matrix, and ensemble detectors such as LSCP and SUOD
   * - Score postprocessors
     - Running averages, maximums, medians and z-scores of the scores
     - None
   * - Probability calibrators
     - Gaussian tail, conformal and SPOT, updated with each score
     - ``predict_proba`` with the ``linear`` or ``unify`` method, from the training scores
   * - Evaluation
     - Prequential AUROC, AUPR, precision and recall, also on a sliding window
     - ROC AUC and precision at rank n on a test set

Both libraries have LODA, an isolation forest, a local outlier factor and the median absolute deviation. In PySAD, these detectors learn from one point at a time: :class:`~pysad.models.LODA`, :class:`~pysad.models.IForestASD`, :class:`~pysad.models.OnlineIsolationForest`, :class:`~pysad.models.IncrementalLOF` and :class:`~pysad.models.MedianAbsoluteDeviation`. Use PyOD if all your data is available before you train a detector. Use PySAD if the points arrive one at a time and the detector must follow the changes of the stream.

Results
-------

All detectors run on the |num_datasets| shuffled ODDS datasets of the :doc:`benchmark <../benchmark>` with seed 0, scoring each point before fitting and excluding the first 256 warm-up points. PyOD detectors run inside :class:`~pysad.integrations.ReferenceWindowModel` (initial fit on warm-up points, then refit on the latest 1,000 points every 100 steps), so reported timings include refit overhead. View the sortable table and scatter plot on the `PySAD vs PyOD tab <https://selimfirat-pysad-benchmark.static.hf.space/?tab=compare&suite=pyod>`_; the underlying CSV is ``benchmarks/results/comparison_pyod.csv``.

To regenerate the table locally, follow the steps at the end of :doc:`river`.
