.. meta::
   :description: PySAD vs StreamAD for online anomaly detection in Python: compare Python 3.11-3.14 support, probability calibrators, and benchmark AUROC and speed.

PySAD vs StreamAD
=================

`StreamAD <https://github.com/Fengrui-Liu/StreamAD>`_ does anomaly detection on streams. Like PySAD, it learns from one point at a time. Its last release, 0.3.1, is from May 2023. It needs NumPy 1, pandas 1 and statsmodels 0.13.5. This page compares PySAD with StreamAD 0.3.1.

Functions
---------

.. list-table::
   :header-rows: 1
   :stub-columns: 1

   * - Function
     - PySAD
     - StreamAD
   * - Points
     - NumPy arrays of shape ``(num_features,)``
     - NumPy arrays of shape ``(num_features,)``
   * - Learn and score
     - ``fit_partial``, ``score_partial`` and ``fit_score_partial``
     - ``fit_score``, which learns from a point before it scores the point, unless ``score_first=True``
   * - Streaming detectors
     - See :doc:`../detectors`
     - 6 multivariate: ``HSTreeDetector``, ``LodaDetector``, ``OCSVMDetector``, ``RShashDetector``, ``RrcfDetector`` and ``xStreamDetector``. 7 univariate: ``KNNDetector``, ``MadDetector``, ``SArimaDetector``, ``SRDetector``, ``SpotDetector``, ``ZScoreDetector`` and ``ZSpotDetector``
   * - Batch detectors
     - Every PyOD detector, through :class:`~pysad.integrations.ReferenceWindowModel` and :class:`~pysad.integrations.OneFitModel`
     - None
   * - Transformers
     - Scalers, shingles and seasonal decomposition
     - ``detrend=True`` in each detector, which subtracts the mean of the last points
   * - Projectors
     - Gaussian, sparse and StreamHash random projections
     - None
   * - Score ensemblers
     - 5 rules, for example the average and the maximum of the scores
     - ``WeightEnsemble``, a weighted average, and ``VoteEnsemble``, a majority vote
   * - Score postprocessors
     - Running averages, maximums, medians and z-scores of the scores
     - ``ZScoreCalibrator``, which maps each score to [0, 1] with a running z-score
   * - Scores to labels
     - Probability calibrators, then a threshold on the probability
     - ``TDigestCalibrator``, which gives 1 to a score outside running percentiles of the scores
   * - Probability calibrators
     - Gaussian tail, conformal and SPOT
     - None
   * - Running statistics
     - Meters with ``update`` and ``remove``, see :doc:`../api/statistics`
     - ``StreamStatistic``: the maximum, minimum, mean, standard deviation, sum and variance, of all points or of a window
   * - Stream simulators
     - ``ArrayStreamer``, ``PandasStreamer``, ``PolarsStreamer`` and ``CSVStreamer``
     - ``StreamGenerator``
   * - Evaluation
     - ``evaluate_stream``, with AUROC, AUPR, precision and recall, also on a sliding window
     - Precision, recall and F-score of labels, point by point, by anomaly series, or as in NAB

Both libraries have Half-Space Trees, LODA, RS-Hash, the robust random cut forest, xStream, KNN-CAD, the spectral residual and the median absolute deviation. StreamAD's ``SpotDetector`` applies SPOT to the values of a univariate stream. PySAD applies SPOT to the scores of a detector, in :class:`~pysad.transform.probability_calibration.SPOTProbabilityCalibrator`. PySAD has more detectors, also the batch detectors of PyOD, and probability calibrators.

Results
-------

All detectors run on the |num_datasets| shuffled ODDS datasets of the :doc:`benchmark <../benchmark>` with global NumPy seed 0, scoring each point before fitting (where ``score_first=True`` is supported; ``OCSVMDetector`` and ``RrcfDetector`` learn first and return 0 during the 50-point warm-up) and excluding the first 256 points from metrics. StreamAD's ``HSTreeDetector``, ``RShashDetector``, and ``xStreamDetector`` return mass or counts (higher for normal points), producing AUROC below 0.5 under higher-is-anomalous evaluation. View the sortable table and scatter plot on the `PySAD vs StreamAD tab <https://selimfirat-pysad-benchmark.static.hf.space/?tab=compare&suite=streamad>`_; the underlying CSV is ``benchmarks/results/comparison_streamad.csv``.

To regenerate the tables locally (Python 3.11 or older, C compiler required for ``accumulation-tree``):

.. code-block:: console

   $ pip install -e . --group compare-numpy1
   $ python benchmarks/compare.py

This writes ``benchmarks/results/comparison_streamad.csv`` and ``benchmarks/results/comparison_alibi_detect.csv``.
