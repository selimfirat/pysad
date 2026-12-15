.. meta::
   :description: PySAD vs CapyMOA for streaming anomaly detection: compare PySAD (with optional Rust kernels and no JVM dependency) against Java-backed MOA detectors across 17 ODDS datasets.

PySAD vs CapyMOA
================

`CapyMOA <https://github.com/adaptive-machine-learning/CapyMOA>`_ does machine learning on streams: classification, regression, clustering, drift detection and anomaly detection. It runs the learners of MOA, a Java library, from Python, and it adds learners in Python. Like PySAD, it learns from one point at a time. This page compares PySAD with CapyMOA 0.15.1.

Functions
---------

.. list-table::
   :header-rows: 1
   :stub-columns: 1

   * - Function
     - PySAD
     - CapyMOA
   * - Needs
     - Python
     - Python and Java 9 or newer
   * - Points
     - NumPy arrays of shape ``(num_features,)``
     - ``Instance`` objects of a ``Schema``, for example from ``Instance.from_array``
   * - Learn and score
     - ``fit_partial``, ``score_partial`` and ``fit_score_partial``
     - ``train`` and ``score_instance``
   * - Streaming detectors
     - See :doc:`../detectors`
     - 10: ``AdaptiveIsolationForest``, ``Autoencoder``, ``HalfSpaceTrees``, ``IForestASD``, ``Loda``, ``OnlineIsolationForest``, ``RSHash``, ``RobustRandomCutForest``, ``StreamRHF`` and ``StreamingIsolationForest``
   * - Batch detectors
     - Every PyOD detector, through :class:`~pysad.integrations.ReferenceWindowModel` and :class:`~pysad.integrations.OneFitModel`
     - None
   * - Transformers
     - Scalers, shingles and seasonal decomposition
     - The filters of MOA through ``MOATransformer``, for example normalization and standardization
   * - Projectors
     - Gaussian, sparse and StreamHash random projections
     - Random projections and the hashing trick, as filters of MOA
   * - Score ensemblers
     - 5 rules, for example the average and the maximum of the scores
     - None
   * - Score postprocessors
     - Running averages, maximums, medians and z-scores of the scores
     - None
   * - Probability calibrators
     - Gaussian tail, conformal and SPOT
     - None
   * - Prequential evaluation
     - ``evaluate_stream``, with AUROC, AUPR, precision and recall, also on a sliding window
     - ``prequential_evaluation_anomaly``, with the AUC of MOA, also on windows of points

Both libraries have Half-Space Trees, LODA, RS-Hash, the robust random cut forest, the Online Isolation Forest and IForestASD, an isolation forest on a sliding window. CapyMOA also has two other isolation forests for streams, ``AdaptiveIsolationForest`` and ``StreamingIsolationForest``, and StreamRHF, a forest of random histograms, and an autoencoder. PySAD has more detectors, and also the tools around a detector: ensemblers, postprocessors and calibrators. CapyMOA has the other tasks of machine learning on streams, with the learners of MOA. Use CapyMOA if anomaly detection is one step of a larger CapyMOA or MOA pipeline.

Results
-------

All detectors run on the |num_datasets| shuffled ODDS datasets of the :doc:`benchmark <../benchmark>` with seed 0, scoring each point before fitting and excluding the first 256 warm-up points. CapyMOA detectors use their default parameters (timings exclude ``Instance`` conversion, and ``Autoencoder`` is omitted because it requires PyTorch). CapyMOA's ``HalfSpaceTrees`` returns 0 until its initial 250-point window is full, resulting in an AUROC of 0.500 on small datasets. View the sortable table and scatter plot on the `PySAD vs CapyMOA tab <https://selimfirat-pysad-space.static.hf.space/?tab=compare&suite=capymoa>`_; the underlying CSV is ``benchmarks/results/comparison_capymoa.csv``.

CapyMOA requires Java 9 or newer (``java -version``); on Linux or macOS install OpenJDK and set ``JAVA_HOME`` if multiple JVMs exist, then run the script described at the end of :doc:`river`.
