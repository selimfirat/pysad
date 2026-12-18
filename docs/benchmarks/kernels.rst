Optional Rust kernels (``pysad[kernels]``)
==========================================

PySAD ships optional compiled Rust kernels through the ``pysad[kernels]`` extra (``pysad_kernels >= 0.2.0``). When installed, PySAD dispatches core scoring, tree routing, window maintenance, and state updates to native Rust code while preserving NumPy array interfaces and identical class constructors.

.. code-block:: console

   $ pip install "pysad[kernels]"

Covered components
------------------

The extension provides 89 Rust engines spanning 63 streaming detectors and 27 preprocessing, projection, log-parsing, postprocessing, calibration, drift-monitoring, and metric components (62 detector engines, with :class:`~pysad.models.SeasonalESD` and :class:`~pysad.models.SeasonalHybridESD` sharing a backend engine):

- **43 multivariate ODDS detectors**: :class:`~pysad.models.ABSAD`, :class:`~pysad.models.ADeMS`, :class:`~pysad.models.AnyOut`, :class:`~pysad.models.ApproxStorm`, :class:`~pysad.models.CostSensitiveStreamModel`, :class:`~pysad.models.CPOD`, :class:`~pysad.models.D3`, :class:`~pysad.models.DenStream`, :class:`~pysad.models.DILOF`, :class:`~pysad.models.ExactStorm`, :class:`~pysad.models.EXPoSE`, :class:`~pysad.models.FeedbackHST`, :class:`~pysad.models.FRAHST`, :class:`~pysad.models.GNGA`, :class:`~pysad.models.HalfSpaceTrees`, :class:`~pysad.models.IDKS`, :class:`~pysad.models.IncrementalLOF`, :class:`~pysad.models.Inqmad`, :class:`~pysad.models.KELOS`, :class:`~pysad.models.KitNet`, :class:`~pysad.models.LocalOutlierProbability`, :class:`~pysad.models.LODA`, :class:`~pysad.models.MCOD`, :class:`~pysad.models.MemStream`, :class:`~pysad.models.MiLOF`, :class:`~pysad.models.MStream`, :class:`~pysad.models.NETS`, :class:`~pysad.models.OnlineIsolationForest`, :class:`~pysad.models.OnlineKMeans`, :class:`~pysad.models.OnlineOneClassSVM`, :class:`~pysad.models.PCBIsolationForest`, :class:`~pysad.models.RobustRandomCutForest`, :class:`~pysad.models.RSForest`, :class:`~pysad.models.RSHash`, :class:`~pysad.models.SDOstream`, :class:`~pysad.models.SmartSifter`, :class:`~pysad.models.STARE`, :class:`~pysad.models.StreamingRHF`, :class:`~pysad.models.StreamKMPlusPlus`, :class:`~pysad.models.TEDA`, :class:`~pysad.models.ThreshLEAP`, :class:`~pysad.models.xStream`, and :class:`~pysad.models.ZeroShotEmbeddingDetector`.
- **20 univariate, timestamped, and edge-stream detectors**: :class:`~pysad.models.ChangeFinder`, :class:`~pysad.models.DAMP`, :class:`~pysad.models.FluxEV`, :class:`~pysad.models.HoltWinters`, :class:`~pysad.models.HTM`, :class:`~pysad.models.KNNCAD`, :class:`~pysad.models.LocalPolynomialDetector`, :class:`~pysad.models.MatrixProfile`, :class:`~pysad.models.MedianAbsoluteDeviation`, :class:`~pysad.models.MIDAS`, :class:`~pysad.models.OeSNNUAD`, :class:`~pysad.models.PEWMA`, :class:`~pysad.models.RelativeEntropy`, :class:`~pysad.models.SAND`, :class:`~pysad.models.SeasonalESD`, :class:`~pysad.models.SeasonalHybridESD`, :class:`~pysad.models.SedanSpot`, :class:`~pysad.models.SpectralResidual`, :class:`~pysad.models.StandardAbsoluteDeviation`, and :class:`~pysad.models.StreamingAutoregressiveDetector`.
- **Transforms, projectors, postprocessors, calibrators, drift meters, and metrics**: preprocessors and projectors (:class:`~pysad.transform.preprocessing.InstanceStandardScaler`, :class:`~pysad.transform.preprocessing.InstanceUnitNormScaler`, :class:`~pysad.transform.preprocessing.MinMaxScaler`, :class:`~pysad.transform.preprocessing.OneShotSTL`, :class:`~pysad.transform.preprocessing.SeasonalTrendDecomposer`, :class:`~pysad.transform.preprocessing.ShingleTransformer`, :class:`~pysad.transform.preprocessing.StandardScaler`, :class:`~pysad.transform.projection.StreamhashProjector`), :class:`~pysad.transform.preprocessing.DrainLogParser`, postprocessors and dynamic filters (:class:`~pysad.transform.postprocessing.AveragePostprocessor`, :class:`~pysad.transform.postprocessing.MaxPostprocessor`, :class:`~pysad.transform.postprocessing.MedianPostprocessor`, :class:`~pysad.transform.postprocessing.NonparametricDynamicThresholdPostprocessor`, :class:`~pysad.transform.postprocessing.QuantileFilter`, :class:`~pysad.transform.postprocessing.ThresholdFilter`, :class:`~pysad.transform.postprocessing.ZScorePostprocessor`), probability calibrators (:class:`~pysad.transform.probability_calibration.AnomalyLikelihoodProbabilityCalibrator`, :class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator`, :class:`~pysad.transform.probability_calibration.ConformalTSFMCalibrator`, :class:`~pysad.transform.probability_calibration.GaussianTailProbabilityCalibrator`, :class:`~pysad.transform.probability_calibration.SPOTProbabilityCalibrator`), drift meters (:class:`~pysad.statistics.ADWINMeter`, :class:`~pysad.statistics.DDMMeter`, :class:`~pysad.statistics.EDDMMeter`, :class:`~pysad.statistics.PageHinkleyMeter`), :class:`~pysad.evaluation.TimeDecayedAUROCMetric`, and :class:`~pysad.evaluation.WindowedMetric`.
- **Fused composite execution**: :class:`~pysad.models.StreamPipeline`, :class:`~pysad.models.ModelEnsemble`, and :class:`~pysad.models.DriftAdaptiveDetector` execute supported components inside a single native boundary per batch or point without per-stage Python transitions, and :func:`~pysad.utils.run_multi_stream_fit_score` parallelizes independent streams across threads with Rayon.

Backend selection and fallback
------------------------------

PySAD does not require ``pysad_kernels`` at runtime. Without the extension, all components fall back transparently to pure Python and NumPy, and pickled detectors remain portable across environments with and without Rust kernels.

You can inspect or override backend dispatch globally, per scope, or via the ``PYSAD_BACKEND`` environment variable (``"auto"``, ``"rust"``, ``"python"``, or ``"verify"``):

.. code-block:: python

   import pysad

   print(pysad.get_backend())  # "auto" (default: uses Rust engines when importable)
   pysad.set_backend("python")  # force pure-Python execution globally

   with pysad.use_backend("rust"):
       ...  # require native kernels within this block

Setting ``PYSAD_BACKEND=verify`` runs both implementations on supported calls and checks numerical agreement within tolerance.

Running local kernel benchmarks
-------------------------------

To time pure-Python vs Rust per-point (``fit_score_partial``) and batch (``fit_score`` / ``fit_transform``) throughput across all accelerated components:

.. code-block:: console

   $ python benchmarks/bench_rust_kernels.py --repeats 3
   $ python benchmarks/bench_detector_paths.py --detectors all --points 10000 --repeats 3
   $ python benchmarks/bench_detector_paths.py --numpy-only --detectors LODA,StreamKMPlusPlus

Measured results
----------------

On an Apple Silicon host (macOS arm64, Python 3.13.2, NumPy 2.2.6, ``benchmarks/bench_rust_kernels.py --repeats 3`` across 2,000-point streams, or 500-point streams for quadratic detectors), Rust kernels yield an **11.49x median per-point speedup** and **32.77x median batch speedup** over pure Python:

.. list-table::
   :header-rows: 1
   :widths: 44 10 23 23

   * - Component
     - N
     - Partial Rust
     - Batch Rust
   * - :class:`~pysad.models.LODA`
     - 2,000
     - 1.08M/s (28.1x)
     - 2.68M/s (66.3x)
   * - :class:`~pysad.models.HalfSpaceTrees`
     - 2,000
     - 468k/s (8.6x)
     - 665k/s (13.0x)
   * - :class:`~pysad.models.RobustRandomCutForest`
     - 500
     - 119k/s (79.4x)
     - 133k/s (87.5x)
   * - :class:`~pysad.models.StreamKMPlusPlus`
     - 500
     - 38.8k/s (44.9x)
     - 40.3k/s (47.3x)
   * - :class:`~pysad.models.RSHash`
     - 2,000
     - 611k/s (36.4x)
     - 981k/s (56.8x)
   * - :class:`~pysad.models.ExactStorm`
     - 2,000
     - 1.38M/s (11.5x)
     - 5.35M/s (39.4x)
   * - :class:`~pysad.models.AnyOut`
     - 2,000
     - 1.17M/s (55.9x)
     - 3.15M/s (147.1x)
   * - :class:`~pysad.models.D3`
     - 2,000
     - 1.02M/s (25.4x)
     - 2.45M/s (57.2x)
   * - :class:`~pysad.models.MCOD`
     - 2,000
     - 1.08M/s (15.8x)
     - 2.52M/s (33.8x)
   * - :class:`~pysad.models.DAMP`
     - 2,000
     - 1.08M/s (64.7x)
     - 2.74M/s (161.1x)
   * - :class:`~pysad.models.OeSNNUAD`
     - 2,000
     - 714k/s (30.3x)
     - 1.24M/s (52.3x)
   * - :class:`~pysad.models.ChangeFinder`
     - 2,000
     - 1.67M/s (51.0x)
     - 11.84M/s (352.9x)
   * - :class:`~pysad.models.StreamingAutoregressiveDetector`
     - 2,000
     - 1.84M/s (26.4x)
     - 31.79M/s (446.1x)
   * - :class:`~pysad.transform.preprocessing.OneShotSTL`
     - 2,000
     - 777k/s (135.4x)
     - 1.80M/s (313.4x)
   * - :class:`~pysad.transform.preprocessing.MinMaxScaler`
     - 2,000
     - 2.47M/s (8.6x)
     - 73.39M/s (262.3x)
   * - :class:`~pysad.transform.postprocessing.QuantileFilter`
     - 2,000
     - 10.20M/s (10.5x)
     - 112.15M/s (121.5x)
   * - :class:`~pysad.transform.postprocessing.NonparametricDynamicThresholdPostprocessor`
     - 2,000
     - 2.84M/s (27.6x)
     - 4.71M/s (46.4x)
   * - :class:`~pysad.transform.probability_calibration.ConformalTSFMCalibrator`
     - 2,000
     - 5.32M/s (20.7x)
     - 12.36M/s (46.6x)
   * - ``Pipeline[OneShotSTL|DAMP|Conformal]``
     - 2,000
     - 327k/s (81.5x)
     - 824k/s (198.5x)
   * - ``ModelEnsemble[LODA & xStream & RRCF]``
     - 500
     -
     - 127k/s (99.0x)
   * - ``Rayon 8-stream ExactStorm``
     - 16,000
     -
     - 14.93M/s (107.7x)

Across the 17-dataset ODDS prequential benchmark (``benchmarks/results/summary.csv``, ``pysad[kernels]`` active across 43 of 44 ODDS detectors, with overall benchmark median throughput at **55.2k points/s**), median per-point latencies reach **0.001 ms** for ``DenStream``, ``CostSensitiveStreamModel``, and ``ZeroShotEmbeddingDetector``, **0.002 ms** for ``LODA`` and ``OnlineKMeans``, **0.003 ms** for ``TEDA``, **0.004 ms** for ``AnyOut``, **0.005 ms** for ``HalfSpaceTrees``, ``KitNet``, and ``ADeMS``, **0.006 ms** for ``LocalOutlierProbability`` and ``OnlineOneClassSVM``, **0.007 ms** for ``RSHash`` and ``FRAHST``, **0.008 ms** for ``ExactStorm``, ``ThreshLEAP``, and ``SmartSifter``, **0.009 ms** for ``MStream``, **0.01 ms** for ``SDOstream``, ``MCOD``, and ``IDKS``, **0.03 ms** for ``GNGA``, **0.07 ms** for ``PCBIsolationForest``, **0.13 ms** for ``ABSAD``, and **0.49 ms** for ``RobustRandomCutForest``. On 1,000,000-point synthetic streams (``benchmarks/memory_stability.py``), ``LODA`` (4.6 s), ``MedianAbsoluteDeviation`` (2.9 s), and ``StandardAbsoluteDeviation`` (2.7 s) maintain **0.05 KiB** max traced memory growth. Across all 64 detectors on 6,000-point streams (``benchmarks/results/memory.csv``), max traced memory growth is **20.3 KiB** (all 63 Rust-accelerated detectors at **0.0 KiB**).

The same Rust core crate (``pysad`` on crates.io) also compiles standalone native binaries for C11/C++20 (distributed via Homebrew and GitHub Releases) and WebAssembly for Node.js and browsers (distributed on npm as ``pysad``). See :doc:`../installation` for language-specific packages.
