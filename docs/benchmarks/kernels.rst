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

On an Apple Silicon host (macOS arm64, Python 3.13.2, NumPy 2.2.6, ``benchmarks/bench_rust_kernels.py --repeats 3`` across 2,000-point streams, or 500-point streams for quadratic detectors), Rust kernels yield an **11.01x median per-point speedup** and **31.42x median batch speedup** over pure Python:

.. list-table::
   :header-rows: 1
   :widths: 44 10 23 23

   * - Component
     - N
     - Partial Rust
     - Batch Rust
   * - :class:`~pysad.models.LODA`
     - 2,000
     - 1.02M/s (27.5x)
     - 2.47M/s (63.6x)
   * - :class:`~pysad.models.HalfSpaceTrees`
     - 2,000
     - 462k/s (8.8x)
     - 622k/s (11.1x)
   * - :class:`~pysad.models.RobustRandomCutForest`
     - 500
     - 116k/s (76.0x)
     - 128k/s (87.8x)
   * - :class:`~pysad.models.StreamKMPlusPlus`
     - 500
     - 37.1k/s (47.0x)
     - 40.0k/s (47.4x)
   * - :class:`~pysad.models.RSHash`
     - 2,000
     - 635k/s (39.2x)
     - 1.06M/s (61.6x)
   * - :class:`~pysad.models.ExactStorm`
     - 2,000
     - 1.37M/s (11.2x)
     - 5.74M/s (40.4x)
   * - :class:`~pysad.models.AnyOut`
     - 2,000
     - 543k/s (26.3x)
     - 2.83M/s (139.5x)
   * - :class:`~pysad.models.D3`
     - 2,000
     - 927k/s (31.9x)
     - 2.34M/s (63.7x)
   * - :class:`~pysad.models.MCOD`
     - 2,000
     - 1.07M/s (15.9x)
     - 2.47M/s (32.6x)
   * - :class:`~pysad.models.DAMP`
     - 2,000
     - 823k/s (50.5x)
     - 2.45M/s (179.6x)
   * - :class:`~pysad.models.Inqmad`
     - 500
     - 11.5k/s (1.4x)
     - 12.7k/s (1.5x)
   * - :class:`~pysad.models.OeSNNUAD`
     - 2,000
     - 642k/s (31.2x)
     - 1.15M/s (54.7x)
   * - :class:`~pysad.models.ChangeFinder`
     - 2,000
     - 1.61M/s (58.2x)
     - 11.50M/s (393.1x)
   * - :class:`~pysad.models.StreamingAutoregressiveDetector`
     - 2,000
     - 1.63M/s (23.2x)
     - 10.15M/s (169.4x)
   * - :class:`~pysad.transform.preprocessing.OneShotSTL`
     - 2,000
     - 770k/s (139.7x)
     - 1.73M/s (308.2x)
   * - :class:`~pysad.transform.preprocessing.MinMaxScaler`
     - 2,000
     - 2.36M/s (9.2x)
     - 68.67M/s (261.4x)
   * - :class:`~pysad.transform.preprocessing.ShingleTransformer`
     - 2,000
     - 2.01M/s (7.0x)
     - 246.15M/s (3.1x)
   * - :class:`~pysad.transform.projection.StreamhashProjector`
     - 2,000
     - 2.18M/s (1.4x)
     - 47.71M/s (0.9x)
   * - :class:`~pysad.transform.postprocessing.QuantileFilter`
     - 2,000
     - 10.54M/s (11.0x)
     - 112.41M/s (123.4x)
   * - :class:`~pysad.transform.postprocessing.NonparametricDynamicThresholdPostprocessor`
     - 2,000
     - 2.72M/s (26.4x)
     - 4.66M/s (44.9x)
   * - :class:`~pysad.transform.probability_calibration.ConformalTSFMCalibrator`
     - 2,000
     - 5.40M/s (22.8x)
     - 12.02M/s (49.1x)
   * - ``Pipeline[OneShotSTL|DAMP|Conformal]``
     - 2,000
     - 334k/s (96.1x)
     - 841k/s (221.8x)
   * - ``ModelEnsemble[LODA & xStream & RRCF]``
     - 500
     -
     - 108k/s (89.2x)
   * - ``Rayon 8-stream ExactStorm``
     - 16,000
     -
     - 15.54M/s (112.3x)

Across the 17-dataset ODDS prequential benchmark (``benchmarks/results/summary.csv``, ``pysad[kernels]`` active across 43 of 44 ODDS detectors, with overall benchmark median throughput at **55.2k points/s**), median per-point latencies reach **0.001 ms** for ``DenStream``, ``CostSensitiveStreamModel``, and ``ZeroShotEmbeddingDetector``, **0.002 ms** for ``LODA`` and ``OnlineKMeans``, **0.003 ms** for ``TEDA``, **0.004 ms** for ``AnyOut``, **0.005 ms** for ``HalfSpaceTrees``, ``KitNet``, and ``ADeMS``, **0.006 ms** for ``LocalOutlierProbability`` and ``OnlineOneClassSVM``, **0.007 ms** for ``RSHash`` and ``FRAHST``, **0.008 ms** for ``ExactStorm``, ``ThreshLEAP``, and ``SmartSifter``, **0.009 ms** for ``MStream``, **0.01 ms** for ``SDOstream``, ``MCOD``, and ``IDKS``, **0.03 ms** for ``GNGA``, **0.07 ms** for ``PCBIsolationForest``, **0.13 ms** for ``ABSAD``, and **0.49 ms** for ``RobustRandomCutForest``. On 1,000,000-point synthetic streams (``benchmarks/memory_stability.py``), ``LODA`` (4.6 s), ``MedianAbsoluteDeviation`` (2.9 s), and ``StandardAbsoluteDeviation`` (2.7 s) maintain **0.05 KiB** max traced memory growth. Across all 64 detectors on 6,000-point streams (``benchmarks/results/memory.csv``), max traced memory growth is **20.3 KiB** (all 63 Rust-accelerated detectors at **0.0 KiB**).

The same Rust core crate (``pysad`` on crates.io) also compiles standalone native binaries for C11/C++20 (distributed via Homebrew and GitHub Releases) and WebAssembly for Node.js and browsers (distributed on npm as ``pysad``). See :doc:`../installation` for language-specific packages.
