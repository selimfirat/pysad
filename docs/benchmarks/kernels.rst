Optional Rust kernels (``pysad[kernels]``)
==========================================

PySAD ships optional compiled Rust kernels through the ``pysad[kernels]`` extra (``pysad_kernels >= 0.2.0``). When installed, PySAD dispatches core scoring, tree routing, window maintenance, and state updates to native Rust code while preserving NumPy array interfaces and identical class constructors.

.. code-block:: console

   $ pip install "pysad[kernels]"

Covered components
------------------

The extension provides 63 Rust engines spanning 51 streaming detectors, preprocessing transforms, probability calibrators, postprocessors, drift meters, evaluation metrics, and fused composite wrappers:

- **39 multivariate ODDS detectors**: :class:`~pysad.models.ABSAD`, :class:`~pysad.models.AnyOut`, :class:`~pysad.models.ApproxStorm`, :class:`~pysad.models.CPOD`, :class:`~pysad.models.D3`, :class:`~pysad.models.DenStream`, :class:`~pysad.models.DILOF`, :class:`~pysad.models.ExactStorm`, :class:`~pysad.models.EXPoSE`, :class:`~pysad.models.FeedbackHST`, :class:`~pysad.models.GNGA`, :class:`~pysad.models.HalfSpaceTrees`, :class:`~pysad.models.IDKS`, :class:`~pysad.models.IncrementalLOF`, :class:`~pysad.models.Inqmad`, :class:`~pysad.models.KELOS`, :class:`~pysad.models.KitNet`, :class:`~pysad.models.LODA`, :class:`~pysad.models.LocalOutlierProbability`, :class:`~pysad.models.MCOD`, :class:`~pysad.models.MemStream`, :class:`~pysad.models.MiLOF`, :class:`~pysad.models.MStream`, :class:`~pysad.models.NETS`, :class:`~pysad.models.OnlineIsolationForest`, :class:`~pysad.models.OnlineKMeans`, :class:`~pysad.models.OnlineOneClassSVM`, :class:`~pysad.models.PCBIsolationForest`, :class:`~pysad.models.RobustRandomCutForest`, :class:`~pysad.models.RSForest`, :class:`~pysad.models.RSHash`, :class:`~pysad.models.SDOstream`, :class:`~pysad.models.SmartSifter`, :class:`~pysad.models.STARE`, :class:`~pysad.models.StreamingRHF`, :class:`~pysad.models.StreamKMPlusPlus`, :class:`~pysad.models.TEDA`, :class:`~pysad.models.ThreshLEAP`, and :class:`~pysad.models.xStream`.
- **12 univariate and edge-stream detectors**: :class:`~pysad.models.DAMP`, :class:`~pysad.models.FluxEV`, :class:`~pysad.models.HTM`, :class:`~pysad.models.KNNCAD`, :class:`~pysad.models.MatrixProfile`, :class:`~pysad.models.MedianAbsoluteDeviation`, :class:`~pysad.models.MIDAS`, :class:`~pysad.models.PEWMA`, :class:`~pysad.models.SAND`, :class:`~pysad.models.SeasonalESD`, :class:`~pysad.models.SeasonalHybridESD`, and :class:`~pysad.models.StandardAbsoluteDeviation`.
- **Transforms, calibrators, drift meters, and metrics**: :class:`~pysad.transform.preprocessing.StandardScaler`, :class:`~pysad.transform.preprocessing.OneShotSTL`, :class:`~pysad.transform.preprocessing.DrainLogParser`, :class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator`, running/windowed score postprocessors (:class:`~pysad.transform.postprocessing.AveragePostprocessor`, :class:`~pysad.transform.postprocessing.MaxPostprocessor`, :class:`~pysad.transform.postprocessing.ZScorePostprocessor`), drift meters (:class:`~pysad.statistics.ADWINMeter`, :class:`~pysad.statistics.DDMMeter`, :class:`~pysad.statistics.EDDMMeter`, :class:`~pysad.statistics.PageHinkleyMeter`), :class:`~pysad.evaluation.TimeDecayedAUROCMetric`, and :class:`~pysad.evaluation.WindowedMetric`.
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

On an Apple Silicon host (macOS arm64, Python 3.13.2, NumPy 2.2.6, ``benchmarks/bench_rust_kernels.py --repeats 3`` across 2,000-point streams, or 500-point streams for quadratic detectors), Rust kernels yield a **13.44x median per-point speedup** and **39.94x median batch speedup** over pure Python:

.. list-table::
   :header-rows: 1
   :widths: 44 10 23 23

   * - Component
     - N
     - Partial Rust
     - Batch Rust
   * - :class:`~pysad.models.LODA`
     - 2,000
     - 1.10M/s (28.6x)
     - 2.76M/s (68.2x)
   * - :class:`~pysad.models.HalfSpaceTrees`
     - 2,000
     - 459k/s (3.0x)
     - 642k/s (3.7x)
   * - :class:`~pysad.models.RobustRandomCutForest`
     - 500
     - 119k/s (79.9x)
     - 134k/s (89.8x)
   * - :class:`~pysad.models.StreamKMPlusPlus`
     - 500
     - 38.9k/s (47.6x)
     - 38.4k/s (47.9x)
   * - :class:`~pysad.models.RSHash`
     - 2,000
     - 631k/s (37.9x)
     - 1.04M/s (60.7x)
   * - :class:`~pysad.models.ExactStorm`
     - 2,000
     - 1.01M/s (10.1x)
     - 4.77M/s (60.9x)
   * - :class:`~pysad.models.AnyOut`
     - 2,000
     - 1.15M/s (55.3x)
     - 3.05M/s (144.6x)
   * - :class:`~pysad.models.D3`
     - 2,000
     - 981k/s (23.9x)
     - 2.25M/s (52.6x)
   * - :class:`~pysad.models.MCOD`
     - 2,000
     - 1.10M/s (16.2x)
     - 2.55M/s (33.7x)
   * - :class:`~pysad.models.DAMP`
     - 2,000
     - 1.10M/s (63.6x)
     - 2.81M/s (160.4x)
   * - :class:`~pysad.transform.preprocessing.OneShotSTL`
     - 2,000
     - 794k/s (151.3x)
     - 1.80M/s (313.0x)
   * - ``Pipeline[OneShotSTL|DAMP|Conformal]``
     - 2,000
     - 342k/s (84.9x)
     - 854k/s (202.0x)
   * - ``ModelEnsemble[LODA & xStream & RRCF]``
     - 500
     -
     - 130k/s (100.3x)
   * - ``Rayon 8-stream ExactStorm``
     - 16,000
     -
     - 15.95M/s (110.6x)

Across the 17-dataset ODDS prequential benchmark (``benchmarks/results/summary.csv``, ``pysad[kernels]`` active across 39 of 44 ODDS detectors, with overall benchmark median throughput at **39.8k points/s**), median per-point latencies reach **0.001 ms** for ``DenStream``, **0.002 ms** for ``LODA`` and ``OnlineKMeans``, **0.003 ms** for ``TEDA``, **0.004 ms** for ``AnyOut``, **0.005 ms** for ``HalfSpaceTrees`` and ``KitNet``, **0.006 ms** for ``LocalOutlierProbability`` and ``OnlineOneClassSVM``, **0.007 ms** for ``RSHash``, **0.008 ms** for ``ExactStorm``, ``ThreshLEAP``, and ``SmartSifter``, **0.009 ms** for ``MStream``, **0.01 ms** for ``SDOstream``, ``MCOD``, and ``IDKS``, **0.03 ms** for ``GNGA``, **0.07 ms** for ``PCBIsolationForest``, **0.13 ms** for ``ABSAD``, and **0.49 ms** for ``RobustRandomCutForest``. On 1,000,000-point synthetic streams (``benchmarks/memory_stability.py``), ``LODA`` (4.6 s), ``MedianAbsoluteDeviation`` (2.9 s), and ``StandardAbsoluteDeviation`` (2.7 s) maintain **0.05 KiB** max traced memory growth. Across all 64 detectors on 6,000-point streams (``benchmarks/results/memory.csv``), max traced memory growth is **20.5 KiB** (60 detectors at **0.0 KiB**).

The same Rust core crate (``pysad`` on crates.io) also compiles standalone native binaries for C11/C++20 (distributed via Homebrew and GitHub Releases) and WebAssembly for Node.js and browsers (distributed on npm as ``pysad``). See :doc:`../installation` for language-specific packages.
