# pysad_kernels

Optional Rust (PyO3) native kernels for [PySAD](https://github.com/selimfirat/pysad) streaming anomaly detection.

## Installation

Install alongside PySAD via the `kernels` extra or directly:

```bash
pip install "pysad[kernels]"
# or
pip install pysad-kernels
```

PySAD automatically detects `pysad_kernels` at runtime and transparently falls back to NumPy when it is not installed.

## Accelerated Engines

`pysad_kernels` ships **89 native Rust engines** spanning:

- **63 streaming detectors** (62 detector engines, with `SeasonalESD` and `SeasonalHybridESD` sharing `SeasonalEsdEngine`)
- **9 preprocessors, projectors & log parsers** (`StandardScaler`, `MinMaxScaler`, `InstanceStandardScaler`, `InstanceUnitNormScaler`, `ShingleTransformer`, `SeasonalTrendDecomposer`, `StreamhashProjector`, `OneShotSTL`, `DrainLogParser`)
- **7 score postprocessors & dynamic filters** (`AveragePostprocessor`, `MaxPostprocessor`, `MedianPostprocessor`, `ZScorePostprocessor`, `ThresholdFilter`, `QuantileFilter`, `NonparametricDynamicThresholdPostprocessor`)
- **5 probability calibrators** (`ConformalProbabilityCalibrator`, `GaussianTailProbabilityCalibrator`, `AnomalyLikelihoodProbabilityCalibrator`, `SPOTProbabilityCalibrator`, `ConformalTSFMCalibrator`)
- **4 drift meters & 2 streaming metrics** (`ADWINMeter`, `DDMMeter`, `EDDMMeter`, `PageHinkleyMeter`, `TimeDecayedAUROCMetric`, `WindowedMetric`)
- **Fused composite execution:** `StreamPipeline`, `ModelEnsemble`, and `DriftAdaptiveDetector` run supported components across a single native boundary, and `run_multi_stream_fit_score` parallelizes independent streams with Rayon.

See the [optional Rust kernels documentation](https://pysad.readthedocs.io/en/stable/benchmarks/kernels.html) for the full component list and measured speedups.

## Links

- Documentation: https://pysad.readthedocs.io/
- Repository: https://github.com/selimfirat/pysad
