# pysad

Pure-Rust streaming anomaly detection library (**zero Python dependency**) — the native execution engine of [PySAD](https://github.com/selimfirat/pysad).

[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://github.com/selimfirat/pysad/blob/master/LICENSE)

## Features

- **89 Rust engines covering 63 streaming detectors (62 detector engines, with `SeasonalESD` and `SeasonalHybridESD` sharing `SeasonalEsdEngine`):** `ABSAD`, `ADeMS`, `AnyOut`, `ApproxStorm`, `ChangeFinder`, `CostSensitiveStreamModel`, `CPOD`, `D3`, `DAMP`, `DenStream`, `DILOF`, `ExactStorm`, `EXPoSE`, `FeedbackHST`, `FluxEV`, `FRAHST`, `GNGA`, `HalfSpaceTrees`, `HoltWinters`, `HTM`, `IDKS`, `IncrementalLOF`, `Inqmad`, `KELOS`, `KitNet`, `KNNCAD`, `LocalOutlierProbability`, `LocalPolynomialDetector`, `LODA`, `MatrixProfile`, `MCOD`, `MedianAbsoluteDeviation`, `MemStream`, `MIDAS`, `MiLOF`, `MStream`, `NETS`, `OeSNNUAD`, `OnlineIsolationForest`, `OnlineKMeans`, `OnlineOneClassSVM`, `PCBIsolationForest`, `PEWMA`, `RelativeEntropy`, `RobustRandomCutForest`, `RSForest`, `RSHash`, `SAND`, `SDOstream`, `SeasonalESD`, `SeasonalHybridESD`, `SedanSpot`, `SmartSifter`, `SpectralResidual`, `StandardAbsoluteDeviation`, `STARE`, `StreamingAutoregressiveDetector`, `StreamingRHF`, `StreamKMPlusPlus`, `TEDA`, `ThreshLEAP`, `xStream`, and `ZeroShotEmbeddingDetector`.
- **9 preprocessors, projectors & log parsers:** `StandardScaler`, `MinMaxScaler`, `InstanceStandardScaler`, `InstanceUnitNormScaler`, `ShingleTransformer`, `SeasonalTrendDecomposer`, `StreamhashProjector`, `OneShotSTL`, and `DrainLogParser`.
- **7 score postprocessors & dynamic filters:** `Average`, `Max`, `Median`, `ZScore`, `ThresholdFilter`, `QuantileFilter`, and `NonparametricDynamicThreshold`.
- **5 probability calibrators:** `Conformal`, `GaussianTail`, `AnomalyLikelihood`, `SPOT`, and `ConformalTSFM`.
- **4 drift meters & 2 streaming metrics:** `ADWIN`, `DDM`, `EDDM`, `PageHinkley`, `TimeDecayedAUROC`, and `WindowedAUROC`.
- **Fused composite execution:** `StreamPipeline`, `ModelEnsemble`, and `DriftAdaptiveDetector` run supported components inside a single native boundary, with optional Rayon multi-stream parallelism.
- **Portable `"PSAD"` snapshots:** Serialize fitted streaming state via `to_bytes()` / `from_bytes()` and load identically across Rust, Python (`pysad`), C/C++20 (`pysad-c`), and WebAssembly (`pysad`).
- **Bit-for-bit Python seed parity:** Includes an internal `Mt19937` implementation matching NumPy's RandomState draws for randomized algorithms.

## Installation

```bash
cargo add pysad
```

Without Rayon parallelism (for minimal / single-threaded builds):

```toml
[dependencies]
pysad = { version = "0.2", default-features = false }
```

On macOS, enable `accelerate` for optional `cblas_dgemm` BLAS acceleration on dense batch kernels:

```toml
[dependencies]
pysad = { version = "0.2", features = ["accelerate"] }
```

## Example

```rust
use pysad::models::half_space_trees::HalfSpaceTreesEngine;
use pysad::StreamingDetector;

let mut model = HalfSpaceTreesEngine::new(
    &[-1.0, -1.0],
    &[1.0, 1.0],
    25,
    15,
    100,
    42,
    None,
).unwrap();
for step in 0..100 {
    let x = [(step as f64 * 0.1).sin(), (step as f64 * 0.1).cos()];
    model.fit_partial(&x).unwrap();
}
let anomaly_score = model.score_partial(&[10.0, -10.0]).unwrap();
println!("score = {anomaly_score:.4}");
```

## Links

- Documentation: https://docs.rs/pysad
- Python package: https://pypi.org/project/pysad/
- Repository: https://github.com/selimfirat/pysad
