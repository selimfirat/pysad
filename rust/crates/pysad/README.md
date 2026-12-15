# pysad

Pure-Rust streaming anomaly detection library (**zero Python dependency**) — the native execution engine of [PySAD](https://github.com/selimfirat/pysad).

[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://github.com/selimfirat/pysad/blob/master/LICENSE)

## Features

- **Streaming-first `O(1)` / bounded-memory detectors:** `HalfSpaceTrees`, `RobustRandomCutForest` (`RrcfEngine`), `LODA`, `ExactStorm`, `xStream`, `OnlineIsolationForest`, `DAMP`, `SAND`, `PEWMA`, `TEDA`, `MAD`, `SAD`, `KNN-CAD`, `RSHash`, `EXPoSE`, `SDOstream`, `LoOP`, `MStream`, `IncrementalLOF`, `OnlineOneClassSVM`, `MIDAS`, `FluxEV`, `DenStream`, `KitNET`, `ABSAD`, `DILOF`, `MiLOF`, and `StreamKM++`.
- **Transforms & calibration:** `StandardScaler`, `OneShotSTL` online seasonal-trend decomposition, `Conformal` probability calibration, `DRAIN`, and score postprocessors (`Average`, `Max`, `ZScore`).
- **Drift & prequential metrics:** `ADWIN`, `DDM`, `EDDM`, `PageHinkley`, `TimeDecayedAUROC`, and `WindowedAUROC`.
- **Portable `"PSAD"` snapshots:** Serialize fitted streaming state via `to_bytes()` / `from_bytes()` and load identically across Rust, Python (`pysad`), and C/C++20 (`pysad-c`).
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
