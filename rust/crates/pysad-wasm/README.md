# `pysad` — WebAssembly Streaming Anomaly Detection

Fast, dependency-free WebAssembly bindings compiled from the [PySAD](https://github.com/selimfirat/pysad) Rust core for **Node.js**, **browsers / bundlers**, and **edge runtimes**, with full TypeScript declarations.

## Install

```bash
npm install pysad
```

## Quickstart (Node.js / TypeScript)

```js
import { HalfSpaceTrees, StandardScaler, Adwin } from "pysad";

const hst = new HalfSpaceTrees(
  new Float64Array([-5.0, -5.0]),
  new Float64Array([5.0, 5.0]),
  25, // numTrees
  10, // maxDepth
  100, // windowSize
  42, // seed
);

const x = new Float64Array([0.1, -0.2]);
const score = hst.fitScorePartial(x);
console.log("anomaly score:", score);

// Portable binary snapshot roundtrip
const bytes = hst.toBytes();
const restored = HalfSpaceTrees.fromBytes(bytes);
```

## Browser / ESM Usage

```js
import init, { Rrcf } from "pysad/web";

await init();
const model = new Rrcf(16, 1, 128, 0.01, 42);
const score = model.fitScorePartial(new Float64Array([1.0, 2.0]));
```

## Included Components

- **62 streaming detector classes (covering 63 PySAD detectors):** `HalfSpaceTrees`, `Loda`, `Rrcf`, `ExactStorm`, `Pewma`, `Mad`, `Sad`, `KnnCad`, `RsHash`, `XStream`, `OnlineIsolationForest`, `Damp`, `Sand`, `Expose`, `SdoStream`, `Loop`, `Teda`, `MStream`, `IncrementalLof`, `OnlineOcsvm`, `Midas`, `StreamKmPlusPlus`, `FluxEv`, `DenStream`, `KitNet`, `Absad`, `Dilof`, `Milof`, `ThreshLeap`, `Nets`, `Mcod`, `Cpod`, `Kelos`, `Stare`, `AnyOut`, `ApproxStorm`, `D3`, `OnlineKMeans`, `StreamingRhf`, `RsForest`, `MemStream`, `SmartSifter`, `SeasonalEsd`, `Htm`, `Inqmad`, `FeedbackHst`, `Gnga`, `Idks`, `MatrixProfile`, `PcbIsolationForest`, `OeSNNUAD`, `SedanSpot`, `ChangeFinder`, `StreamingAutoregressiveDetector`, `SpectralResidual`, `LocalPolynomialDetector`, `ADeMS`, `FRAHST`, `RelativeEntropy`, `HoltWinters`, `CostSensitiveStreamModel`, `ZeroShotEmbeddingDetector`
- **9 preprocessors, projectors & log parsers:** `StandardScaler`, `MinMaxScaler`, `InstanceStandardScaler`, `InstanceUnitNormScaler`, `ShingleTransformer`, `SeasonalTrendDecomposer`, `StreamhashProjector`, `OneShotStl`, `DrainLogParser`
- **7 score postprocessors & dynamic filters:** `AveragePostprocessor`, `MaxPostprocessor`, `MedianPostprocessor`, `ZScorePostprocessor`, `ThresholdFilter`, `QuantileFilter`, `NonparametricDynamicThresholdPostprocessor`
- **5 probability calibrators:** `ConformalCalibrator`, `GaussianTailProbabilityCalibrator`, `AnomalyLikelihoodProbabilityCalibrator`, `SPOTProbabilityCalibrator`, `ConformalTSFMCalibrator`
- **4 drift detectors:** `Adwin`, `Ddm`, `Eddm`, `PageHinkley`
- **2 streaming metrics:** `TimeDecayedAuroc`, `WindowedAuroc`

## License

BSD-3-Clause
