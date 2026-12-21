<p align="center"><b>English</b> · <a href="https://github.com/selimfirat/pysad/blob/master/README_zh.md">简体中文</a></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/logo.svg" alt="PySAD" width="360">
</p>

<h3 align="center">One pass. Every outlier.</h3>

<p align="center">
  Streaming anomaly detection in Python for real-time telemetry, logs, transactions, and time series.<br>
  Score and learn from each point in one pass with bounded memory, calibrated alerts, drift handling, and prequential evaluation—in pure Python/NumPy with optional <b>Rust kernels</b> (up to <b>387× faster</b>, ~3 µs/point) plus native <b>Rust</b>, <b>C/C++20</b>, and <b>WebAssembly</b> packages.
</p>

<p align="center">
  <a href="https://pypi.org/project/pysad/"><img src="https://img.shields.io/pypi/v/pysad?style=flat-square&logo=pypi&logoColor=white&label=PyPI&labelColor=0d1b22&color=00757a" alt="PyPI version"></a>
  <a href="https://anaconda.org/conda-forge/pysad"><img src="https://img.shields.io/conda/vn/conda-forge/pysad?style=flat-square&logo=condaforge&logoColor=white&label=conda-forge&labelColor=0d1b22&color=00757a" alt="conda-forge version"></a>
  <a href="https://pypi.org/project/pysad/"><img src="https://img.shields.io/pypi/pyversions/pysad?style=flat-square&logo=python&logoColor=white&label=Python&labelColor=0d1b22&color=00757a" alt="Python versions"></a>
  <a href="https://github.com/selimfirat/pysad/blob/master/LICENSE"><img src="https://img.shields.io/github/license/selimfirat/pysad?style=flat-square&label=license&labelColor=0d1b22&color=00757a" alt="License"></a>
  <a href="https://doi.org/10.5281/zenodo.22983312"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22983312-00757a?style=flat-square&labelColor=0d1b22" alt="DOI"></a>
  <a href="https://github.com/pyOpenSci/software-submission/issues/372"><img src="https://img.shields.io/badge/pyOpenSci-Peer%20Reviewed-00757a?style=flat-square&labelColor=0d1b22&logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAABgAAAAWCAYAAADafVyIAAABIUlEQVR42qVUwW3DMAy8Gtkj6iTlKNqkyiR1NlE3USe5PEIDDEPZknsAAVugcRbveCAJV4Vk4xONZCWZg76h%2BiAJgwIgAWgAvvGKTz2fwuLemxJI0JtwAov5WAxJBXAPCHKHvA%2Bd7wiKeZZRDRad%2ByzyaOMFwNWd%2FQZ91WmQZggs7kZoCwHwdUbkC4A%2Fc4vInhGaG9W6J7IVbx0UXLRoFnKNxN8WLZvZ2hvczOI1Z%2BMM4Cf459uLcRyjt%2BwWFZVkCmyYdQLZxAtttBwRbM11wPvJZVhI4MNuay6Di%2FW2jDibkp0SP6ZlwtLFCHxk326aHuGqC9cLPHkjm7h%2BcvsS9QyJvFerIxElFnXaoU1nSXqxjv8QwOyGRd2LirNIew4CgAcgn5NKRt%2B1SgAAAABJRU5ErkJggg%3D%3D" alt="pyOpenSci Peer-Reviewed"></a>
  <br>
  <a href="https://github.com/selimfirat/pysad/actions/workflows/coverage.yml"><img src="https://img.shields.io/github/actions/workflow/status/selimfirat/pysad/coverage.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=tests&labelColor=0d1b22&color=1b7f5c" alt="Tests"></a>
  <a href="https://coveralls.io/github/selimfirat/pysad?branch=master"><img src="https://img.shields.io/coverallsCoverage/github/selimfirat/pysad?branch=master&style=flat-square&logo=coveralls&logoColor=white&label=coverage&labelColor=0d1b22&color=00757a" alt="Coverage"></a>
  <a href="https://pysad.readthedocs.io/en/stable/"><img src="https://img.shields.io/readthedocs/pysad?style=flat-square&logo=readthedocs&logoColor=white&label=docs&labelColor=0d1b22&color=1b7f5c" alt="Documentation"></a>
  <a href="https://pysad.readthedocs.io/en/stable/benchmark.html"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fthroughput.json&style=flat-square&labelColor=0d1b22" alt="Median throughput"></a>
  <a href="https://selimfirat-pysad-space.static.hf.space/?tab=scaling"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fmemory.json&style=flat-square&labelColor=0d1b22" alt="Maximum traced memory growth in three measured detectors"></a>
  <a href="https://pysad.readthedocs.io/en/stable/detectors.html"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Funivariate_detectors.json&style=flat-square&labelColor=0d1b22" alt="Univariate detectors"></a>
  <a href="https://pysad.readthedocs.io/en/stable/detectors.html"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fmultivariate_detectors.json&style=flat-square&labelColor=0d1b22" alt="Multivariate detectors"></a>
</p>

<p align="center"><sub>Throughput: median across recorded ODDS runs. Memory: maximum traced growth in three detectors over 1M points after warmup.</sub></p>

<p align="center">
  <a href="https://pysad.readthedocs.io/en/stable/"><b>Documentation</b></a> ·
  <a href="https://pysad.readthedocs.io/en/stable/getting_started.html">Getting started</a> ·
  <a href="https://pysad.readthedocs.io/en/stable/benchmark.html">Benchmarks</a> ·
  <a href="https://pysad.readthedocs.io/en/stable/detectors.html">Detectors</a> ·
  <a href="https://pysad.readthedocs.io/en/stable/use_cases.html">Use cases</a> ·
  <a href="#live-cli">Live CLI</a> ·
  <a href="https://selimfirat-pysad-space.static.hf.space/?tab=playground">WASM Playground</a> ·
  <a href="https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb">Notebooks</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/stream-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/stream-light.svg">
    <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/stream-light.svg" alt="Three sensor readings stream in from left to right. A Robust Random Cut Forest scores each point when the point arrives. Conformal calibration raises alerts at a spike, a short plateau and a dip." width="100%">
  </picture>
</p>

<p align="center"><sub>A Robust Random Cut Forest scores three synthetic sensors one point at a time. Conformal calibration converts each score into the fraction of recent scores that it exceeds, and raises an alert at 0.995.</sub></p>

## Installation & quick start

```bash
pip install pysad             # pure Python / NumPy core (zero JVM)
pip install "pysad[kernels]"  # optional: 89 Rust engines (up to 387× faster)

# Launch the live web dashboard on a synthetic stream:
pysad-live --source synthetic --detector loda --calibrator conformal --web
```

Or with Conda / Mamba / Pixi (`conda install -c conda-forge pysad`). PySAD supports Python 3.11–3.14 on Linux, macOS, and Windows with zero JVM or optional extras required for core detectors. To install from `master`, run `pip install git+https://github.com/selimfirat/pysad.git`.

[![Open in PySAD Space](https://img.shields.io/badge/Hugging%20Face-PySAD%20Space-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22)](https://huggingface.co/spaces/selimfirat/pysad-space)
[![Playground & Notebooks](https://img.shields.io/badge/Playground-WebAssembly-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22)](https://selimfirat-pysad-space.static.hf.space/?tab=playground)
[![Open in JupyterLite](https://img.shields.io/badge/JupyterLite-Notebooks-00757a?style=flat-square&logo=jupyter&logoColor=white&labelColor=0d1b22)](https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb)
[![Open in Colab](https://img.shields.io/badge/Colab-Open%20Notebook-00757a?style=flat-square&logo=googlecolab&logoColor=white&labelColor=0d1b22)](https://colab.research.google.com/github/selimfirat/pysad/blob/master/examples/quickstart.ipynb)

<p align="center">
  <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/demo.gif" alt="Live demo showing pysad-live --web streaming LODA with conformal alerts, followed by the browser WebAssembly Playground running Spacecraft Telemetry and injecting an anomaly." width="100%">
</p>

<p align="center"><sub>First half: <a href="#live-cli"><code>pysad-live --web</code></a> streaming LODA with conformal calibration and live alerts · Second half: zero-install <a href="https://selimfirat-pysad-space.static.hf.space/?tab=playground">WebAssembly Playground</a> running Spacecraft Telemetry and injecting an anomaly.</sub></p>

### Score a stream point by point

```python
import numpy as np
from pysad.evaluation import AUROCMetric
from pysad.models import LODA
from pysad.utils import ArrayStreamer

# A stream of 2,000 points with 4 features. Every 50th point is an anomaly.
rng = np.random.default_rng(42)
X = rng.normal(size=(2000, 4))
y = np.zeros(2000, dtype=int)
y[::50] = 1
X[y == 1, :2] += 3  # shift anomalies in two of the four features

model = LODA(random_state=0)
metric = AUROCMetric()

for x, label in ArrayStreamer().iter(X, y):
    score = model.fit_score_partial(x)  # score x, then learn from it
    metric.update(label, score)

print(f"AUROC: {metric.get():.3f}")  # prints AUROC: 0.961
```

### Turn scores into calibrated alerts

Higher output always means more anomalous, but raw scores have no fixed scale. Chain a detector with `ConformalProbabilityCalibrator` (or `SPOTProbabilityCalibrator` for extreme-value thresholding) using `|` to map scores onto `[0, 1]`, and alert when the calibrated probability nears `1`:

```python
from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

pipeline = LODA(random_state=0) | ConformalProbabilityCalibrator(window_size=500)

alerts = []
for t, x in enumerate(ArrayStreamer().iter(X)):
    calibrated = pipeline.fit_score_partial(x)
    if t >= 200 and calibrated >= 0.99:  # skip a short warm-up
        alerts.append(t)

# Prints: 19 alerts, 15 of them true anomalies
print(f"{len(alerts)} alerts, {y[alerts].sum()} of them true anomalies")
```

### Score raw logs or explain an alert

Parse unstructured log lines online with `DrainLogParser` and detect unusual sequences in one composable pipeline:

```python
from pysad.models import LODA
from pysad.transform.preprocessing import DrainLogParser, ShingleTransformer
from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

log_pipeline = (
    DrainLogParser()
    | ShingleTransformer(shingle_size=4)
    | LODA(random_state=0)
    | ConformalProbabilityCalibrator(window_size=200)
)

lines = [
    "INFO api-1 GET /health 200 4ms",
    "INFO api-2 POST /orders 201 18ms",
    "INFO api-3 GET /items 200 7ms",
    "INFO api-1 GET /health 200 5ms",
] * 25 + ["ERROR db-0 connection pool exhausted after 30000ms"]

scores = [log_pipeline.fit_score_partial(line) for line in lines]
print(
    f"Normal: {scores[-2]:.3f}, error spike: {scores[-1]:.3f}"
)  # Normal: 0.180, error spike: 0.990
```

Rank which features drove a multivariate alert with `LODA.explain_partial()`:

```python
rng = np.random.default_rng(0)
X_train = rng.normal(size=(2000, 8))
detector = LODA(random_state=0).fit(X_train)

point = rng.normal(size=8)
point[[2, 5]] += 6.0  # shift features 2 and 5

contributions = detector.explain_partial(point)
print(
    f"Score: {detector.score_partial(point):.2f}, top features: {contributions.argsort()[::-1].tolist()[:2]}"
)
# Prints: Score: 2.81, top features: [2, 5]
```

### Stream from Kafka, Polars, or PyOD

A detector accepts one NumPy array per point, so any loop works—a Kafka/Redpanda consumer, WebSocket, CSV reader, or PyFlink operator:

```python
import json

for message in consumer:  # for example, a Kafka consumer
    x = np.asarray(json.loads(message.value)["features"], dtype=float)
    score = model.fit_score_partial(x)
```

`ArrayStreamer`, `PandasStreamer`, `PolarsStreamer`, and `CSVStreamer` replay arrays, DataFrames, and CSV files one row at a time for offline evaluation. Wrap any [PyOD](https://github.com/yzhao062/pyod) batch detector on a sliding window (`pip install pyod`):

```python
from pyod.models.iforest import IForest
from pysad.integrations import ReferenceWindowModel

# Train a batch Isolation Forest on the last 200 points, refitting every 50 points.
model = ReferenceWindowModel(IForest, window_size=200, sliding_size=50, initial_window_X=X[:100])
for x in ArrayStreamer().iter(X[100:]):
    score = model.fit_score_partial(x)
```

PySAD also provides `PySADToRiverAdapter` and `PredictiveAnomalyDetector` for [River](https://github.com/online-ml/river) pipelines, `PySADToScikitLearnAdapter` for [scikit-learn](https://scikit-learn.org/) pipelines, and `PySADToCapyMoaAdapter` for [CapyMoa](https://github.com/adaptive-machine-learning/CapyMOA) streams without installing CapyMoa or Java. Follow the [real-world use cases](https://pysad.readthedocs.io/en/stable/use_cases.html), [getting started tutorial](https://pysad.readthedocs.io/en/stable/getting_started.html), [how-to guides](https://pysad.readthedocs.io/en/stable/guides/index.html), and [API reference](https://pysad.readthedocs.io/en/stable/api.html) for full workflows.

## Benchmarks & library comparisons

PySAD benchmarks its detectors prequentially (scoring each point before learning from it via `fit_score_partial`, with default parameters and seed 0):

- **Multivariate streams**: 17 datasets from [ODDS](http://odds.cs.stonybrook.edu/) and 18 real streams with drift (`KDD http`, `INSECTS`, `SMD`, `SMAP`, `MSL`), plus dimensionality scaling up to 1,000 features and 1M-point memory-stability checks.
- **Univariate streams**: All 58 series of the Numenta Anomaly Benchmark (NAB) using official NAB scoring (where `HTM` reaches `64.2`, `RelativeEntropy` reaches `58.9`, and `KNNCAD` reproduces the official `58.0` scoreboard result) and the UCR Time Series Anomaly Archive.

Before streaming begins, each benchmark scales every feature to `[0, 1]` using the minimum and maximum of the evaluated points (see [evaluation methodology](https://pysad.readthedocs.io/en/stable/benchmarks/methodology.html)). A live stream does not know its future range in advance. Scaling causally from an initial prefix can shift AUROC and detector rankings on some streams, especially for bounded-grid detectors such as `HalfSpaceTrees` and `RSHash`. For live streams, take bounds from historical data or known physical limits.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/comparison-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/comparison-light.svg">
    <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/comparison-light.svg" alt="Scatter plot of throughput in points per second versus mean AUROC across 17 ODDS datasets comparing PySAD, River, CapyMOA, and PyOD." width="100%">
  </picture>
</p>

<p align="center"><sub>Same-hardware prequential benchmark across 17 ODDS datasets (default parameters, seed 0; features scaled to [0, 1] using the min and max of each evaluated stream). PySAD detectors span the upper-right speed/accuracy frontier.</sub></p>

### Same-algorithm comparison on 17 ODDS datasets

Comparing implementations of the same streaming algorithm under the exact same prequential protocol ([`benchmarks/compare.py`](https://github.com/selimfirat/pysad/blob/master/benchmarks/compare.py)). Install optional Rust kernels (`pip install "pysad[kernels]"`) to reproduce the PySAD timings below:

| Algorithm | PySAD (AUROC / ms/pt) | Other library (AUROC / ms/pt) | Comparison |
|---|---|---|---|
| `LODA` | **0.811** / **0.003 ms** | River `0.771` / `0.26 ms` · CapyMOA `0.715` / `1.16 ms` · StreamAD `0.673` / `0.36 ms` | +0.040 to +0.138 AUROC, **87×–387× faster** |
| `HalfSpaceTrees` | **0.818** / **0.007 ms** | River `0.702` / `0.03 ms` · CapyMOA `0.500` / `0.01 ms` | **+0.116 AUROC** over River, **1.4×–4.3× faster** |
| `IncrementalLOF` | **0.693** / **0.07 ms** | River `0.693` / `9.86 ms` | Matching AUROC, **141× faster** |
| `RobustRandomCutForest` | **0.816** / **0.45 ms** | CapyMOA `0.808` / `74.97 ms` | **+0.008 AUROC**, **167× faster**, no Java |
| `RSHash` | **0.834** / **0.007 ms** | CapyMOA `0.621` / `2.13 ms` | **+0.213 AUROC**, **304× faster** |
| `OnlineOneClassSVM` | **0.713** / `0.007 ms` | River `0.477` / **<0.01 ms** | **+0.236 AUROC** |

<sub>PySAD (with `pysad[kernels]`), River 0.27.0, CapyMOA 0.15.1, and PyOD 3.6.9 (via `ReferenceWindowModel`) ran on the same computer; StreamAD 0.3.1 requires Python `&lt;3.12` and NumPy 1 (tabled for `LODA` only because StreamAD's `HSTreeDetector`, `RShashDetector`, and `xStreamDetector` invert score orientation). All libraries receive the same `[0, 1]` whole-stream min-max scaled inputs; see the [evaluation methodology](https://pysad.readthedocs.io/en/stable/benchmarks/methodology.html) for causal-scaling caveats. See the full [benchmark results](https://pysad.readthedocs.io/en/stable/benchmark.html) and detailed [library comparisons](https://pysad.readthedocs.io/en/stable/comparisons/index.html) (River, CapyMOA, StreamAD, PyOD, Alibi Detect, and Darts).</sub>

To compare PySAD detectors with River's streaming detectors, run `benchmarks/compare_river_adapter.py`. It scores each PySAD detector through `PySADToRiverAdapter` against River on the same shuffled, scaled ODDS points and writes `benchmarks/results/comparison_river_adapter.csv` with AUROC, AUPR and milliseconds per point for each detector and dataset. River is optional. Without it, the script prints a message and writes nothing.

## Built for real-world streams

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/applications-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/applications-light.svg">
    <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/applications-light.svg" alt="Six real-world streaming anomaly detection domains powered by PySAD: Space &amp; Satellite Telemetry, Financial Fraud &amp; Payments, AIOps &amp; Log Streams, Industrial IoT &amp; Sensors, Network Security, and Traffic &amp; Demand Spikes, each showing a live signal with highlighted anomaly alerts and a composable PySAD pipeline." width="100%">
  </picture>
</p>

<p align="center"><sub>Six production domains where PySAD scores incoming events in one pass—without waiting for batch retraining or storing the full stream history.</sub></p>

| Domain | Real-world streaming problem | Composable PySAD pipeline | Blueprint & runnable example |
|---|---|---|---|
| **Space & Satellite Telemetry** | Multi-channel spacecraft telemetry with shifting orbital regimes (NASA `SMAP` & `MSL`) | `StandardScaler() \| RobustRandomCutForest() \| NonparametricDynamicThresholdPostprocessor()` | [Use case](https://pysad.readthedocs.io/en/stable/use_cases.html#use-case-space-telemetry) · [Drift notebook](https://github.com/selimfirat/pysad/blob/master/examples/concept_drift_and_adaptation.ipynb) |
| **Financial Fraud & Payments** | Sub-millisecond scoring per transaction with real-time feature attribution (`ULB` 30-feature fraud) | `LODA() \| ConformalProbabilityCalibrator() \| ThresholdFilter(0.99)` (+ `explain_partial`) | [Use case](https://pysad.readthedocs.io/en/stable/use_cases.html#use-case-financial-fraud) · [Explainability notebook](https://github.com/selimfirat/pysad/blob/master/examples/interpretability.ipynb) |
| **AIOps & Log Streams** | Raw unstructured server log lines and cluster metrics (`SMD`) | `DrainLogParser() \| ShingleTransformer(4) \| LODA() \| ConformalProbabilityCalibrator()` | [Use case](https://pysad.readthedocs.io/en/stable/use_cases.html#use-case-aiops-logs) · [Pipelines guide](https://pysad.readthedocs.io/en/stable/guides/pipelines.html) |
| **Industrial IoT & Sensors** | Drifting multi-sensor telemetry from turbines, pumps, and factory lines | `DriftAdaptiveDetector(lambda: LODA()) \| SPOTProbabilityCalibrator()` | [Use case](https://pysad.readthedocs.io/en/stable/use_cases.html#use-case-industrial-iot) · [AWS Lookout guide](https://pysad.readthedocs.io/en/stable/guides/migrate_aws.html) |
| **Network Security** | High-throughput packet flows (`KDD`) and dynamic host-to-host edge graphs | `KitNet()` (packet features) or `MIDAS()` (graph edge streams) | [Use case](https://pysad.readthedocs.io/en/stable/use_cases.html#use-case-network-security) · [Kafka & serving guide](https://pysad.readthedocs.io/en/stable/guides/serving.html) |
| **Traffic & Demand Spikes** | Daily/weekly seasonal demand with sudden event surges (NAB NYC Taxi) | `SeasonalHybridESD(period=48)` or `FluxEV(period=48)` | [Use case](https://pysad.readthedocs.io/en/stable/use_cases.html#use-case-traffic-demand) · [NYC Taxi notebook](https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb) |

## Used in research & industry

More than 60 publications on [Google Scholar](https://scholar.google.com/scholar?cites=3884618599898298487) cite PySAD, and [30+ public repositories](https://github.com/selimfirat/pysad/network/dependents) depend on it across aerospace, cloud infrastructure, manufacturing, energy, and cybersecurity:

| Domain | Work & organization | How PySAD is used |
|---|---|---|
| **Space & Satellite Telemetry** | **StrAD** — Parrino et al., CNRS / Inria / ENS-PSL / EDF R&D (KDD 2026) · [Paper](https://inria.hal.science/hal-05654228) · [Code](https://github.com/magaliparrino/StrAD) | Directly runs PySAD's `RobustRandomCutForest`, `HalfSpaceTrees`, `RSHash`, and `LODA` on NASA **SMAP** satellite telemetry, NASA **MSL** (Curiosity Mars rover) telemetry, SMD servers, SWaT ICS, and fraud streams. PySAD is also cited in dedicated spacecraft telemetry literature ([Yue et al., SPIE MeETech 2026](https://doi.org/10.1117/12.3124298)). |
| **Cloud & Database Telemetry** | **SEAD** — Shah et al., Amazon Web Services (ICML 2025) · [Paper](https://proceedings.mlr.press/v267/shah25c.html) | Uses PySAD's `IForestASD`, `xStream`, and `RobustRandomCutForest` as base detectors in an unsupervised streaming ensemble evaluated on 14 public streams and an internal AWS multiserver database telemetry stream. |
| **Supercomputer Logs & Satellite Data** | **METER** — Zhu et al., BIT / NUS / Zhejiang Univ. (PVLDB 2023) · [Paper](https://arxiv.org/abs/2312.16831) | Evaluates seven PySAD streaming detectors across 4.7M Blue Gene/L supercomputer logs, NSL-KDD/KDD99 network intrusion streams, and multi-spectral satellite data. |
| **Live Network Intrusion** | **AutoZeekWatch** — NYU High Speed Research Network · [Code](https://github.com/NYU-HSRN-Network-Data-Science-Group/AutoZeekWatch) | Embeds `pysad.models.KitNet` in a multiprocessed real-time intrusion detector scoring live Zeek network traffic logs. |
| **Industrial Manufacturing** | **Dynamic Classifier Auditing** — Mateo et al., Univ. of Valencia (*Applied Sciences* 2025) · [Paper](https://arxiv.org/abs/2405.11960) | Uses PySAD's sliding-window streaming framework to audit predictive-maintenance classifier decisions in real time on industrial packaging-machine sensor streams. |
| **Energy & Natural Gas Wells** | **Abnormal Status in Natural Gas Wells** — Cao et al. (ADMA 2024) · [Paper](https://doi.org/10.1007/978-981-96-0811-9_8) · [Code](https://github.com/charles-cao/Anomaly-detection-in-natural-gas-wells) | Runs seven PySAD detectors (`HalfSpaceTrees`, `IForestASD`, `LODA`, `RobustRandomCutForest`, `RSHash`, `ExactStorm`, `xStream`) to detect abnormal operating states in natural gas well streams. |
| **IoT & Smart Agriculture** | **DQAT** — Romero & Suyama (SBrT 2024) · [Code](https://github.com/RomeroCode/DQAT) | Builds an event-driven real-time IoT data-quality assurance framework directly on PySAD and River for agricultural and aquaculture sensor streams. |

See the full [Real-World Applications & Adoption Guide](https://pysad.readthedocs.io/en/stable/use_cases.html#used-in-research-and-industry) for domain blueprints and end-to-end pipelines.

## Why PySAD

Batch detectors train on a fixed dataset. Streaming detectors update as points arrive, without waiting for a complete dataset. PySAD provides a common interface for scoring and learning from each point across both multivariate and univariate streams, including streams with concept drift.

<table>
<tr>
<td width="50%" valign="top">

#### Built for streams

Every detector learns from and scores one point at a time with `fit_partial`, `score_partial`, and `fit_score_partial`. Most detectors keep a bounded window, sketch, or set of trees rather than the full stream history.

</td>
<td width="50%" valign="top">

#### Detectors from published papers

Covers multivariate and univariate streams: robust/seasonal statistics (`MAD`, `SeasonalHybridESD`, `FluxEV`), forests and sketches (`LODA`, `HalfSpaceTrees`, `RobustRandomCutForest`, `RSHash`, `xStream`), subsequences (`DAMP`, `MatrixProfile`, `SAND`), graphs (`MIDAS`), and 10 drift monitors (`ADWINMeter`, `PageHinkleyMeter`, `DriftAdaptiveDetector`).

</td>
</tr>
<tr>
<td valign="top">

#### Calibrated alerts on one scale

`ConformalProbabilityCalibrator`, extreme-value `SPOTProbabilityCalibrator`, and `GaussianTailProbabilityCalibrator` normalize arbitrary raw scores onto a `[0, 1]` scale, paired with `ThresholdFilter`, `QuantileFilter`, and `NonparametricDynamicThresholdPostprocessor` for binary alerts.

</td>
<td valign="top">

#### Prequential evaluation out of the box

`evaluate_stream`, `ArrayStreamer`, `PandasStreamer`, `PolarsStreamer`, and `CSVStreamer` replay streams without loading everything into memory, while `AUROCMetric`, `AUPRMetric`, and `WindowedMetric` update per point across 17 labeled ODDS datasets, 58 NAB series, NASA SMAP/MSL telemetry, and ULB credit-card fraud.

</td>
</tr>
<tr>
<td valign="top">

#### Composable pipelines & explanations

Chain preprocessing, projections, log parsing (`DrainLogParser`), detection, postprocessing, and calibration with `|`, combine detectors with `&`, and attribute anomalous features with `LODA.explain_partial()`.

</td>
<td valign="top">

#### Fits your existing ML stack

Wrap any [PyOD](https://github.com/yzhao062/pyod) detector on a sliding window (`ReferenceWindowModel`), drop PySAD detectors into [River](https://github.com/online-ml/river) (`PySADToRiverAdapter`) or scikit-learn (`PySADToScikitLearnAdapter`) pipelines, score River forecasters (`PredictiveAnomalyDetector`), or expose any PySAD detector through CapyMoa's streaming interface without installing CapyMoa or Java (`PySADToCapyMoaAdapter`).

</td>
</tr>
</table>

Batch outlier detectors such as [PyOD](https://github.com/yzhao062/pyod) can score new points after training, but need retraining to update what they have learned. General online learning frameworks such as [River](https://github.com/online-ml/river) and [CapyMOA](https://github.com/adaptive-machine-learning/CapyMOA) treat anomaly detection as one module among many (and CapyMOA requires Java). PySAD is built specifically for streaming anomaly detection: fast pure-NumPy/SciPy detectors with optional Rust kernels, pipeline composition, score calibration, drift handling, and prequential evaluation in one lightweight package.

## Detectors

### Which detector to start with

| Your data | Start with | Why |
|---|---|---|
| Spacecraft or multi-channel sensor telemetry | `RobustRandomCutForest` + `NonparametricDynamicThresholdPostprocessor` | Handles evolving multivariate regimes and applies Telemanom-style dynamic thresholds |
| One series of values with daily or weekly cycles | `SeasonalHybridESD` | Removes the cycle. Earlier anomalies in the window have little effect on it |
| One series of values without a strong cycle | `MedianAbsoluteDeviation` | Anomalies in the window have little effect on it. Uses recent values only, so it follows drift |
| Subsequence discords in a time series | `DAMP` or `SAND` | Finds unusual shapes or subsequences rather than single-point spikes |
| Several features, first try | `LODA` | Fast (~3 µs/point with `pysad[kernels]`), parameter-light, learns from every point, and supports `explain_partial` |
| Features with known value ranges | `HalfSpaceTrees` | Constant time per point, scored against the previous window |
| Many features | `xStream` | Projects points to fewer features with stream hashing |
| Network traffic or logs | `KitNet`, `MIDAS`, or `DrainLogParser` + `LODA` | `KitNet` targets packet intrusion; `MIDAS` scores graph edge streams; `DrainLogParser` parses raw log lines into event IDs |
| Abrupt distribution shifts | `DriftAdaptiveDetector` | Resets any detector automatically when a Page-Hinkley monitor detects score drift |
| A PyOD model that you already use | `ReferenceWindowModel` | Refits any batch PyOD detector on a sliding window |

These starting points come from the design of each method. They are not benchmark rankings. Compare two or three detectors on your own data, as the [guide to choosing a detector](https://pysad.readthedocs.io/en/stable/guides/choose_detector.html) shows.

<details>
<!-- BEGIN:AUTOGEN_DETECTORS -->
<summary><b>All streaming detectors</b></summary>

<br>

**Multivariate**

| Class | Method |
|---|---|
| `xStream` | xStream (Manzoor et al., KDD 2018) |
| `LODA` | Lightweight on-line detector of anomalies (Pevný, *Machine Learning* 2016) |
| `HalfSpaceTrees` | Half-Space Trees (Tan et al., IJCAI 2011) |
| `RobustRandomCutForest` | Robust Random Cut Forest (Guha et al., ICML 2016) |
| `RSForest` | RS-Forest random space tree density (Wu et al., ICDM 2014) |
| `RSHash` | RS-Hash subspace outlier detection (Sathe & Aggarwal, ICDM 2016) |
| `MStream` | MStream multi-aspect stream counts (Bhatia et al., WWW 2021) |
| `MemStream` | MemStream denoising autoencoder with FIFO memory (Bhatia et al., WWW 2022) |
| `MIDAS` | MIDAS edge counts of a graph stream (Bhatia et al., AAAI 2020) |
| `IForestASD` | Isolation Forest on sliding windows (Ding & Fei, IFAC 2013) |
| `OnlineIsolationForest` | Online Isolation Forest (Leveni et al., ICML 2024) |
| `PCBIsolationForest` | PCB-iForest isolation forest with performance counters and drift-triggered tree replacement (Heigl et al., *Electronics* 2021) |
| `KitNet` | KitNET ensemble of autoencoders (Mirsky et al., NDSS 2018) |
| `ExactStorm` | Exact-STORM distance-based outliers (Angiulli & Fassetti, CIKM 2007) |
| `ApproxStorm` | Approx-STORM distance-based outliers from a sample of the window (Angiulli & Fassetti, CIKM 2007) |
| `MCOD` | Micro-cluster-based distance-based outliers (Kontaki et al., ICDE 2011) |
| `NETS` | Set-based distance-based outliers on a cell grid (Yoon et al., PVLDB 2019) |
| `CPOD` | Core point-based distance-based outliers (Tran et al., PVLDB 2020) |
| `D3` | Distance-based outliers from a kernel density over a chain sample of a window (Subramaniam et al., VLDB 2006) |
| `ThreshLEAP` | Distance-based outliers with minimal, newest-first probing (Cao et al., ICDE 2014) |
| `IncrementalLOF` | Incremental local outlier factor (Pokrajac et al., CIDM 2007) |
| `OnlineOneClassSVM` | Online one-class SVM, NORMA (Kivinen et al., IEEE TSP 2004) |
| `CostSensitiveStreamModel` | Cost-sensitive online gradient descent with a weighted hinge loss (Wang et al., IEEE TKDE 2014) |
| `DILOF` | Density summarizing incremental LOF (Na et al., KDD 2018) |
| `MiLOF` | Memory-efficient incremental LOF with cluster summaries (Salehi et al., IEEE TKDE 2016) |
| `KELOS` | Kernel density local outliers over micro-clusters of a window (Qin et al., EDBT 2019) |
| `STARE` | Kernel density local outliers over grid cells, updated only where the window changed (Yoon et al., KDD 2020) |
| `AnyOut` | Anytime outliers by distance to the closest cluster of a ClusTree (Assent et al., DASFAA 2012) |
| `SDOstream` | Sparse data observers with exponential fading, a low-density stream model (Hartl et al., ESANN 2020) |
| `ADeMS` | Frequent Directions matrix sketch (Huang & Kasiviswanathan, VLDB 2015) |
| `FRAHST` | Fast rank-adaptive row-Householder subspace tracking (Teixeira & Milidiú, SAC 2010) |
| `GNGA` | Adaptive growing neural gas for evolving streams (Bouguelia et al., *DAMI* 2018) |
| `LocalOutlierProbability` | Local Outlier Probabilities (Kriegel et al., CIKM 2009) |
| `Inqmad` | InQMAD quantum measurement density (Gallego-Mejia et al., ICDMW 2022) |
| `SmartSifter` | Finite mixtures with discounting learning (Yamanishi et al., KDD 2000) |
| `TEDA` | Typicality and eccentricity data analytics (Angelov, EALS 2014) |
| `EXPoSE` | Expected similarity to the kernel mean embedding (Schneider et al., *Machine Learning* 2016) |
| `IDKS` | IDK-S incremental distributional kernel over a sliding window (Xu et al., AAAI 2026) |
| `FeedbackHST` | Half-Space Trees with active human-in-the-loop label feedback (Tan et al., 2011; Das et al., 2024; Das et al., 2020) |
| `StreamKMPlusPlus` | Distance to the nearest center of a StreamKM++ streaming coreset clustering (Ackermann et al., 2012) |
| `ZeroShotEmbeddingDetector` | Zero-shot OOD detector using semantic anchors (Maximum Concept Matching) (Ming et al., 2022) |
| `ABSAD` | Angle-Based Subspace Anomaly Detection (ABSAD) (Zhang et al., 2017) |
| `DenStream` | DenStream density-based streaming anomaly detector (Cao et al., 2006) |
| `OnlineKMeans` | Scores each instance by its squared Euclidean distance to the nearest center of the online k-means clustering of Liberty et al. (Liberty et al., 2016) |
| `StreamingRHF` | Scores each instance with a streaming random histogram forest (Nesic et al., 2022) |
| `SedanSpot` | Scores each edge of a graph stream by bridge anomaly on a bounded reservoir sample (Eswaran & Faloutsos, 2018) |

**Univariate**

| Class | Method |
|---|---|
| `SeasonalHybridESD` | Seasonal Hybrid ESD (Hochenbaum et al., 2017) |
| `SeasonalESD` | Seasonal ESD (Hochenbaum et al., 2017) |
| `HTM` | Hierarchical Temporal Memory, the Numenta detector of NAB, on timestamped values (Ahmad et al., *Neurocomputing* 2017) |
| `KNNCAD` | Conformalized k-NN anomaly detection (Burnaev & Ishimtsev, 2016) |
| `HoltWinters` | Holt-Winters forecasting with a seasonal confidence band and a failure window (Brutlag, USENIX LISA 2000) |
| `ChangeFinder` | Outlier and change point detection with discounting AR models (Takeuchi & Yamanishi, TKDE 2006) |
| `StreamingAutoregressiveDetector` | Streaming autoregressive forecasting residual with SDAR (Takeuchi & Yamanishi, TKDE 2006) |
| `MatrixProfile` | Matrix profile discords with STAMPI (Yeh et al., ICDM 2016) |
| `DAMP` | Left matrix profile discords with a backward search that stops early (Lu et al., KDD 2022) |
| `SpectralResidual` | Spectral residual saliency over a sliding window (Ren et al., KDD 2019) |
| `FluxEV` | Streaming fluctuation detection with extreme-value thresholds (Li et al., WSDM 2021) |
| `RelativeEntropy` | Relative entropy over windows (Wang et al., IM 2011) |
| `SAND` | Streaming subsequence anomaly detection with k-Shape clusters (Boniol et al., PVLDB 2021) |
| `MedianAbsoluteDeviation` | Median absolute deviation over a sliding window (Hochenbaum et al., 2017) |
| `StandardAbsoluteDeviation` | Running 3-sigma rule (Hochenbaum et al., 2017) |
| `OeSNNUAD` | Online evolving spiking neural network for unsupervised anomaly detection (Maciąg et al., *Neural Networks* 2021) |
| `PEWMA` | Probabilistic exponentially weighted moving average (Carter & Streilein, SSP 2012) |
| `LocalPolynomialDetector` | Local polynomial fitting outlier and change detector (Li et al., 2007) |
<!-- END:AUTOGEN_DETECTORS -->

`ReferenceWindowModel` and `OneFitModel` run any [PyOD](https://github.com/yzhao062/pyod) detector on a stream. The [detector catalog](https://pysad.readthedocs.io/en/stable/detectors.html) lists the input, setup and memory of each detector, and the [API reference](https://pysad.readthedocs.io/en/stable/api.html) lists every parameter.

</details>

## Beyond detectors

| Stage | What PySAD provides |
|---|---|
| Preprocessing | `StandardScaler`, `MinMaxScaler`, `InstanceStandardScaler`, `InstanceUnitNormScaler`, `ShingleTransformer`, `DrainLogParser`, `FunctionTransformer`, `SeasonalTrendDecomposer`, `ModifiedSTLResidualTransformer`, `OneShotSTL` |
| Projection | `StreamhashProjector`, `GaussianRandomProjector`, `SparseRandomProjector` |
| Postprocessing | Running and windowed average, max, median and z-score of scores, `NonparametricDynamicThresholdPostprocessor` (Telemanom), `ThresholdFilter`, `QuantileFilter` |
| Calibration | `AnomalyLikelihoodProbabilityCalibrator`, `ConformalProbabilityCalibrator`, `GaussianTailProbabilityCalibrator`, `SPOTProbabilityCalibrator` |
| Composition & Drift | `StreamPipeline` (`\|`), `ModelEnsemble` (`&`) with 5 score ensemblers (`Average`, `Maximum`, `Median`, `AOM`, `MOA`), `DriftAdaptiveDetector`, and 10 drift meters (`ADWINMeter`, `PageHinkleyMeter`, `KSWINMeter`, `DDMMeter`, `EDDMMeter`, `FHDDMMeter`, `HDDMAMeter`, `HDDMWMeter`) |
| Integrations | `ReferenceWindowModel`, `OneFitModel` (PyOD), `PySADToRiverAdapter`, `PredictiveAnomalyDetector` (River), `PySADToScikitLearnAdapter` (scikit-learn), `PySADToCapyMoaAdapter` (CapyMoa) |
| Evaluation & Plotting | `evaluate_stream`, `AUROCMetric`, `AUPRMetric`, `PrecisionMetric`, `RecallMetric`, `WindowedMetric`, `RollingMetric`, `plot_stream` |
| Streaming data & Stats | `ArrayStreamer`, `PandasStreamer`, `PolarsStreamer`, `CSVStreamer`, `Data` (17 labeled ODDS datasets, 58 NAB series, NASA SMAP/MSL telemetry, ULB credit-card fraud), and running statistics (`AverageMeter`, `VarianceMeter`, `DDSketchMeter`, `OnlinePeriodicityMeter`, etc.) |

## Live CLI, MCP server & optional kernels

### Live CLI: `pysad-live`

<a id="live-cli"></a>

`pip install pysad` installs the `pysad-live` command—or run it with zero install via `uvx` and pipe any CSV, whitespace-separated numbers, or JSON lines stream with `--source -`:

```bash
uvx --from pysad pysad-live --source synthetic --detector loda --calibrator conformal

# Or pipe live Wikipedia edits straight into the web dashboard:
curl -sN -A "pysad-demo" https://stream.wikimedia.org/v2/stream/recentchange \
  | jq -Rc --unbuffered '
      select(startswith("data: ")) | .[6:] | fromjson | select(.length)
      | {old: (.length.old // 0), new: (.length.new // 0), delta: ((.length.new // 0) - (.length.old // 0))}
    ' \
  | uvx --from pysad pysad-live --source - --detector loda --web
```

Add `--web` to open the dashboard in your browser, `--source data.csv` to score a file, or `--source -` to pipe from `stdin`. See the [live dashboard guide](https://pysad.readthedocs.io/en/stable/guides/live_dashboard.html) and the [CLI reference](https://pysad.readthedocs.io/en/stable/api/live.html) for all options.

### MCP server

- [`pysad.mcp`](https://pysad.readthedocs.io/en/stable/guides/mcp.html) exposes detectors, drift meters, and explanations through the Model Context Protocol (MCP). Install `pysad[mcp]`, then run `pysad-mcp` to connect an MCP client. The server auto-discovers detectors from `pysad.models.__all__` and statistics from `pysad.statistics.__all__`. Tool names use `pysad_<lowercase_name>`. Each tool includes metadata for constructor parameters and defaults.

### Optional Rust kernels & multi-language packages

Install the optional Rust extension (`pysad_kernels >= 0.2.0`) with PySAD:

```bash
pip install "pysad[kernels]"
```

When installed, PySAD automatically uses 89 Rust engines across 63 detectors, 9 preprocessors/projectors/parsers, 7 postprocessors/filters, 5 probability calibrators, 4 drift meters, 2 metrics, and fused `StreamPipeline`, `ModelEnsemble`, and `DriftAdaptiveDetector` wrappers (call `pysad.set_backend("python")` or set `PYSAD_BACKEND=python` to force pure Python). Pickles stay compatible across environments, and PySAD runs in pure NumPy without the extension.

The same Rust core crate is also published for Rust (`cargo add pysad`), C11/C++20 (`brew install selimfirat/tap/pysad`), and Node.js/browsers via WebAssembly (`npm install pysad`). See [optional Rust kernels](https://pysad.readthedocs.io/en/stable/benchmarks/kernels.html) and [installation](https://pysad.readthedocs.io/en/stable/installation.html).

## Migration guides

Use these guides to map your existing workflow to PySAD:

- [Azure AI Anomaly Detector and Metrics Advisor](https://pysad.readthedocs.io/en/stable/guides/migrate_azure.html)
- [AWS Lookout for Equipment and Kinesis RCF](https://pysad.readthedocs.io/en/stable/guides/migrate_aws.html)
- [Darts](https://pysad.readthedocs.io/en/stable/guides/migrate_darts.html)
- [Salesforce Merlion](https://pysad.readthedocs.io/en/stable/guides/migrate_merlion.html)
- [Alibi Detect](https://pysad.readthedocs.io/en/stable/guides/migrate_alibi_detect.html)
- [ADTK](https://pysad.readthedocs.io/en/stable/guides/migrate_adtk.html)
- [StatsForecast and Nixtla](https://pysad.readthedocs.io/en/stable/guides/migrate_statsforecast.html)
- [River](https://pysad.readthedocs.io/en/stable/guides/migrate_river.html)

## Contributing

We welcome issues and pull requests, and we aim to reply within a few days. Ask questions and share your projects in [Discussions](https://github.com/selimfirat/pysad/discussions). For a first contribution, choose a [good first issue](https://github.com/selimfirat/pysad/labels/good%20first%20issue). The [contributing guide](https://pysad.readthedocs.io/en/stable/contributing.html) lists the steps from the first clone to an open pull request.

PySAD follows [semantic versioning](https://semver.org/) and [trunk-based development](https://trunkbaseddevelopment.com/). Each change reaches `master` through a short-lived branch and a pull request that CI checks, and CI runs every example.
<p align="center">
  <a href="https://github.com/selimfirat/pysad/graphs/contributors"><img src="https://contrib.rocks/image?repo=selimfirat/pysad" alt="Contributors"></a>
</p>

Thanks to everyone who has reported a bug, fixed one, or improved the docs.

## Citing PySAD

If you use PySAD in a scientific publication, cite the paper:

```bibtex
@article{pysad,
  title={PySAD: A Streaming Anomaly Detection Framework in Python},
  author={Yilmaz, Selim F and Kozat, Suleyman S},
  journal={arXiv preprint arXiv:2009.02572},
  year={2020}
}
```

To cite a specific version of the software, use its Zenodo DOI. The DOI [10.5281/zenodo.22983312](https://doi.org/10.5281/zenodo.22983312) always points to the latest release. That page also lists a separate DOI for each release.

## License

PySAD is free software under the [BSD 3-Clause License](https://github.com/selimfirat/pysad/blob/master/LICENSE).

---

<p align="center">
  <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/tripod.svg" alt="Tripod, the PySAD mascot: a tripodfish that stands still on three long fins and waits for what the current brings." width="96">
</p>

<p align="center">
  If PySAD is useful to you, a star helps other people find it.<br>
  To hear about new detectors and releases, choose <b>Watch → Custom → Releases</b>.
</p>

<!-- mcp-name: io.github.selimfirat/pysad -->
