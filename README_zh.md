<p align="center"><a href="https://github.com/selimfirat/pysad/blob/master/README.md">English</a> · <b>简体中文</b></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/logo.svg" alt="PySAD" width="360">
</p>

<h3 align="center">一遍扫描，捕获每个离群点。</h3>

<p align="center">
  面向实时遥测、日志、交易与时间序列的 Python 流式异常检测库。<br>
  PySAD 在每个数据点到达时以有界内存即时打分并学习，提供经过校准的告警、漂移处理与逐点预评估——完全基于 Python、NumPy、SciPy 和 scikit-learn。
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
  <a href="https://results.pre-commit.ci/latest/github/selimfirat/pysad/master"><img src="https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fresults.pre-commit.ci%2Fbadge%2Fgithub%2Fselimfirat%2Fpysad%2Fmaster.svg&query=substring-after(%2F%2F*%5Blocal-name()%3D%27title%27%5D%2C%27%3A%20%27)&label=pre-commit.ci&style=flat-square&logo=precommit&logoColor=white&labelColor=0d1b22&color=1b7f5c" alt="pre-commit.ci status"></a>
  <a href="https://coveralls.io/github/selimfirat/pysad?branch=master"><img src="https://img.shields.io/coverallsCoverage/github/selimfirat/pysad?branch=master&style=flat-square&logo=coveralls&logoColor=white&label=coverage&labelColor=0d1b22&color=00757a" alt="Coverage"></a>
  <a href="https://pysad.readthedocs.io/en/stable/"><img src="https://img.shields.io/readthedocs/pysad?style=flat-square&logo=readthedocs&logoColor=white&label=docs&labelColor=0d1b22&color=1b7f5c" alt="Documentation"></a>
  <a href="https://github.com/selimfirat/pysad/commits/master"><img src="https://img.shields.io/github/last-commit/selimfirat/pysad?style=flat-square&label=last%20commit&labelColor=0d1b22&color=00757a" alt="Last commit"></a>
  <br>
  <a href="https://pysad.readthedocs.io/en/stable/benchmark.html"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fthroughput.json&style=flat-square&labelColor=0d1b22" alt="Median throughput"></a>
  <a href="https://selimfirat-pysad-space.static.hf.space/?tab=scaling"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fmemory.json&style=flat-square&labelColor=0d1b22" alt="三个实测检测器的最大追踪内存增长"></a>
  <a href="https://pysad.readthedocs.io/en/stable/detectors.html"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Funivariate_detectors.json&style=flat-square&labelColor=0d1b22" alt="Univariate detectors"></a>
  <a href="https://pysad.readthedocs.io/en/stable/detectors.html"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fmultivariate_detectors.json&style=flat-square&labelColor=0d1b22" alt="Multivariate detectors"></a>
</p>

<p align="center"><sub>吞吐量：已记录 ODDS 运行的中位数。内存：三个检测器在预热后处理 100 万个点期间的最大追踪增长。</sub></p>

<p align="center">
  <a href="https://pysad.readthedocs.io/en/stable/"><b>文档</b></a> ·
  <a href="https://pysad.readthedocs.io/en/latest/use_cases.html"><b>真实应用场景</b></a> ·
  <a href="https://pysad.readthedocs.io/en/stable/getting_started.html">入门</a> ·
  <a href="https://pysad.readthedocs.io/en/stable/cheatsheet.html">快速参考</a> ·
  <a href="#live-cli">实时 CLI</a> ·
  <a href="https://pysad.readthedocs.io/en/stable/guides/index.html">操作指南</a> ·
  <a href="https://pysad.readthedocs.io/en/stable/benchmark.html">基准测试</a> ·
  <a href="https://pysad.readthedocs.io/en/stable/detectors.html">检测器</a> ·
  <a href="https://pysad.readthedocs.io/en/stable/api.html">API</a> ·
  <a href="https://huggingface.co/spaces/selimfirat/pysad-space">PySAD Space</a> ·
  <a href="https://selimfirat-pysad-space.static.hf.space/?tab=playground">演练场</a> ·
  <a href="https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb">交互式笔记本</a> ·
  <a href="https://selimfirat-pysad-space.static.hf.space/?tab=selector">检测器选型器</a> ·
  <a href="https://colab.research.google.com/github/selimfirat/pysad/blob/master/examples/quickstart.ipynb">在 Colab 中试用</a>
</p>

<p align="center">
  如果 PySAD 对你有帮助，欢迎在 GitHub 上<a href="https://github.com/selimfirat/pysad"><b>为本仓库点亮 Star</b></a>——这有助于更多人发现该项目并支持持续维护。
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/stream-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/stream-light.svg">
    <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/stream-light.svg" alt="三个传感器的读数从左向右流入。鲁棒随机切割森林在每个点到达时为其打分。共形校准在一个尖峰、一段短暂的平台和一个低谷处发出告警。" width="100%">
  </picture>
</p>

<p align="center"><sub>鲁棒随机切割森林（Robust Random Cut Forest）逐点为三个合成传感器的读数打分。共形校准把每个分数转换为它所超过的近期分数的比例，并在该值达到 0.995 时发出告警。</sub></p>

## 为真实世界的数据流而生

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/applications-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/applications-light.svg">
    <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/applications-light.svg" alt="PySAD 赋能的六大真实流式异常检测领域：航天与卫星遥测、金融欺诈与支付、AIOps 与日志流、工业物联网与传感器、网络安全，以及交通与需求激增，展示实时信号、异常告警与可组合 PySAD 流水线。" width="100%">
  </picture>
</p>

<p align="center"><sub>六大生产领域：PySAD 在每个事件到达时一遍扫描完成打分与更新，无需等待离线重训或保存全部历史流。</sub></p>

| 领域 | 真实流式场景与挑战 | 可组合 PySAD 流水线 | 方案蓝图与可运行示例 |
|---|---|---|---|
| **航天与卫星遥测** | 轨道状态与任务阶段不断演化的多通道航天器遥测（NASA `SMAP` 与 `MSL`） | `StandardScaler() \| RobustRandomCutForest() \| NonparametricDynamicThresholdPostprocessor()` | [应用指南](https://pysad.readthedocs.io/en/latest/use_cases.html#use-case-space-telemetry) · [漂移笔记本](https://github.com/selimfirat/pysad/blob/master/examples/concept_drift_and_adaptation.ipynb) |
| **金融欺诈与支付** | 亚毫秒级逐笔交易风险打分与实时特征归因（`ULB` 30 维信用卡欺诈） | `LODA() \| ConformalProbabilityCalibrator() \| ThresholdFilter(0.99)`（配合 `explain_partial`） | [应用指南](https://pysad.readthedocs.io/en/latest/use_cases.html#use-case-financial-fraud) · [可解释性笔记本](https://github.com/selimfirat/pysad/blob/master/examples/interpretability.ipynb) |
| **AIOps 与日志流** | 原始非结构化服务器日志行与集群监控指标（`SMD`） | `DrainLogParser() \| ShingleTransformer(4) \| LODA() \| ConformalProbabilityCalibrator()` | [应用指南](https://pysad.readthedocs.io/en/latest/use_cases.html#use-case-aiops-logs) · [流水线指南](https://pysad.readthedocs.io/en/stable/guides/pipelines.html) |
| **工业物联网与传感器** | 存在概念漂移的涡轮机、泵站与产线多传感器遥测 | `DriftAdaptiveDetector(lambda: LODA()) \| SPOTProbabilityCalibrator()` | [应用指南](https://pysad.readthedocs.io/en/latest/use_cases.html#use-case-industrial-iot) · [AWS Lookout 迁移指南](https://pysad.readthedocs.io/en/stable/guides/migrate_aws.html) |
| **网络安全** | 高吞吐网络数据包流（`KDD`）与动态主机连接边图流 | `KitNet()`（数据包特征）或 `MIDAS()`（图边流） | [应用指南](https://pysad.readthedocs.io/en/latest/use_cases.html#use-case-network-security) · [Kafka 与服务部署指南](https://pysad.readthedocs.io/en/stable/guides/serving.html) |
| **交通与需求激增** | 具有日/周周期的客流与业务需求突变（NAB NYC Taxi） | `SeasonalHybridESD(period=48)` 或 `FluxEV(period=48)` | [应用指南](https://pysad.readthedocs.io/en/latest/use_cases.html#use-case-traffic-demand) · [NYC Taxi 笔记本](https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb) |

## 在科研与工业界的应用

[Google Scholar](https://scholar.google.com/scholar?cites=3884618599898298487) 上有 60 多篇论文引用了 PySAD，GitHub 上有 [30 多个公开仓库](https://github.com/selimfirat/pysad/network/dependents) 依赖它，覆盖航天遥测、云基础设施、智能制造、能源与网络安全等领域：

| 领域 | 论文 / 项目与机构 | PySAD 的使用方式 |
|---|---|---|
| **航天与卫星遥测** | **StrAD** — Parrino 等，CNRS / Inria / ENS-PSL / EDF R&D（KDD 2026）· [论文](https://inria.hal.science/hal-05654228) · [代码](https://github.com/magaliparrino/StrAD) | 直接在 NASA **SMAP** 卫星遥测、NASA **MSL**（好奇号火星车）遥测、SMD 服务器、SWaT 工控水处理与信用卡欺诈等 17 条真实流上运行 PySAD 的 `RobustRandomCutForest`、`HalfSpaceTrees`、`RSHash` 与 `LODA`。此外，航天器在线遥测文献也引用了 PySAD（[Yue 等，SPIE MeETech 2026](https://doi.org/10.1117/12.3124298)）。 |
| **云基础设施与数据库遥测** | **SEAD** — Shah 等，Amazon Web Services（ICML 2025）· [论文](https://proceedings.mlr.press/v267/shah25c.html) | 将 PySAD 的 `IForestASD`、`xStream` 与 `RobustRandomCutForest` 作为无监督在线集成的基检测器，在 14 条公开数据流和 AWS 内部多服务器数据库云遥测流上进行了评估。 |
| **超算日志、入侵与卫星数据** | **METER** — Zhu 等，北京理工大学 / 新加坡国立大学 / 浙江大学（PVLDB 2023）· [论文](https://arxiv.org/abs/2312.16831) | 使用 PySAD 在 470 万条 Blue Gene/L 超算日志、NSL-KDD/KDD99 网络入侵流和多光谱卫星数据上评估了七种流式检测器。 |
| **实时网络入侵检测** | **AutoZeekWatch** — 纽约大学高速研究网络（NYU HSRN）· [代码](https://github.com/NYU-HSRN-Network-Data-Science-Group/AutoZeekWatch) | 将 `pysad.models.KitNet` 嵌入可部署的多进程实时入侵检测工具，持续为在线 Zeek 网络流量日志打分。 |
| **工业制造与预测性维护** | **Dynamic Classifier Auditing** — Mateo 等，瓦伦西亚大学（*Applied Sciences* 2025）· [论文](https://arxiv.org/abs/2405.11960) | 基于 PySAD 的滑动窗口流式框架，在工业包装机传感器流上实时审计预测性维护分类器的决策可靠性。 |
| **能源与天然气井监测** | **Abnormal Status in Natural Gas Wells** — Cao 等（ADMA 2024）· [论文](https://doi.org/10.1007/978-981-96-0811-9_8) · [代码](https://github.com/charles-cao/Anomaly-detection-in-natural-gas-wells) | 运行七种 PySAD 检测器（`HalfSpaceTrees`、`IForestASD`、`LODA`、`RobustRandomCutForest`、`RSHash`、`ExactStorm`、`xStream`）识别天然气井的异常运行状态。 |
| **物联网与智慧农渔业** | **DQAT** — Romero & Suyama（SBrT 2024）· [代码](https://github.com/RomeroCode/DQAT) | 直接基于 PySAD 与 River 构建事件驱动的物联网实时数据质量保障框架，并在农业与水产养殖传感器流上验证。 |

完整领域蓝图与端到端流水线请参阅[真实应用场景与案例指南](https://pysad.readthedocs.io/en/latest/use_cases.html#used-in-research-and-industry)。

## 安装与快速开始

```bash
pip install pysad
```

或通过 Conda / Mamba / Pixi 安装（`conda install -c conda-forge pysad`）。PySAD 支持 Linux、macOS 和 Windows 上的 Python 3.11 至 3.14，核心检测器无需额外可选依赖或 JVM。从 `master` 安装最新开发版：`pip install git+https://github.com/selimfirat/pysad.git`。

[![Open in PySAD Space](https://img.shields.io/badge/Hugging%20Face-PySAD%20Space-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22)](https://huggingface.co/spaces/selimfirat/pysad-space)
[![Playground & Notebooks](https://img.shields.io/badge/Playground-WebAssembly-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22)](https://selimfirat-pysad-space.static.hf.space/?tab=playground)
[![Open in JupyterLite](https://img.shields.io/badge/JupyterLite-Notebooks-00757a?style=flat-square&logo=jupyter&logoColor=white&labelColor=0d1b22)](https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb)
[![Open in Colab](https://img.shields.io/badge/Colab-Open%20Notebook-00757a?style=flat-square&logo=googlecolab&logoColor=white&labelColor=0d1b22)](https://colab.research.google.com/github/selimfirat/pysad/blob/master/examples/quickstart.ipynb)

### 逐点为数据流打分

```python
import numpy as np
from pysad.evaluation import AUROCMetric
from pysad.models import LODA
from pysad.utils import ArrayStreamer

# 一个包含 2,000 个点、4 个特征的数据流。每隔 50 个点有一个异常点。
rng = np.random.default_rng(42)
X = rng.normal(size=(2000, 4))
y = np.zeros(2000, dtype=int)
y[::50] = 1
X[y == 1, :2] += 3  # 在四个特征中的两个上平移异常点

model = LODA(random_state=0)
metric = AUROCMetric()

for x, label in ArrayStreamer().iter(X, y):
    score = model.fit_score_partial(x)  # 先为 x 打分，再从中学习
    metric.update(label, score)

print(f"AUROC: {metric.get():.3f}")  # 输出 AUROC: 0.961
```

### 把分数转换为校准告警

分数越高始终表示越异常，但原始分数没有固定尺度。使用 `|` 将检测器与 `ConformalProbabilityCalibrator`（或用于极值阈值的 `SPOTProbabilityCalibrator`）串联成流水线，将分数映射到 `[0, 1]` 并在接近 `1` 时告警：

```python
from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

pipeline = LODA(random_state=0) | ConformalProbabilityCalibrator(window_size=500)

alerts = []
for t, x in enumerate(ArrayStreamer().iter(X)):
    calibrated = pipeline.fit_score_partial(x)
    if t >= 200 and calibrated >= 0.99:  # 跳过短暂的预热阶段
        alerts.append(t)

# 输出：19 alerts, 15 of them true anomalies
print(f"{len(alerts)} alerts, {y[alerts].sum()} of them true anomalies")
```

### 在线解析原始日志并解释告警

使用 `DrainLogParser` 实时解析非结构化日志行，并在一条可组合流水线中检测异常日志序列：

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

使用 `LODA.explain_partial()` 对导致多变量异常分数的特征贡献进行排序：

```python
rng = np.random.default_rng(0)
X_train = rng.normal(size=(2000, 8))
detector = LODA(random_state=0).fit(X_train)

point = rng.normal(size=8)
point[[2, 5]] += 6.0  # 平移特征 2 和 5

contributions = detector.explain_partial(point)
print(
    f"Score: {detector.score_partial(point):.2f}, top features: {contributions.argsort()[::-1].tolist()[:2]}"
)
# 输出：Score: 2.81, top features: [2, 5]
```

### 接入 Kafka、Polars 与 PyOD

检测器每次接收一个点的 NumPy 数组，因此任何流式循环都可以直接接入——Kafka/Redpanda 消费者、WebSocket、CSV 读取器或 PyFlink 算子：

```python
import json

for message in consumer:  # 例如一个 Kafka 消费者
    x = np.asarray(json.loads(message.value)["features"], dtype=float)
    score = model.fit_score_partial(x)
```

`ArrayStreamer`、`PandasStreamer`、`PolarsStreamer` 和 `CSVStreamer` 可以逐行回放数组、DataFrame 与 CSV 文件，便于离线实验。封装任意 [PyOD](https://github.com/yzhao062/pyod) 批处理检测器并在滑动窗口上定期重新训练（`pip install pyod`）：

```python
from pyod.models.iforest import IForest
from pysad.integrations import ReferenceWindowModel

# 在最近 200 个点上训练批处理孤立森林，每 50 个点重新训练一次。
model = ReferenceWindowModel(IForest, window_size=200, sliding_size=50, initial_window_X=X[:100])
for x in ArrayStreamer().iter(X[100:]):
    score = model.fit_score_partial(x)
```

PySAD 还提供 `PySADToRiverAdapter` 与 `PredictiveAnomalyDetector` 以接入 [River](https://github.com/online-ml/river) 流水线、`PySADToScikitLearnAdapter` 以接入 [scikit-learn](https://scikit-learn.org/) 流水线，以及 `PySADToCapyMoaAdapter` 用于在不安装 CapyMoa 或 Java 的情况下接入 [CapyMoa](https://github.com/adaptive-machine-learning/CapyMOA) 数据流。更多完整流程请参阅[真实应用场景](https://pysad.readthedocs.io/en/latest/use_cases.html)、[入门教程](https://pysad.readthedocs.io/en/stable/getting_started.html)、[操作指南](https://pysad.readthedocs.io/en/stable/guides/index.html)与 [API 参考](https://pysad.readthedocs.io/en/stable/api.html)。

## 为什么选择 PySAD

批处理检测器需要拿到完整数据集才能建立模型。流式检测器在数据点到达时即时更新，无需等待完整数据集。PySAD 为多变量和单变量数据流提供统一的逐点打分与学习接口，支持概念漂移数据流。

<table>
<tr>
<td width="50%" valign="top">

#### 为数据流而生

每个检测器都通过 `fit_partial`、`score_partial` 和 `fit_score_partial` 一次学习并评分一个点。大多数检测器只保存有界窗口、概要结构（sketch）或一组树，而不是整个数据流历史。

</td>
<td width="50%" valign="top">

#### 来自已发表论文的检测器

覆盖多变量与单变量流：稳健/季节性统计方法（`MAD`、`SeasonalHybridESD`、`FluxEV`）、随机森林与概要结构（`LODA`、`HalfSpaceTrees`、`RobustRandomCutForest`、`RSHash`、`xStream`）、子序列（`DAMP`、`MatrixProfile`、`SAND`）、图流（`MIDAS`）以及 10 个漂移监测器（`ADWINMeter`、`PageHinkleyMeter`、`DriftAdaptiveDetector`）。

</td>
</tr>
<tr>
<td valign="top">

#### 统一尺度的校准告警

`ConformalProbabilityCalibrator`、基于极值理论的 `SPOTProbabilityCalibrator` 和 `GaussianTailProbabilityCalibrator` 将任意原始分数映射到 `[0, 1]`，并可配合 `ThresholdFilter`、`QuantileFilter` 与 `NonparametricDynamicThresholdPostprocessor` 输出二值告警。

</td>
<td valign="top">

#### 开箱即用的流式评估

`evaluate_stream`、`ArrayStreamer`、`PandasStreamer`、`PolarsStreamer` 和 `CSVStreamer` 可逐点回放流数据；`AUROCMetric`、`AUPRMetric` 和 `WindowedMetric` 逐点更新指标，覆盖 17 个带标签的 ODDS 数据集、58 条 NAB 序列、NASA SMAP/MSL 遥测与 ULB 信用卡欺诈数据集。

</td>
</tr>
<tr>
<td valign="top">

#### 可组合流水线与特征归因

使用 `|` 串联预处理、投影、日志解析（`DrainLogParser`）、检测、后处理与校准，使用 `&` 集成多个检测器，并通过 `LODA.explain_partial()` 解释触发告警的关键特征。

</td>
<td valign="top">

#### 融入现有机器学习栈

通过 `ReferenceWindowModel` 在滑动窗口上运行任意 [PyOD](https://github.com/yzhao062/pyod) 批处理检测器，通过 `PySADToRiverAdapter` 或 `PySADToScikitLearnAdapter` 将 PySAD 检测器接入 [River](https://github.com/online-ml/river) 或 scikit-learn 流水线，通过 `PredictiveAnomalyDetector` 为 River 预测器打分，或通过 `PySADToCapyMoaAdapter` 接入 CapyMoa 流式接口，且无需安装 CapyMoa 或 Java。

</td>
</tr>
</table>

[PyOD](https://github.com/yzhao062/pyod) 等批处理离群点检测器在固定数据集上训练，要利用新数据就必须重新训练。[River](https://github.com/online-ml/river) 和 [CapyMOA](https://github.com/adaptive-machine-learning/CapyMOA) 等通用在线学习框架把异常检测当作众多模块之一（且 CapyMOA 依赖 Java）。PySAD 专注于流式异常检测：纯 NumPy/SciPy 高性能检测器、流水线组合、分数校准、漂移处理与逐点预评估一体化。

## 基准测试与库对比

PySAD 采用逐点预评估（使用默认参数与随机种子 0，在学习每个点之前先由 `fit_score_partial` 为其打分）测试所有检测器：

- **多变量数据流**：在 [ODDS](http://odds.cs.stonybrook.edu/) 的 17 个数据集以及 18 条包含真实漂移的数据流（`KDD http`、`INSECTS`、`SMD`、`SMAP`、`MSL`）上进行评估，并附带高达 1,000 维的维度扩展测试及 100 万点内存稳定性验证。
- **单变量数据流**：在 Numenta 异常基准（NAB）全部 58 条序列上使用官方 NAB 评分器评估（`HTM` 达到 `64.2`，`RelativeEntropy` 达到 `58.9`，`KNNCAD` 复现官方 `58.0` 榜单成绩），并包含 UCR 时间序列异常档案库评估。

在流式评估开始前，每项基准都会使用所评估数据点的最小值与最大值将每个特征缩放到 `[0, 1]`（请参阅[评估方法](https://pysad.readthedocs.io/en/stable/benchmarks/methodology.html)）。真实在线数据流无法预先获知未来的取值范围；仅依据初始前缀进行因果缩放可能会改变部分数据流上的 AUROC 与检测器排名，尤其是 `HalfSpaceTrees` 和 `RSHash` 等有界网格检测器。在实际在线流中，请从历史数据或已知物理上下限获取范围。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/comparison-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/comparison-light.svg">
    <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/comparison-light.svg" alt="在 17 个 ODDS 数据集上对比 PySAD、River、CapyMOA 与 PyOD 的吞吐量（点/秒）和平均 AUROC 散点图。" width="100%">
  </picture>
</p>

<p align="center"><sub>同硬件、17 个 ODDS 数据集上的逐点预评估基准测试（默认参数，种子 0；特征按每条评估数据流的最小值与最大值缩放到 [0, 1]）。PySAD 检测器占据右上角的速度与精度前沿。</sub></p>

### 17 个 ODDS 数据集上的同算法横向对比

在完全一致的逐点预评估协议（[`benchmarks/compare.py`](https://github.com/selimfirat/pysad/blob/master/benchmarks/compare.py)）下对比同一算法在不同库中的表现：

| 算法 | PySAD (AUROC / ms/点) | 其他库 (AUROC / ms/点) | 对比结果 |
|---|---|---|---|
| `LODA` | **0.811** / **0.003 ms** | River `0.771` / `0.26 ms` · CapyMOA `0.715` / `1.16 ms` · StreamAD `0.673` / `0.36 ms` | AUROC 高 +0.040 至 +0.138，**速度提升 87×–387×** |
| `HalfSpaceTrees` | **0.818** / **0.007 ms** | River `0.702` / `0.03 ms` · CapyMOA `0.500` / `0.01 ms` | 相比 River **AUROC 提升 +0.116**，**速度提升 1.4×–4.3×** |
| `IncrementalLOF` | **0.693** / **0.07 ms** | River `0.693` / `9.86 ms` | 精度持平，**速度提升 141×** |
| `RobustRandomCutForest` | **0.816** / **0.45 ms** | CapyMOA `0.808` / `74.97 ms` | **AUROC 高 +0.008**，**速度提升 167×**，无需 Java |
| `RSHash` | **0.834** / **0.007 ms** | CapyMOA `0.621` / `2.13 ms` | **AUROC 高 +0.213**，**速度提升 304×** |
| `OnlineOneClassSVM` | **0.713** / `0.007 ms` | River `0.477` / **<0.01 ms** | **AUROC 高 +0.236** |

<sub>PySAD（启用 `pysad[kernels]`）、River 0.27.0、CapyMOA 0.15.1 与 PyOD 3.6.9（通过 `ReferenceWindowModel`）在同一台机器上运行；StreamAD 0.3.1 需要 Python `&lt;3.12` 与 NumPy 1（因 StreamAD 的 `HSTreeDetector`、`RShashDetector` 和 `xStreamDetector` 返回的分数符号相反导致 AUROC 低于 0.5，表格仅列出方向一致的 `LODA`）。所有库均接收相同的 `[0, 1]` 全流最小-最大缩放输入；关于因果缩放的注意事项，请参阅[评估方法](https://pysad.readthedocs.io/en/stable/benchmarks/methodology.html)。完整结果请参阅 [基准测试](https://pysad.readthedocs.io/en/stable/benchmark.html) 与 [库对比详情](https://pysad.readthedocs.io/en/stable/comparisons/index.html)（含 River、CapyMOA、StreamAD、PyOD、Alibi Detect 与 Darts）。</sub>

如需将 PySAD 检测器与 River 的流式检测器对比，请运行 `benchmarks/compare_river_adapter.py`。它会通过 `PySADToRiverAdapter` 在相同的打乱并缩放后的 ODDS 数据点上与 River 对比每个 PySAD 检测器，并将各检测器在各数据集上的 AUROC、AUPR 和每点毫秒数写入 `benchmarks/results/comparison_river_adapter.csv`。River 为可选依赖；未安装时该脚本会打印提示信息且不写出文件。

## 检测器

### 从哪个检测器开始

| 你的数据 | 首选 | 原因 |
|---|---|---|
| 航天器或多通道传感器遥测 | `RobustRandomCutForest` + `NonparametricDynamicThresholdPostprocessor` | 适应演化中的多变量工况并应用 Telemanom 风格动态阈值 |
| 具有日周期或周周期的单变量序列 | `SeasonalHybridESD` | 去除周期成分。窗口中较早出现的异常对它影响很小 |
| 没有明显周期的单变量序列 | `MedianAbsoluteDeviation` | 窗口中的异常对它影响很小。只使用近期的值，因此能跟随漂移 |
| 时间序列中的异常子序列 | `DAMP` 或 `SAND` | 识别异常波形子序列，而不仅是单点尖峰 |
| 多个特征，初次尝试 | `LODA` | 极快（使用 `pysad[kernels]` 时约 3 µs/点），参数少，逐点学习并支持 `explain_partial` |
| 特征取值范围已知 | `HalfSpaceTrees` | 每个点的处理时间恒定，以上一个窗口为参照打分 |
| 特征很多 | `xStream` | 用流式哈希把数据点投影到更少的特征上 |
| 网络流量或日志 | `KitNet`、`MIDAS` 或 `DrainLogParser` + `LODA` | `KitNet` 面向数据包入侵；`MIDAS` 检测图边流；`DrainLogParser` 将原始日志解析为事件 ID |
| 分布发生突变（概念漂移） | `DriftAdaptiveDetector` | 当 Page-Hinkley 监测到分数漂移时自动重置任意检测器 |
| 你已在使用的 PyOD 模型 | `ReferenceWindowModel` | 在滑动窗口上反复重新训练任意 PyOD 批处理模型 |

以上建议来自每种方法的设计，而不是基准测试排名。请按照 [检测器选择指南](https://pysad.readthedocs.io/en/stable/guides/choose_detector.html) 中的方法，在你自己的数据上比较两到三个检测器。

<details>
<summary><b>全部流式检测器</b></summary>

<br>

**多变量**

| 类 | 方法 |
|---|---|
| `xStream` | xStream (Manzoor et al., KDD 2018) |
| `LODA` | LODA 轻量级在线异常检测器 (Pevný, *Machine Learning* 2016) |
| `HalfSpaceTrees` | Half-Space Trees (Tan et al., IJCAI 2011) |
| `RobustRandomCutForest` | Robust Random Cut Forest (Guha et al., ICML 2016) |
| `RSForest` | RS-Forest 随机空间树密度估计 (Wu et al., ICDM 2014) |
| `RSHash` | RS-Hash 子空间离群点检测 (Sathe & Aggarwal, ICDM 2016) |
| `MStream` | MStream 多方面数据流计数 (Bhatia et al., WWW 2021) |
| `MemStream` | MemStream 去噪自编码器与先进先出记忆 (Bhatia et al., WWW 2022) |
| `MIDAS` | MIDAS 图数据流的边计数 (Bhatia et al., AAAI 2020) |
| `IForestASD` | 滑动窗口上的孤立森林 (Ding & Fei, IFAC 2013) |
| `OnlineIsolationForest` | 在线孤立森林 (Leveni et al., ICML 2024) |
| `PCBIsolationForest` | 带性能计数器并在检测到漂移后替换树的 PCB-iForest 孤立森林 (Heigl et al., *Electronics* 2021) |
| `KitNet` | KitNET 自编码器集成 (Mirsky et al., NDSS 2018) |
| `ExactStorm` | Exact-STORM 基于距离的离群点检测 (Angiulli & Fassetti, CIKM 2007) |
| `ApproxStorm` | 基于窗口采样的 Approx-STORM 距离离群点检测 (Angiulli & Fassetti, CIKM 2007) |
| `MCOD` | 基于微簇的距离离群点检测 (Kontaki et al., ICDE 2011) |
| `NETS` | 基于网格集合处理的距离离群点检测 (Yoon et al., PVLDB 2019) |
| `CPOD` | 基于核心点的距离离群点检测 (Tran et al., PVLDB 2020) |
| `D3` | 基于窗口链式样本核密度估计的距离离群点检测 (Subramaniam et al., VLDB 2006) |
| `ThreshLEAP` | 基于最小探测与最新优先探测的距离离群点检测 (Cao et al., ICDE 2014) |
| `IncrementalLOF` | 增量局部离群因子 (Pokrajac et al., CIDM 2007) |
| `OnlineOneClassSVM` | 在线单类支持向量机 NORMA (Kivinen et al., IEEE TSP 2004) |
| `CostSensitiveStreamModel` | 带加权铰链损失的成本敏感在线梯度下降 (Wang et al., IEEE TKDE 2014) |
| `DILOF` | 密度汇总增量局部离群因子 (Na et al., KDD 2018) |
| `MiLOF` | 带聚类摘要的高内存效率增量 LOF (Salehi et al., IEEE TKDE 2016) |
| `KELOS` | 基于窗口微簇的核密度局部离群点检测 (Qin et al., EDBT 2019) |
| `STARE` | 基于网格单元的核密度局部离群点检测，仅更新窗口变化的区域 (Yoon et al., KDD 2020) |
| `AnyOut` | 基于 ClusTree 最近簇距离的随时离群点检测 (Assent et al., DASFAA 2012) |
| `SDOstream` | 带指数衰减的稀疏数据观测器低密度流模型 (Hartl et al., ESANN 2020) |
| `ADeMS` | Frequent Directions 矩阵概要 (Huang & Kasiviswanathan, VLDB 2015) |
| `FRAHST` | 快速秩自适应行 Householder 子空间跟踪 (Teixeira & Milidiú, SAC 2010) |
| `GNGA` | 面向演化数据流的自适应生长神经气 (Bouguelia et al., *DAMI* 2018) |
| `LocalOutlierProbability` | 局部离群概率 (Kriegel et al., CIKM 2009) |
| `Inqmad` | InQMAD 量子测量密度估计 (Gallego-Mejia et al., ICDMW 2022) |
| `SmartSifter` | 基于带折扣学习的有限混合模型 (Yamanishi et al., KDD 2000) |
| `TEDA` | 典型性与离心率数据分析 (Angelov, EALS 2014) |
| `EXPoSE` | 与核均值嵌入的期望相似度 (Schneider et al., *Machine Learning* 2016) |
| `IDKS` | IDK-S 滑动窗口上的增量分布核 (Xu et al., AAAI 2026) |
| `FeedbackHST` | 带主动人机协同标签反馈的 Half-Space Trees (Tan et al., 2011; Das et al., JAIR 2024) |
| `StreamKMPlusPlus` | 基于 StreamKM++ 流式核心集聚类的最近中心距离 (Ackermann et al., ACM JEA 2012) |
| `ZeroShotEmbeddingDetector` | 基于语义锚点最大概念匹配的零样本分布外检测 (Ming et al., NeurIPS 2022) |
| `ABSAD` | 基于角度的子空间异常检测 (ABSAD) (Zhang et al., 2017) |
| `DenStream` | 密度基准流式异常检测器 (DenStream) (Cao et al., 2006) |
| `OnlineKMeans` | 在线 K-Means 聚类按到最近中心的平方欧氏距离对每个实例打分 (Liberty et al., 2016) |
| `StreamingRHF` | 流式随机直方林对每个实例打分 (Nesic et al., 2022) |

**单变量**

| 类 | 方法 |
|---|---|
| `SeasonalHybridESD` | Seasonal Hybrid ESD (Hochenbaum et al., 2017) |
| `SeasonalESD` | Seasonal ESD (Hochenbaum et al., 2017) |
| `HTM` | 层级时间记忆（NAB 的 Numenta 检测器），输入为带时间戳的值 (Ahmad et al., *Neurocomputing* 2017) |
| `KNNCAD` | 共形 k 近邻异常检测 (Burnaev & Ishimtsev, 2016) |
| `HoltWinters` | 基于季节性置信带与失败窗口的 Holt-Winters 预测 (Brutlag, USENIX LISA 2000) |
| `ChangeFinder` | 基于折扣学习自回归模型的离群点与变化点检测 (Takeuchi & Yamanishi, TKDE 2006) |
| `StreamingAutoregressiveDetector` | 基于 SDAR 算法的流式自回归预测残差 (Takeuchi & Yamanishi, TKDE 2006) |
| `MatrixProfile` | 基于 STAMPI 的矩阵轮廓异常子序列 (Yeh et al., ICDM 2016) |
| `DAMP` | 提前停止向后搜索的左矩阵轮廓异常子序列 (Lu et al., KDD 2022) |
| `SpectralResidual` | 滑动窗口上的谱残差显著性 (Ren et al., KDD 2019) |
| `FluxEV` | 基于极值阈值的流式波动异常检测 (Li et al., WSDM 2021) |
| `RelativeEntropy` | 基于窗口的相对熵 (Wang et al., IM 2011) |
| `SAND` | 基于 k-Shape 聚类的流式子序列异常检测 (Boniol et al., PVLDB 2021) |
| `MedianAbsoluteDeviation` | 滑动窗口上的中位数绝对偏差 (Hochenbaum et al., 2017) |
| `StandardAbsoluteDeviation` | 在线 3-sigma 规则 (Hochenbaum et al., 2017) |
| `OeSNNUAD` | 用于无监督异常检测的在线演化脉冲神经网络 (Maciąg et al., *Neural Networks* 2021) |
| `PEWMA` | 概率指数加权移动平均 (Carter & Streilein, SSP 2012) |
| `LocalPolynomialDetector` | 基于局部多项式拟合的离群点与变化点检测器 (Li et al., 2007) |

`ReferenceWindowModel` 和 `OneFitModel` 可以在数据流上运行任意 [PyOD](https://github.com/yzhao062/pyod) 检测器。[检测器目录](https://pysad.readthedocs.io/en/stable/detectors.html) 列出了每个检测器的输入、配置和内存占用，[API 参考](https://pysad.readthedocs.io/en/stable/api.html) 列出了所有参数。

</details>

## 检测器之外

| 阶段 | PySAD 提供的内容 |
|---|---|
| 预处理 | `StandardScaler`、`MinMaxScaler`、`InstanceStandardScaler`、`InstanceUnitNormScaler`、`ShingleTransformer`、`DrainLogParser`、`FunctionTransformer`、`SeasonalTrendDecomposer`、`ModifiedSTLResidualTransformer`、`OneShotSTL` |
| 投影 | `StreamhashProjector`、`GaussianRandomProjector`、`SparseRandomProjector` |
| 后处理 | 累计及窗口化的分数均值、最大值、中位数、z 分数，`NonparametricDynamicThresholdPostprocessor`（Telemanom），`ThresholdFilter`，`QuantileFilter` |
| 校准 | `AnomalyLikelihoodProbabilityCalibrator`、`ConformalProbabilityCalibrator`、`GaussianTailProbabilityCalibrator`、`SPOTProbabilityCalibrator` |
| 组合与漂移 | `StreamPipeline`（`\|`）、`ModelEnsemble`（`&`，含 5 种分数集成器：`Average`、`Maximum`、`Median`、`AOM`、`MOA`）、`DriftAdaptiveDetector` 以及 10 种漂移检测器（`ADWINMeter`、`PageHinkleyMeter`、`KSWINMeter`、`DDMMeter`、`EDDMMeter`、`FHDDMMeter`、`HDDMAMeter`、`HDDMWMeter`） |
| 生态集成 | `ReferenceWindowModel`、`OneFitModel`（PyOD），`PySADToRiverAdapter`、`PredictiveAnomalyDetector`（River），`PySADToScikitLearnAdapter`（scikit-learn），`PySADToCapyMoaAdapter`（CapyMoa） |
| 评估与可视化 | `evaluate_stream`、`AUROCMetric`、`AUPRMetric`、`PrecisionMetric`、`RecallMetric`、`WindowedMetric`、`RollingMetric`、`plot_stream` |
| 流式数据与统计量 | `ArrayStreamer`、`PandasStreamer`、`PolarsStreamer`、`CSVStreamer`、`Data`（17 个 ODDS 数据集、58 条 NAB 序列、NASA SMAP/MSL 遥测、ULB 信用卡欺诈），以及在线统计量（`AverageMeter`、`VarianceMeter`、`DDSketchMeter`、`OnlinePeriodicityMeter` 等） |

## 实时 CLI、MCP 服务器与可选内核

### 实时命令行工具：`pysad-live`

<a id="live-cli"></a>

安装 `pysad` 时会自动提供 `pysad-live` 命令。在终端中实时为数据流打分：

```bash
pysad-live --source synthetic --detector loda --calibrator conformal
```

添加 `--web` 可在浏览器中打开仪表盘，或通过 `--source data.csv` 为自己的 CSV 文件打分。所有参数请参阅[实时仪表盘指南](https://pysad.readthedocs.io/en/stable/guides/live_dashboard.html)与 [CLI 参考](https://pysad.readthedocs.io/en/stable/api/live.html)。

### MCP 服务器

- [`pysad.mcp`](https://pysad.readthedocs.io/en/stable/guides/mcp.html) 通过 Model Context Protocol (MCP) 暴露检测器、漂移检测器与特征归因功能。安装 `pysad[mcp]` 后运行 `pysad-mcp` 即可连接 MCP 客户端。服务端会自动从 `pysad.models.__all__` 与 `pysad.statistics.__all__` 发现组件，工具名称为 `pysad_<lowercase_name>`，并附带构造参数与默认值的元数据。

### 可选 Rust 内核与多语言发行版

安装带可选 Rust 扩展（`pysad_kernels >= 0.2.0`）的 PySAD：

```bash
pip install "pysad[kernels]"
```

安装后，PySAD 会自动为 38 个检测器、4 个漂移监测器、4 个预处理器/校准器、3 个后处理器、2 个流式指标，以及融合执行的 `StreamPipeline`、`ModelEnsemble` 和 `DriftAdaptiveDetector` 启用 Rust 加速（可通过 `pysad.set_backend("python")` 或环境变量 `PYSAD_BACKEND=python` 切回纯 Python）。无扩展环境下会自动回退到纯 NumPy，且 pickle 文件在有无扩展环境间通用。

同一 Rust 核心库也独立发布于 crates.io（`cargo add pysad`）、C11/C++20 Homebrew（`brew install selimfirat/tap/pysad`）与 npm WebAssembly（`npm install pysad`）。详情请参阅[可选 Rust 内核](https://pysad.readthedocs.io/en/stable/benchmarks/kernels.html)与[安装指南](https://pysad.readthedocs.io/en/stable/installation.html)。

## 迁移指南

可借助以下指南将现有工作流迁移到 PySAD：

- [Azure AI Anomaly Detector and Metrics Advisor](https://pysad.readthedocs.io/en/stable/guides/migrate_azure.html)
- [AWS Lookout for Equipment and Kinesis RCF](https://pysad.readthedocs.io/en/stable/guides/migrate_aws.html)
- [Darts](https://pysad.readthedocs.io/en/stable/guides/migrate_darts.html)
- [Salesforce Merlion](https://pysad.readthedocs.io/en/stable/guides/migrate_merlion.html)
- [Alibi Detect](https://pysad.readthedocs.io/en/stable/guides/migrate_alibi_detect.html)
- [ADTK](https://pysad.readthedocs.io/en/stable/guides/migrate_adtk.html)
- [StatsForecast and Nixtla](https://pysad.readthedocs.io/en/stable/guides/migrate_statsforecast.html)
- [River](https://pysad.readthedocs.io/en/stable/guides/migrate_river.html)

## 参与贡献

欢迎提交 issue 和拉取请求，我们会尽量在几天内回复。可以在 [Discussions](https://github.com/selimfirat/pysad/discussions) 中提问和分享你的项目。如果是第一次贡献，可以从 [good first issue](https://github.com/selimfirat/pysad/labels/good%20first%20issue) 中挑选一个。[贡献指南](https://pysad.readthedocs.io/en/stable/contributing.html) 列出了从首次克隆仓库到提交拉取请求的全部步骤。

PySAD 遵循 [语义化版本](https://semver.org/) 和 [主干开发](https://trunkbaseddevelopment.com/)。每项改动都通过一个短期分支和一个经过 CI 检查的拉取请求合入 `master`，并且 CI 会运行每个示例。
<p align="center">
  <a href="https://github.com/selimfirat/pysad/graphs/contributors"><img src="https://contrib.rocks/image?repo=selimfirat/pysad" alt="贡献者"></a>
</p>

感谢每一位报告或修复缺陷、改进文档的人。

## 引用 PySAD

如果你在学术论文中使用了 PySAD，请引用以下论文：

```bibtex
@article{pysad,
  title={PySAD: A Streaming Anomaly Detection Framework in Python},
  author={Yilmaz, Selim F and Kozat, Suleyman S},
  journal={arXiv preprint arXiv:2009.02572},
  year={2020}
}
```

要引用软件的特定版本，请使用其 Zenodo DOI。DOI [10.5281/zenodo.22983312](https://doi.org/10.5281/zenodo.22983312) 始终指向最新版本，该页面也列出了每个版本各自的 DOI。

## 许可证

PySAD 是基于 [BSD 3-Clause 许可证](https://github.com/selimfirat/pysad/blob/master/LICENSE) 的自由软件。

---

<p align="center">
  <img src="https://raw.githubusercontent.com/selimfirat/pysad/master/docs/images/tripod.svg" alt="PySAD 的吉祥物 Tripod：一条三脚鱼，用三根长鳍静立在海底，等待水流带来的东西。" width="96">
</p>

<p align="center">
  如果 PySAD 对你有用，点一个 Star 可以帮助更多人发现它。<br>
  如需获取新检测器和新版本的通知，请选择 <b>Watch → Custom → Releases</b>。
</p>
