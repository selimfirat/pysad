.. meta::
   :description: Real-world streaming anomaly detection applications and copy-pasteable PySAD pipelines for space telemetry, financial fraud, AIOps logs, industrial IoT, network security, and seasonal demand.

Real-world applications
=======================

.. rst-class:: section-lead

   PySAD runs in bounded memory with one pass per point across space telemetry, financial transactions, server logs, industrial sensors, network graphs, and seasonal demand streams. Jump to any self-contained ``|`` pipeline blueprint below, or browse :ref:`verified research and industry uses <used-in-research-and-industry>`.

.. container:: applications-figure

   .. image:: images/applications-light.svg
      :alt: Six real-world streaming anomaly detection domains powered by PySAD: Space & Satellite Telemetry, Financial Fraud & Payments, AIOps & Log Streams, Industrial IoT & Sensors, Network Security, and Traffic & Demand Spikes, each showing a live signal with highlighted anomaly alerts and a composable PySAD pipeline.
      :class: only-light chart-wide

   .. image:: images/applications-dark.svg
      :alt: Six real-world streaming anomaly detection domains powered by PySAD: Space & Satellite Telemetry, Financial Fraud & Payments, AIOps & Log Streams, Industrial IoT & Sensors, Network Security, and Traffic & Demand Spikes, each showing a live signal with highlighted anomaly alerts and a composable PySAD pipeline.
      :class: only-dark chart-wide

   .. image:: images/applications-narrow-light.svg
      :alt: Six real-world streaming anomaly detection domains powered by PySAD: Space & Satellite Telemetry, Financial Fraud & Payments, AIOps & Log Streams, Industrial IoT & Sensors, Network Security, and Traffic & Demand Spikes, each showing a live signal with highlighted anomaly alerts and a composable PySAD pipeline.
      :class: only-light chart-narrow

   .. image:: images/applications-narrow-dark.svg
      :alt: Six real-world streaming anomaly detection domains powered by PySAD: Space & Satellite Telemetry, Financial Fraud & Payments, AIOps & Log Streams, Industrial IoT & Sensors, Network Security, and Traffic & Demand Spikes, each showing a live signal with highlighted anomaly alerts and a composable PySAD pipeline.
      :class: only-dark chart-narrow

   .. rst-class:: caption

      Six production streaming domains mapped to bounded-memory PySAD pipelines. Every blueprint below runs point by point with ``fit_score_partial`` or ``fit_predict_partial``.

.. container:: use-case-jump

   .. container:: use-case-jump-item

      :ref:`Space & satellite telemetry <use-case-space-telemetry>`

      NASA SMAP / MSL channels with Telemanom dynamic thresholding

   .. container:: use-case-jump-item

      :ref:`Financial fraud & payments <use-case-financial-fraud>`

      Calibrated real-time alerts with per-feature attribution

   .. container:: use-case-jump-item

      :ref:`AIOps, server metrics & logs <use-case-aiops-logs>`

      Streaming ``DrainLogParser`` template parsing + host telemetry

   .. container:: use-case-jump-item

      :ref:`Industrial IoT & sensors <use-case-industrial-iot>`

      Drift-adaptive detection across wear and regime shifts

   .. container:: use-case-jump-item

      :ref:`Network security & graphs <use-case-network-security>`

      Constant-memory ``MIDAS`` edge bursts and ``KitNet`` flows

   .. container:: use-case-jump-item

      :ref:`Traffic, demand & seasonality <use-case-traffic-demand>`

      Cycle-aware alerts on daily/weekly demand streams

.. _use-case-space-telemetry:

Space and satellite telemetry
-----------------------------

Spacecraft and planetary rovers downlink hundreds of continuous telemetry channels—attitudes, reaction wheels, power buses, and thermal sensors—under changing mission modes. Fixed thresholds either flood mission operations with false alarms during mode transitions or miss subtle subsystem excursions.

.. container:: blueprint-meta

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Streaming challenge

      Multi-channel orbital cycles, long quiet spans, and abrupt thruster or sensor excursions without labeled faults.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Recommended pipeline

      :class:`~pysad.transform.preprocessing.StandardScaler` ``|`` :class:`~pysad.models.RobustRandomCutForest` ``|`` :class:`~pysad.transform.postprocessing.NonparametricDynamicThresholdPostprocessor` (NASA Telemanom :cite:`hundman2018detecting`).

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Built-in data & next step

      ``Data().get_data("smap/P-1.npy")`` (54 SMAP channels) and ``Data.datasets("msl")`` (27 MSL Curiosity rover channels). See :doc:`guides/dataset_inventory`.

.. code-block:: python

   import numpy as np

   from pysad.models import RobustRandomCutForest
   from pysad.transform.postprocessing import NonparametricDynamicThresholdPostprocessor
   from pysad.transform.preprocessing import StandardScaler

   rng = np.random.default_rng(0)
   t = np.arange(400)
   telemetry = np.column_stack([
       np.sin(2 * np.pi * t / 48) + rng.normal(scale=0.1, size=400),
       np.cos(2 * np.pi * t / 48) + rng.normal(scale=0.1, size=400),
       rng.normal(scale=0.1, size=400),
   ])
   telemetry[300:312, 0] += 6.0  # attitude/thruster excursion

   pipeline = (
       StandardScaler()
       | RobustRandomCutForest(num_trees=40, shingle_size=4, tree_size=128, random_state=0)
       | NonparametricDynamicThresholdPostprocessor(window_size=200, span=10.0)
   )

   alerts = [
       step
       for step, frame in enumerate(telemetry)
       if pipeline.fit_predict_partial(frame) == 1 and step >= 200
   ]
   print(f"Spacecraft alerts: {alerts}")

.. code-block:: text

   Spacecraft alerts: [300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312]

:class:`~pysad.transform.postprocessing.NonparametricDynamicThresholdPostprocessor` implements Telemanom's EWMA smoothing, dynamic threshold selection, and anomaly-sequence pruning, exposing ``fit_predict_partial`` directly without manual threshold tuning. For real NASA telemetry streams, swap ``telemetry`` with ``X, y = Data().get_data("smap/P-1.npy")`` or any channel from ``Data.datasets("msl")``.

.. _use-case-financial-fraud:

Financial fraud and payment streams
-----------------------------------

Card-present and online payment streams require sub-millisecond scoring under extreme class imbalance, evolving cardholder behavior, and auditable explanations so risk analysts know which transaction features triggered a block.

.. container:: blueprint-meta

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Streaming challenge

      High-throughput multivariate transactions with rare fraud events and strict false-alert budgets.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Recommended pipeline

      :class:`~pysad.transform.preprocessing.StandardScaler` ``|`` :class:`~pysad.models.LODA` ``|`` :class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator` ``|`` :class:`~pysad.transform.postprocessing.ThresholdFilter`, plus ``LODA.explain_partial()``.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Built-in data & next step

      ``Data().get_data("creditcard/creditcard.arff")`` (OpenML 1597 credit-card fraud). See :doc:`guides/alerts` and :doc:`examples` (``interpretability.ipynb``).

.. code-block:: python

   import numpy as np

   from pysad.models import LODA
   from pysad.transform.postprocessing import ThresholdFilter
   from pysad.transform.preprocessing import StandardScaler
   from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

   rng = np.random.default_rng(42)
   transactions = rng.normal(size=(600, 6))
   transactions[[350, 480, 550], :2] += 5.5  # amount and velocity spikes

   scaler = StandardScaler()
   detector = LODA(random_state=0)
   pipeline = (
       scaler
       | detector
       | ConformalProbabilityCalibrator(window_size=250)
       | ThresholdFilter(threshold=0.99)
   )

   for step, txn in enumerate(transactions):
       if pipeline.fit_predict_partial(txn) == 1 and step >= 250:
           contributions = detector.explain_partial(scaler.transform_partial(txn))
           top_features = contributions.argsort()[::-1][:2].tolist()
           print(f"Fraud alert at txn={step}, top_features={top_features}")

.. code-block:: text

   Fraud alert at txn=350, top_features=[0, 1]
   Fraud alert at txn=480, top_features=[1, 0]
   Fraud alert at txn=550, top_features=[1, 0]

For extreme-value tail alerts without choosing a rank window, replace :class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator` with :class:`~pysad.transform.probability_calibration.SPOTProbabilityCalibrator`. To evaluate ranking quality prequentially on real transactions, stream ``Data().get_iterator("creditcard/creditcard.arff", shuffle=False)`` into :class:`~pysad.evaluation.AUPRMetric`.

.. _use-case-aiops-logs:

AIOps, server telemetry, and log streams
----------------------------------------

Cloud infrastructure emits both high-rate numeric host metrics (CPU, memory, disk I/O, latency) and unstructured text logs. Incidents often surface as sudden unseen log templates or correlated multi-metric regressions across hosts.

.. container:: blueprint-meta

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Streaming challenge

      Unstructured text logs mixed with dynamic IDs, plus multi-host telemetry streams that need live visibility.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Recommended pipeline

      :class:`~pysad.transform.preprocessing.DrainLogParser` ``|`` :class:`~pysad.transform.preprocessing.ShingleTransformer` ``|`` :class:`~pysad.models.LODA` ``|`` :class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator` ``|`` :class:`~pysad.transform.postprocessing.ThresholdFilter`.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Built-in data & next step

      ``Data.datasets("smd")`` (28 Server Machine Dataset hosts). Watch live with ``pysad-live --web`` (:doc:`guides/live_dashboard`) or deploy on Kafka/Prometheus (:doc:`guides/serving`).

.. code-block:: python

   from pysad.models import LODA
   from pysad.transform.postprocessing import ThresholdFilter
   from pysad.transform.preprocessing import DrainLogParser, ShingleTransformer
   from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

   logs = [
       f"INFO worker {i % 3} processed job {i} in {10 + (i % 5)}ms"
       for i in range(180)
   ]
   logs[140] = "CRITICAL kernel OOM killer terminated postgres pid 9912"
   logs[141] = "FATAL disk controller timeout on nvme0n1 sector 88421"

   pipeline = (
       DrainLogParser(depth=4, st=0.5)
       | ShingleTransformer(shingle_size=4)
       | LODA(random_state=0)
       | ConformalProbabilityCalibrator(window_size=100)
       | ThresholdFilter(threshold=0.98)
   )

   alerts = [
       step
       for step, line in enumerate(logs)
       if pipeline.fit_predict_partial(line) == 1 and step >= 100
   ]
   print(f"Log anomaly lines: {alerts}")

.. code-block:: text

   Log anomaly lines: [141, 142, 143]

:class:`~pysad.transform.preprocessing.DrainLogParser` maps each incoming log string into a streaming event template ID with bounded tree depth, and :class:`~pysad.transform.preprocessing.ShingleTransformer` feeds sliding sequences of template IDs to :class:`~pysad.models.LODA`. For multi-metric host monitoring, pass numeric telemetry vectors (such as ``Data.datasets("smd")``) directly into ``StandardScaler() | LODA()`` or run ``pysad-live --source metrics.csv --web``.

.. _use-case-industrial-iot:

Industrial IoT and predictive maintenance
-----------------------------------------

Manufacturing lines, turbines, and cyber-physical control systems generate continuous multi-sensor streams where equipment wear, load changes, and seasonal ambient shifts introduce concept drift. A static batch model degrades quickly after the first regime change.

.. container:: blueprint-meta

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Streaming challenge

      Gradual sensor wear and abrupt operating-regime shifts (concept drift) across dozens of correlated sensors.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Recommended pipeline

      :class:`~pysad.models.DriftAdaptiveDetector` (wrapping :class:`~pysad.models.LODA` + :class:`~pysad.statistics.PageHinkleyMeter`) ``|`` :class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator` ``|`` :class:`~pysad.transform.postprocessing.ThresholdFilter`.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Built-in data & next step

      ``Data.datasets("swat")`` (51 SWaT sensors & actuators) and ``Data.datasets("tsb-drift")`` (75 drift series). See :doc:`guides/drift_aware_composition` and ``examples/concept_drift_and_adaptation.ipynb``.

.. code-block:: python

   import numpy as np

   from pysad.models import DriftAdaptiveDetector, LODA
   from pysad.statistics import PageHinkleyMeter
   from pysad.transform.postprocessing import ThresholdFilter
   from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

   rng = np.random.default_rng(7)
   sensors = np.vstack([
       rng.normal(loc=0.0, scale=0.4, size=(250, 4)),
       rng.normal(loc=3.5, scale=0.4, size=(300, 4)),  # operating regime shift
   ])
   sensors[480, :2] += 5.0  # bearing fault in the new regime

   drift_detector = DriftAdaptiveDetector(
       model_factory=lambda: LODA(random_state=0),
       drift_meter=PageHinkleyMeter(threshold=15.0),
       threshold=15.0,
   )
   pipeline = (
       drift_detector
       | ConformalProbabilityCalibrator(window_size=150)
       | ThresholdFilter(threshold=0.99)
   )

   alerts = [
       step
       for step, reading in enumerate(sensors)
       if pipeline.fit_predict_partial(reading) == 1 and step >= 150
   ]
   print(f"Alerts: {alerts}, drift resets: {drift_detector.num_resets_}")

.. code-block:: text

   Alerts: [186, 240, 250, 251, 480], drift resets: 2

When the machine transitions to a new operating regime at step 250, :class:`~pysad.models.DriftAdaptiveDetector` detects the score-distribution shift via :class:`~pysad.statistics.PageHinkleyMeter`, resets the underlying detector cleanly, and still catches the bearing fault at step 480. When physical sensor bounds are known in advance, :class:`~pysad.models.HalfSpaceTrees` also runs in constant time per reading.

.. _use-case-network-security:

Network intrusion and graph security
------------------------------------

Security telemetry arrives as both high-dimensional flow feature vectors (packet sizes, inter-arrival times, protocol flags) and dynamic connection graphs ``[source_host, destination_host]``. Port scans, credential stuffing, and DDoS bursts appear as sudden microclusters of repeated edges.

.. container:: blueprint-meta

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Streaming challenge

      High-velocity connection bursts and high-dimensional packet flows under strict constant-memory budgets.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Recommended pipeline

      :class:`~pysad.models.MIDAS` ``|`` :class:`~pysad.transform.probability_calibration.ConformalProbabilityCalibrator` ``|`` :class:`~pysad.transform.postprocessing.ThresholdFilter` for edge streams; :class:`~pysad.models.KitNet` or :class:`~pysad.models.xStream` for packet-flow features.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Built-in data & next step

      ``Data().get_data("kddcup99/http.csv")`` (KDD Cup 99 HTTP intrusion stream). See :doc:`guides/choose_detector` and :doc:`guides/streaming_engines`.

.. code-block:: python

   import numpy as np

   from pysad.models import MIDAS
   from pysad.transform.postprocessing import ThresholdFilter
   from pysad.transform.probability_calibration import ConformalProbabilityCalibrator

   rng = np.random.default_rng(1)
   normal_pairs = np.array([[i, (i + 1) % 10] for i in range(10)], dtype=np.float64)
   edges = normal_pairs[rng.integers(0, len(normal_pairs), size=500)]
   edges[350:375] = [7.0, 99.0]  # sudden DDoS / port-scan burst

   pipeline = (
       MIDAS(tick_size=25, random_state=0)
       | ConformalProbabilityCalibrator(window_size=200)
       | ThresholdFilter(threshold=0.99)
   )

   alerts = [
       step
       for step, edge in enumerate(edges)
       if pipeline.fit_predict_partial(edge) == 1 and step >= 200
   ]
   print(f"{len(alerts)} alerts; burst range caught: {alerts[4]}..{alerts[-1]}")

.. code-block:: text

   29 alerts; burst range caught: 350..374

:class:`~pysad.models.MIDAS` maintains two fixed-size count-min sketches, keeping memory constant regardless of how many million edges pass through the sensor. For multivariate flow features (such as KDD Cup 99 or NetFlow records), use :class:`~pysad.models.KitNet` (an online ensemble of lightweight autoencoders built for live network intrusion detection) or :class:`~pysad.models.xStream`.

.. _use-case-traffic-demand:

Traffic, demand, and seasonal spikes
------------------------------------

Ride-hailing rides, e-commerce checkouts, web requests, and power load exhibit pronounced daily and weekly cycles. A drop during rush hour or a surge at 3 a.m. is invisible to static thresholds because normal daytime values span a wider range.

.. container:: blueprint-meta

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Streaming challenge

      Strong daily or weekly seasonality where anomalies are contextual deviations from the expected cycle.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Recommended pipeline

      :class:`~pysad.models.SeasonalHybridESD` for cycle-aware scoring, or :class:`~pysad.models.RelativeEntropy` / :class:`~pysad.models.KNNCAD` on univariate demand streams.

   .. container:: blueprint-meta-col

      .. rst-class:: blueprint-meta-label

         Built-in data & next step

      ``Data.datasets("nab")`` (including NYC Taxi demand) and ``Data.datasets("yahoo")`` (67 Yahoo S5 traffic series). Open ``examples/nyc_taxi_alerts.ipynb`` in :doc:`examples` or read :doc:`guides/seasonal`.

.. code-block:: python

   import numpy as np

   from pysad.models import SeasonalHybridESD

   rng = np.random.default_rng(0)
   hours = np.arange(24 * 14)  # two weeks of hourly demand
   demand = 100 + 40 * np.sin(2 * np.pi * hours / 24) + rng.normal(scale=3.0, size=hours.size)
   demand[[220, 290]] += [45.0, -45.0]  # surge and outage

   detector = SeasonalHybridESD(
       period=24,
       window_size=24 * 7,
       direction="both",
       alpha=0.001,
   )

   alerts = [
       step
       for step, value in enumerate(demand)
       if detector.fit_score_partial(np.array([value])) > 0
   ]
   print(f"Seasonal demand alerts at hours: {alerts}")

.. code-block:: text

   Seasonal demand alerts at hours: [219, 220, 290]

:class:`~pysad.models.SeasonalHybridESD` decomposes each sliding window with robust STL before running generalized ESD tests, flagging both upward demand surges (hour 220) and sudden outages (hour 290) relative to the time of day. For a full real-data walkthrough on 30-minute NYC Taxi demand with five labeled city events, run ``examples/nyc_taxi_alerts.ipynb`` in `JupyterLite <https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb>`_.

.. _used-in-research-and-industry:

Used in research and industry
-----------------------------

.. rst-class:: section-lead

   Selected peer-reviewed papers and open-source deployments that directly build on, benchmark, or cite PySAD across real-world streaming domains.

.. container:: research-grid

   .. container:: research-card

      .. rst-class:: domain-badge badge-coral

         Space & Satellite Telemetry · Direct Use

      .. rst-class:: research-title

         `In a Streaming World, Should You Stand Still? (StrAD) <https://inria.hal.science/hal-05654228>`_

      .. rst-class:: research-venue

         Parrino et al. (CNRS, Inria, ENS-PSL, EDF R&D) · KDD 2026 · `StrAD code <https://github.com/magaliparrino/StrAD>`__

      .. rst-class:: research-summary

         Directly runs PySAD's ``RobustRandomCutForest``, ``HalfSpaceTrees``, ``RSHash``, and ``LODA`` across 17 real-world streams including NASA SMAP satellite telemetry, NASA MSL Curiosity rover telemetry, SMD server metrics, SWaT water-treatment ICS, and credit-card fraud.

   .. container:: research-card

      .. rst-class:: domain-badge badge-coral

         Spacecraft Telemetry · Cited

      .. rst-class:: research-title

         `A Greedy Worst-Case Framework for Online, Interpretable Anomaly Detection in Spacecraft Telemetry <https://doi.org/10.1117/12.3124298>`_

      .. rst-class:: research-venue

         Yue, Wang & Zhou · SPIE MeETech 2026

      .. rst-class:: research-summary

         Cites PySAD in spacecraft telemetry literature in the context of lightweight, online anomaly detection on multivariate spacecraft telemetry streams.

   .. container:: research-card

      .. rst-class:: domain-badge

         Cloud & Database Telemetry · Direct Use

      .. rst-class:: research-title

         `SEAD: Unsupervised Ensemble of Streaming Anomaly Detectors <https://proceedings.mlr.press/v267/shah25c.html>`_

      .. rst-class:: research-venue

         Shah, Sankararaman, Narayanaswamy & Singh (Amazon Web Services) · ICML 2025 (PMLR 267)

      .. rst-class:: research-summary

         Uses PySAD's ``IForestASD``, ``xStream``, and ``RobustRandomCutForest`` as base streaming detectors in an online ensemble evaluated on 14 public streams and an internal AWS multiserver database cloud telemetry stream.

   .. container:: research-card

      .. rst-class:: domain-badge

         HPC Logs & Satellite · Direct Use

      .. rst-class:: research-title

         `METER: A Dynamic Concept Adaptation Framework for Online Anomaly Detection <https://arxiv.org/abs/2312.16831>`_

      .. rst-class:: research-venue

         Zhu et al. (BIT, NUS, Zhejiang University) · PVLDB 2023 (17(4))

      .. rst-class:: research-summary

         Uses PySAD to run seven streaming detectors (``ExactStorm``, ``RobustRandomCutForest``, ``HalfSpaceTrees``, ``IForestASD``, ``RSHash``, ``LODA``, ``xStream``) across 4.7M Blue Gene/L supercomputer logs, NSL-KDD/KDD99 network intrusion streams, and multi-spectral satellite data.

   .. container:: research-card

      .. rst-class:: domain-badge

         Industrial Manufacturing · Direct Use

      .. rst-class:: research-title

         `Dynamic Classifier Auditing in Packaging Industry Predictive Maintenance <https://arxiv.org/abs/2405.11960>`_

      .. rst-class:: research-venue

         Mateo et al. (University of Valencia) · Applied Sciences 2025 (15(2), 882)

      .. rst-class:: research-summary

         Uses PySAD's sliding-window streaming framework (with PyOD compatibility) to audit predictive-maintenance classifier decisions in real time on industrial packaging-machine sensor streams.

   .. container:: research-card

      .. rst-class:: domain-badge

         Live Network Intrusion · Direct Use

      .. rst-class:: research-title

         `AutoZeekWatch <https://github.com/NYU-HSRN-Network-Data-Science-Group/AutoZeekWatch>`_

      .. rst-class:: research-venue

         NYU High Speed Research Network (HSRN) · Open-Source Deployment

      .. rst-class:: research-summary

         Embeds ``pysad.models.KitNet`` in a deployable, multiprocessed real-time network intrusion detector that scores live Zeek network traffic logs.

   .. container:: research-card

      .. rst-class:: domain-badge

         Energy & Oil/Gas Telemetry · Direct Use

      .. rst-class:: research-title

         `A Data-Driven Framework for Identifying Abnormal Status in Natural Gas Wells <https://doi.org/10.1007/978-981-96-0811-9_8>`_

      .. rst-class:: research-venue

         Cao et al. (Deakin Univ., Nanjing Univ., QUT, Indian Institute of Technology Kharagpur) · ADMA 2024 · `Well-monitoring code <https://github.com/charles-cao/Anomaly-detection-in-natural-gas-wells>`__

      .. rst-class:: research-summary

         Runs seven PySAD detectors (``HalfSpaceTrees``, ``IForestASD``, ``LODA``, ``RobustRandomCutForest``, ``RSHash``, ``ExactStorm``, ``xStream``) with ``ArrayStreamer`` and ``AUROCMetric`` to detect abnormal operating states in natural gas well streams.

   .. container:: research-card

      .. rst-class:: domain-badge

         IoT Data Quality · Direct Use

      .. rst-class:: research-title

         `DQAT: Online Machine Learning for Real-Time Data Quality Assurance in IoT <https://github.com/RomeroCode/DQAT>`_

      .. rst-class:: research-venue

         Romero & Suyama · SBrT 2024

      .. rst-class:: research-summary

         Builds an event-driven real-time IoT data-quality monitoring framework evaluated on agricultural and aquaculture sensor streams directly on PySAD and River online anomaly detectors.

   .. container:: research-card

      .. rst-class:: domain-badge

         Crypto Market Data · Direct Use

      .. rst-class:: research-title

         `Catching a Price Move on One Exchange <https://github.com/0xArchiveIO/examples/blob/main/crypto-anomaly-detection/price_gap_detection.ipynb>`_

      .. rst-class:: research-venue

         0xArchive · Open-Source Notebook

      .. rst-class:: research-summary

         Scores the gap between one-minute Bitcoin returns on Hyperliquid and Lighter with ``LODA`` and ``ConformalProbabilityCalibrator``, to catch price moves planted on one of the two exchanges.

PySAD is also used as a standard streaming detector evaluation suite in core machine learning benchmarks—including *Online Isolation Forest* (`ICML 2024 <https://proceedings.mlr.press/v235/leveni24a.html>`_) and *Revisiting Streaming Anomaly Detection* (`Artificial Intelligence Review 2024 <https://doi.org/10.1007/s10462-024-10995-w>`_)—and has been cited in `60+ publications on Google Scholar <https://scholar.google.com/scholar?cites=3884618599898298487>`_.

From prototype to production
----------------------------

Every pipeline above uses the same streaming interface and plugs directly into production infrastructure without rewriting detection logic:

- **Streaming engines and message queues**: Run keyed per-device or per-host pipelines in Kafka/Redpanda, Pathway, PyFlink, Bytewax, or FastAPI with disk or Redis checkpoints—see :doc:`guides/serving` and :doc:`guides/streaming_engines`.
- **Live terminal and web monitoring**: Inspect scores and alerts in real time with ``pysad-live --source data.csv --web``—see :doc:`guides/live_dashboard`.
- **AI assistant integration**: Expose detectors, drift meters, and explanations through the Model Context Protocol with ``pysad-mcp``—see :doc:`guides/mcp`.
- **Detector selection and evaluation**: Compare candidates prequentially on your own stream with :doc:`guides/choose_detector` and :doc:`guides/evaluate`.
