.. meta::
   :description: PySAD is a Python library for streaming anomaly detection on multivariate and univariate data streams—used across space telemetry, financial fraud, AIOps logs, industrial IoT, network security, and demand monitoring—with 50+ online detectors, conformal and SPOT calibration, drift monitoring, and prequential evaluation.

:hide-toc:

PySAD
=====

.. container:: hero

   .. image:: _static/logo.svg
      :alt: PySAD
      :width: 360px
      :class: only-light

   .. image:: _static/logo-dark.svg
      :alt: PySAD
      :width: 360px
      :class: only-dark

   .. rst-class:: tagline

      One pass. Every outlier.

   .. rst-class:: lead

      PySAD is a Python library for real-time anomaly detection on data streams—from spacecraft telemetry and payment fraud to server logs, industrial sensors, and network traffic. Score and learn from each point in bounded memory, calibrate alerts, and evaluate prequentially.

   .. container:: actions

      :doc:`Get started <getting_started>` :doc:`Real-world applications <use_cases>` `View on GitHub <https://github.com/selimfirat/pysad>`_ |stars|

   .. container:: actions

      .. image:: https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fthroughput.json&style=flat-square&labelColor=0d1b22
         :target: benchmark.html
         :alt: Median throughput

      .. image:: https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fmemory.json&style=flat-square&labelColor=0d1b22
         :target: https://selimfirat-pysad-space.static.hf.space/?tab=scaling
         :alt: Maximum traced memory growth in three measured detectors

      .. image:: https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Funivariate_detectors.json&style=flat-square&labelColor=0d1b22
         :target: detectors.html
         :alt: Univariate detectors

      .. image:: https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fselimfirat%2Fpysad%2Fmaster%2Fdocs%2F_static%2Fmultivariate_detectors.json&style=flat-square&labelColor=0d1b22
         :target: detectors.html
         :alt: Multivariate detectors

   Throughput: median across recorded ODDS runs.
   Memory: maximum traced growth in three detectors over 1M points after warmup.

   .. container:: actions

      .. image:: https://img.shields.io/badge/Hugging%20Face-PySAD%20Space-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22
         :target: https://huggingface.co/spaces/selimfirat/pysad-space
         :alt: Open PySAD Space on Hugging Face

      .. image:: https://img.shields.io/badge/Playground-WebAssembly-00757a?style=flat-square&logo=huggingface&logoColor=white&labelColor=0d1b22
         :target: https://selimfirat-pysad-space.static.hf.space/?tab=playground
         :alt: Open Playground in PySAD Space

      .. image:: https://img.shields.io/badge/JupyterLite-Notebooks-00757a?style=flat-square&logo=jupyter&logoColor=white&labelColor=0d1b22
         :target: https://selimfirat-pysad-space.static.hf.space/?tab=notebooks&path=nyc_taxi_alerts.ipynb
         :alt: Open Notebooks in JupyterLite

      .. image:: https://img.shields.io/badge/Colab-Open%20Notebook-00757a?style=flat-square&logo=googlecolab&logoColor=white&labelColor=0d1b22
         :target: https://colab.research.google.com/github/selimfirat/pysad/blob/master/examples/quickstart.ipynb
         :alt: Open in Colab

.. |stars| image:: https://img.shields.io/github/stars/selimfirat/pysad?style=social
   :alt: GitHub stars
   :target: https://github.com/selimfirat/pysad

.. container:: terminal

   .. code-block:: console

      $ pip install pysad

.. code-block:: python

   from pysad.evaluation import AUROCMetric
   from pysad.models import LODA
   from pysad.utils import Data

   model = LODA(random_state=0)
   metric = AUROCMetric()

   for x, label in Data().get_iterator("cardio.mat", shuffle=False):
       score = model.fit_score_partial(x)  # score x, then learn from it
       metric.update(label, score)

   print(f"AUROC: {metric.get():.3f}")

.. code-block:: text

   AUROC: 0.936

Real-world streaming applications
---------------------------------

.. rst-class:: section-lead

   Compose preprocessing, detection, drift handling, and calibrated alerting with ``|`` to monitor live streams without storing history or retraining offline.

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

.. container:: domain-cards

   .. container:: domain-card

      .. rst-class:: domain-badge badge-coral

         Space Telemetry

      .. rst-class:: domain-title

         :ref:`Space & satellite telemetry <use-case-space-telemetry>`

      .. rst-class:: domain-desc

         Catch orbital sensor excursions and subsystem faults across changing mission modes with NASA Telemanom dynamic thresholding.

      .. rst-class:: domain-pipeline

         ``StandardScaler() | RobustRandomCutForest() | NonparametricDynamicThresholdPostprocessor()``

      .. rst-class:: domain-meta

         Built-in NASA SMAP (54 channels) & MSL Curiosity (27 channels) · :doc:`Dataset inventory <guides/dataset_inventory>`

   .. container:: domain-card

      .. rst-class:: domain-badge

         FinTech & Fraud

      .. rst-class:: domain-title

         :ref:`Financial fraud & payments <use-case-financial-fraud>`

      .. rst-class:: domain-desc

         Score high-rate transactions in sub-milliseconds with calibrated alert budgets and per-feature ``explain_partial()`` attribution.

      .. rst-class:: domain-pipeline

         ``StandardScaler() | LODA() | ConformalProbabilityCalibrator() | ThresholdFilter(0.99)``

      .. rst-class:: domain-meta

         Built-in OpenML credit-card fraud loader · :doc:`Calibration & alerts <guides/alerts>`

   .. container:: domain-card

      .. rst-class:: domain-badge

         AIOps & Logs

      .. rst-class:: domain-title

         :ref:`AIOps, server metrics & logs <use-case-aiops-logs>`

      .. rst-class:: domain-desc

         Parse unstructured log lines into streaming templates with Drain and flag unseen incident bursts alongside host telemetry.

      .. rst-class:: domain-pipeline

         ``DrainLogParser() | ShingleTransformer(4) | LODA() | ConformalProbabilityCalibrator() | ThresholdFilter(0.98)``

      .. rst-class:: domain-meta

         Built-in SMD (28 hosts) · :doc:`Live dashboard <guides/live_dashboard>` · :doc:`Serving <guides/serving>`

   .. container:: domain-card

      .. rst-class:: domain-badge

         Industrial IoT

      .. rst-class:: domain-title

         :ref:`Industrial IoT & predictive maintenance <use-case-industrial-iot>`

      .. rst-class:: domain-desc

         Adapt automatically when machines shift operating regimes or wear down, without manual offline retraining.

      .. rst-class:: domain-pipeline

         ``DriftAdaptiveDetector(LODA, PageHinkleyMeter()) | ConformalProbabilityCalibrator()``

      .. rst-class:: domain-meta

         Built-in SWaT (51 sensors) & TSB-drift · :doc:`Drift-aware pipelines <guides/drift_aware_composition>`

   .. container:: domain-card

      .. rst-class:: domain-badge

         Cybersecurity

      .. rst-class:: domain-title

         :ref:`Network security & graph bursts <use-case-network-security>`

      .. rst-class:: domain-desc

         Detect DDoS, port scans, and lateral movement in constant memory over connection graphs or high-dimensional packet flows.

      .. rst-class:: domain-pipeline

         ``MIDAS() | ConformalProbabilityCalibrator() | ThresholdFilter(0.99)``

      .. rst-class:: domain-meta

         Built-in KDD Cup 99 HTTP stream · ``KitNet`` & ``xStream`` · :doc:`Choose a detector <guides/choose_detector>`

   .. container:: domain-card

      .. rst-class:: domain-badge

         Demand & Traffic

      .. rst-class:: domain-title

         :ref:`Traffic, demand & seasonal spikes <use-case-traffic-demand>`

      .. rst-class:: domain-desc

         Spot outages and surges against strong daily or weekly cycles where static thresholds miss off-peak anomalies.

      .. rst-class:: domain-pipeline

         ``SeasonalHybridESD(period=24, direction="both")``

      .. rst-class:: domain-meta

         Built-in NAB (NYC Taxi) & Yahoo S5 · :doc:`Seasonal guide <guides/seasonal>` · :doc:`Example Gallery <examples>`

.. container:: use-cases-cta

   Every card links to a self-contained, copy-pasteable streaming blueprint with tested outputs and production deployment guides.

   :doc:`Explore all real-world blueprints → <use_cases>`

Used in research and industry
-----------------------------

.. rst-class:: section-lead

   PySAD powers published evaluations and open-source deployments across aerospace telemetry, cloud databases, industrial maintenance, energy wells, and live network security—cited in `60+ publications <https://scholar.google.com/scholar?cites=3884618599898298487>`_.

.. container:: research-grid

   .. container:: research-card

      .. rst-class:: domain-badge badge-coral

         Space & Satellite Telemetry

      .. rst-class:: research-title

         `StrAD: Comprehensive Benchmark of Anomaly Detection in Streams <https://inria.hal.science/hal-05654228>`_

      .. rst-class:: research-venue

         Parrino et al. (CNRS, Inria, ENS-PSL, EDF R&D) · KDD 2026 · `Code <https://github.com/magaliparrino/StrAD>`_

      .. rst-class:: research-summary

         Directly runs PySAD's ``RobustRandomCutForest``, ``HalfSpaceTrees``, ``RSHash``, and ``LODA`` across NASA SMAP satellite telemetry, NASA MSL Curiosity rover channels, SMD servers, SWaT water treatment, and credit-card fraud.

   .. container:: research-card

      .. rst-class:: domain-badge

         Cloud & Database Telemetry

      .. rst-class:: research-title

         `SEAD: Unsupervised Ensemble of Streaming Anomaly Detectors <https://proceedings.mlr.press/v267/shah25c.html>`_

      .. rst-class:: research-venue

         Shah, Sankararaman, Narayanaswamy & Singh (Amazon Web Services) · ICML 2025

      .. rst-class:: research-summary

         Uses PySAD's ``IForestASD``, ``xStream``, and ``RobustRandomCutForest`` as base streaming detectors evaluated on 14 public streams and an internal AWS multiserver database cloud telemetry stream.

   .. container:: research-card

      .. rst-class:: domain-badge

         Live Network Intrusion

      .. rst-class:: research-title

         `AutoZeekWatch: Real-Time Zeek Network Intrusion Detector <https://github.com/NYU-HSRN-Network-Data-Science-Group/AutoZeekWatch>`_

      .. rst-class:: research-venue

         NYU High Speed Research Network (HSRN) · Open-Source Deployment

      .. rst-class:: research-summary

         Embeds ``pysad.models.KitNet`` in a deployable, multiprocessed intrusion-detection pipeline scoring live Zeek network traffic logs.

   .. container:: research-card

      .. rst-class:: domain-badge

         Industrial Maintenance

      .. rst-class:: research-title

         `Dynamic Classifier Auditing in Packaging Industry Predictive Maintenance <https://arxiv.org/abs/2405.11960>`_

      .. rst-class:: research-venue

         Mateo et al. (University of Valencia) · Applied Sciences 2025

      .. rst-class:: research-summary

         Uses PySAD's sliding-window streaming framework to audit predictive-maintenance classifier decisions in real time on industrial packaging-machine sensor streams.

.. container:: use-cases-cta

   See all verified deployments—including supercomputer logs (PVLDB 2023), natural gas wells (ADMA 2024), IoT data quality (SBrT 2024), and spacecraft telemetry literature (SPIE 2026).

   :ref:`View all published uses → <used-in-research-and-industry>`

How a streaming detector works
------------------------------

.. container:: stream-figure

   .. image:: images/stream-light.svg
      :alt: Three sensor readings stream in from left to right. A Robust Random Cut Forest scores each point when the point arrives. Conformal calibration raises alerts at a spike, a short plateau and a dip.
      :class: only-light chart-wide

   .. image:: images/stream-dark.svg
      :alt: Three sensor readings stream in from left to right. A Robust Random Cut Forest scores each point when the point arrives. Conformal calibration raises alerts at a spike, a short plateau and a dip.
      :class: only-dark chart-wide

   .. image:: images/stream-narrow-light.svg
      :alt: Three sensor readings stream in from left to right. A Robust Random Cut Forest scores each point when the point arrives. Conformal calibration raises alerts at a spike, a short plateau and a dip.
      :class: only-light chart-narrow

   .. image:: images/stream-narrow-dark.svg
      :alt: Three sensor readings stream in from left to right. A Robust Random Cut Forest scores each point when the point arrives. Conformal calibration raises alerts at a spike, a short plateau and a dip.
      :class: only-dark chart-narrow

   .. rst-class:: caption

      A Robust Random Cut Forest scores three synthetic sensors one point at a time. Conformal calibration converts each score into the fraction of recent scores that it exceeds. It raises an alert when this calibrated value reaches 0.995.

Streaming detectors update as points arrive. They can process an ongoing stream without waiting for a complete dataset. Every PySAD detector takes one point at a time, and most keep a fixed amount of memory. See :doc:`concepts` for scoring order, drift and memory limits.

.. container:: cards

   .. container:: card

      :doc:`getting_started`

      Run your first streaming detector in ten minutes: score, measure and alert.

   .. container:: card

      :doc:`Real-world applications <use_cases>`

      Copy-pasteable streaming blueprints for space telemetry, fraud, AIOps logs, industrial IoT, network security, and seasonal demand.

   .. container:: card

      :doc:`How-to guides <guides/index>`

      Steps for real tasks: choose a detector, stream your data, run PyOD models and write your own detector.

   .. container:: card

      :doc:`concepts`

      How streaming detection works: the detector interface, prequential evaluation (score each point, then learn from it), calibration and memory.

   .. container:: card

      :doc:`detectors`

      All detectors, with the input they take, the memory they keep and the paper they implement.

   .. container:: card

      :doc:`Benchmarks <benchmark>`

      Links to interactive prequential tables across |num_datasets| ODDS datasets, drift streams, NAB, UCR, and cross-library baselines, plus the evaluation methodology and runner docs.

   .. container:: card

      :doc:`api`

      Every public class, parameter and method.

   .. container:: card

      :doc:`examples`

      Complete scripts that run end to end. The automatic tests run every one of them.

What PySAD contains
-------------------

.. container:: stats

   .. container:: stat

      .. rst-class:: number

         |num_detectors|

      streaming detectors from published papers

   .. container:: stat

      .. rst-class:: number

         |num_datasets|

      labeled :doc:`benchmark datasets <benchmark>`

   .. container:: stat

      .. rst-class:: number

         1

      alert threshold for every detector, after :doc:`conformal calibration <guides/alerts>`

   .. container:: stat

      .. rst-class:: number

         60+

      `publications that cite PySAD <https://scholar.google.com/scholar?cites=3884618599898298487>`_

- The detectors use robust statistics, random forests, random projections and other methods. :doc:`detectors` lists each detector with its method, input and memory, and the :doc:`benchmark <benchmark>` compares the multivariate detectors on |num_datasets| datasets.
- The conformal calibrator converts each raw score into the fraction of recent scores that it exceeds. The threshold therefore refers to a rank in the recent window rather than a detector-specific raw score. It does not specify the probability that a point is an anomaly.
- Streamers replay arrays and DataFrames as streams.
- Metrics update after every point. :doc:`guides/evaluate` explains each metric.
- Preprocessors, random projections, score postprocessors and ensemblers work with every detector. Preprocessors change each point before the detector scores it. Postprocessors change the scores, for example to smooth them. Ensemblers combine the scores of several detectors.
- :class:`~pysad.integrations.ReferenceWindowModel` runs any `PyOD <https://github.com/yzhao062/pyod>`_ detector on a sliding window (the most recent points).
- :class:`~pysad.integrations.PySADToCapyMoaAdapter` exposes any PySAD detector through CapyMoa's streaming interface (`partial_fit`, `score`, `predict`, `predict_proba`, `reset`) without importing CapyMoa or needing Java.
- :doc:`benchmarks/run` shows how to compare PySAD detectors with River's streaming detectors through :class:`~pysad.integrations.PySADToRiverAdapter` using ``benchmarks/compare_river_adapter.py``.

Live dashboard, MCP, and optional kernels
-----------------------------------------

If you use uv, run the live dashboard with ``uvx``:

.. code-block:: console

   $ uvx --from pysad pysad-live --source synthetic

- The :doc:`live dashboard <api/live>` displays streaming scores and alerts in your terminal. Add ``--web`` to open the web dashboard, or use ``--source data.csv`` for your own data.
- :doc:`pysad.mcp <guides/mcp>` exposes detectors, drift meters, and explanations through the Model Context Protocol (MCP). Install ``pysad[mcp]``, then run ``pysad-mcp``. The server auto-discovers detectors from ``pysad.models.__all__`` and statistics from ``pysad.statistics.__all__``. Tool names use ``pysad_<lowercase_name>``. Each tool includes metadata for constructor parameters and defaults.

Optional PyO3 kernels
^^^^^^^^^^^^^^^^^^^^^

Install the optional PyO3 Rust kernels with PySAD:

.. code-block:: console

   $ pip install "pysad[kernels]"

The extension provides kernels for four detectors:

* :class:`~pysad.models.HalfSpaceTrees` and :class:`~pysad.models.RobustRandomCutForest` use the available tree kernels automatically.
* :class:`~pysad.models.LODA` uses NumPy by default. Set ``use_rust=True`` to use the density kernel.
* :class:`~pysad.models.StreamKMPlusPlus` uses NumPy by default. Set ``use_rust=True`` to use the weighted Lloyd kernel. Sampling stays in Python. Floating-point rounding can change cluster assignments.

If a kernel is unavailable, the detector uses NumPy. Pickles store the option and model arrays, so they also work without the extension.

See :doc:`benchmarks/kernels` for the traversal timings of the optional kernels.

Migration guides
----------------

Use these guides to map your existing workflow to PySAD:

- :doc:`Azure AI Anomaly Detector and Metrics Advisor <guides/migrate_azure>`
- :doc:`AWS Lookout for Equipment and Kinesis RCF <guides/migrate_aws>`
- :doc:`Darts <guides/migrate_darts>`
- :doc:`Salesforce Merlion <guides/migrate_merlion>`
- :doc:`StatsForecast and Nixtla <guides/migrate_statsforecast>`
- :doc:`Alibi Detect <guides/migrate_alibi_detect>`
- :doc:`ADTK <guides/migrate_adtk>`
- :doc:`PyOD <guides/migrate_pyod>`
- :doc:`River <guides/migrate_river>`

PySAD is free software under the BSD 3-Clause License. If you use it in research, see :ref:`citing-pysad`.

.. container:: mascot

   .. image:: images/tripod.svg
      :alt: Tripod, the PySAD mascot: a tripodfish that stands still on three long fins and waits for what the current brings.
      :width: 120px

   Tripod the tripodfish stands still on three fins and waits for what the current brings.

.. toctree::
   :hidden:
   :caption: Learn

   getting_started
   use_cases
   cheatsheet
   installation
   examples

.. toctree::
   :hidden:
   :caption: Explanation

   concepts

.. toctree::
   :hidden:
   :caption: How-to guides

   guides/index
   guides/quickstart
   guides/stream_data
   guides/dataset_inventory
   guides/choose_detector
   guides/alerts
   guides/conformal_tsfm
   guides/evaluate
   guides/statistics
   guides/troubleshooting
   guides/pipelines
   guides/drift_aware_composition
   guides/seasonal
   guides/pyod
   guides/production
   guides/serving
   guides/streaming_engines
   guides/live_dashboard
   guides/authentication_and_multi_tenancy
   guides/custom_model
   guides/configuration
   guides/mcp
   guides/migrate_azure
   guides/migrate_aws
   guides/migrate_darts
   guides/migrate_merlion
   guides/migrate_statsforecast
   guides/migrate_alibi_detect
   guides/migrate_adtk
   guides/migrate_pyod
   guides/migrate_river

.. toctree::
   :hidden:
   :caption: Benchmarks

   benchmark

.. toctree::
   :hidden:
   :caption: Comparisons

   comparisons/index
   comparisons/river
   comparisons/capymoa
   comparisons/streamad
   comparisons/pyod
   comparisons/alibi_detect
   comparisons/darts
   comparisons/adtk
   comparisons/statsforecast
   comparisons/drift

.. toctree::
   :hidden:
   :caption: Reference

   detectors
   detector_catalog
   api
   references

.. toctree::
   :hidden:
   :caption: Project

   faq
   contributing
   inclusion_criteria
   license
   GitHub <https://github.com/selimfirat/pysad>
   Changelog <https://github.com/selimfirat/pysad/releases>
