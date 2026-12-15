.. meta::
   :description: Reference overview linking PySAD prequential benchmarks (ODDS, drift streams, NAB, UCR, scaling, and memory stability) to the interactive Benchmark Space and local runner.

Benchmark results
=================

The benchmark evaluates PySAD detectors under a single-pass prequential protocol: each detector scores a point before learning from it, with default parameters and seed 0. The interactive leaderboards, sortable result matrices, and Pareto charts live in `PySAD Space <https://huggingface.co/spaces/selimfirat/pysad-space>`_; the raw CSV tables and audit snapshot live under ``benchmarks/results/`` in the `GitHub repository <https://github.com/selimfirat/pysad>`_.

.. note::

   Before streaming begins, the benchmark scales each feature to ``[0, 1]`` using the minimum and maximum of the evaluated stream. A live stream does not know its future range in advance. Causal scaling from an initial prefix can shift AUROC and detector rankings, especially for bounded-grid detectors such as :class:`~pysad.models.HalfSpaceTrees` and :class:`~pysad.models.RSHash`. For live streams, take feature bounds from historical data or known physical limits; see :doc:`benchmarks/methodology` for details.

Interactive benchmark tables
----------------------------

- `ODDS Multivariate <https://selimfirat-pysad-space.static.hf.space/?tab=odds>`_: sortable mean rank, mean AUROC, median latency per point, per-dataset AUROC and AUPR matrices, and a Pareto frontier chart across |num_datasets| ODDS datasets.
- `Drift Streams <https://selimfirat-pysad-space.static.hf.space/?tab=drift>`_: sortable AUROC, AUPR, and latency across |num_drift_streams| concept-drift streams (KDD Cup 99 http, INSECTS, SMD, SMAP, MSL).
- `Univariate (NAB and UCR) <https://selimfirat-pysad-space.static.hf.space/?tab=univariate>`_: NAB 58-series event scores, 14-series seasonal subset scores, and UCR 84-series results.
- `Cross-Library <https://selimfirat-pysad-space.static.hf.space/?tab=compare>`_: unified comparison across PySAD, PyOD, River, CapyMOA, Alibi Detect, and StreamAD in one figure and sortable table.
- `Scaling and Calibration <https://selimfirat-pysad-space.static.hf.space/?tab=scaling>`_: dimensionality scaling (:math:`d = 2` to :math:`1,000`), 1,000,000-point traced memory stability, and calibration alert rates.
- `Choosing Anomaly Detector <https://selimfirat-pysad-space.static.hf.space/?tab=selector>`_: filters all |num_detectors| streaming detectors by input kind, concept drift, seasonality, attribution, decision rule, bounds, and latency, and outputs a copy-ready ``|`` pipeline.
- `Datasets <https://selimfirat-pysad-space.static.hf.space/?tab=datasets>`_: licenses, redistribution rules, legal steps for restricted sources (UCR, Yahoo S5, SWaT), and searchable SHA-256 checksums across all 13 loaders.

After shortlisting candidates from the benchmark tables, compare them on your own data as :doc:`guides/choose_detector` describes, or run them side by side in the `PySAD Space Playground <https://selimfirat-pysad-space.static.hf.space/?tab=playground>`_.

Protocol, kernels, and local runs
---------------------------------

- :doc:`benchmarks/methodology`: prequential evaluation protocol, metric definitions, and benchmark limitations.
- :doc:`benchmark_history`: saved snapshots, source changes, and reproducibility audits.
- :doc:`benchmarks/kernels`: optional ``pysad_kernels`` Rust backend coverage, backend controls, and measured speedups.
- :doc:`benchmarks/run`: local commands to rerun detectors, add custom models, check against ``master``, and regenerate tables.

.. toctree::
   :hidden:

   benchmarks/methodology
   benchmark_history
   benchmarks/kernels
   benchmarks/run
