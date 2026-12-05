.. meta::
   :description: PySAD benchmark result history, saved snapshots, source changes, and reproducibility audits.

Benchmark results history
=========================

This page records benchmark updates and their reproducibility audits.
See :doc:`benchmark` for current tables and :doc:`benchmarks/methodology` for the evaluation protocol.

Saved results
-------------

Git stores earlier result tables without a separate archive.
The `result history <https://github.com/selimfirat/pysad/commits/master/benchmarks/results>`_ lists changes to the saved files.
For each update, open its commit to read the tables at that revision.

The `26 November 2026 snapshot <https://github.com/selimfirat/pysad/tree/df5367f9d9cac6a0527fa83182d30aace5b1a7c1/benchmarks/results>`_
contains the tables and audit files discussed below.
Its `metadata <https://github.com/selimfirat/pysad/blob/df5367f9d9cac6a0527fa83182d30aace5b1a7c1/benchmarks/results/benchmark_meta.json>`_
records the run date, source commit, runtime versions, dataset checksums, and audit counts.
The snapshot commit stores the results. It differs from the source commit used for the audit, ``bbcb660``.
Tables can retain rows from earlier runs. Use each row's commit when tracing a detector result.

Full-suite refresh, 4 December 2026
-----------------------------------

A full benchmark refresh at source commit ``c90e420`` updated all ODDS, drift, NAB, and UCR tables across 8,604 total runs (7,972 computed runs and 632 pair-cache hits).

- :class:`~pysad.models.StreamingRHF` was added to the benchmark tables: ``0.789`` mean AUROC at ``9.79`` ms/point on ODDS, ``0.513`` mean AUROC at ``6.88`` ms/point across the 18 drift streams, and ``10.0`` Standard NAB score (``25.1`` with shingles).
- :class:`~pysad.models.IForestASD` moved from ``0.835`` to ``0.824`` mean AUROC on ODDS (and from ``18.2`` to ``22.4`` Standard NAB score) following the deterministic seeding fix in PR #1310.
- The median ODDS throughput badge updated from ``4.7k points/s`` to ``5.3k points/s``.
- The run used macOS arm64 (``macOS-27.0.1-arm64-arm-64bit-Mach-O``), Python 3.13.2, NumPy 2.2.6, SciPy 1.18.1, and scikit-learn 1.7.2.

Full-suite audit, 26 November 2026
----------------------------------

The audit compared 8,453 runs with 7,600 committed reference rows.
It reused 4,690 matching cache entries and computed 3,763 entries.
The suite added 853 runs. All 17 ODDS file checksums matched the previous metadata.
The `comparison CSV <https://github.com/selimfirat/pysad/blob/df5367f9d9cac6a0527fa83182d30aace5b1a7c1/benchmarks/results/reproducibility.csv>`_
records the 400 rows with changed metrics.
It includes AUROC, AUPR, false alert rate changes, seed 0, and each source commit.

AUROC changed by more than 0.005 in 299 runs.
AUPR changed at four decimal places in 400 runs.
All 400 changed rows matched their cached metrics exactly in uncached reruns.
The reruns also matched their cached NAB score arrays exactly.
No UCR solved flag changed.
Seven false alert rates changed by more than 0.02.

The source history contains these changes. Counts include runs with shingles.

.. list-table:: AUROC changes above 0.005
   :header-rows: 1
   :widths: 25 15 60

   * - Detector
     - Runs
     - Source change
   * - Inqmad
     - 92
     - ``173cfc9`` increased the initial sample from 256 to 500 and changed the numerical guard.
   * - RobustRandomCutForest
     - 75
     - ``e7ded17`` stopped scoring from advancing the random state used for learning.
   * - LODA
     - 110
     - ``fb4b427`` replaced growing histograms with alternating windows.
   * - FluxEV
     - 9
     - ``7251cd8`` kept the default local window instead of forcing a seasonal window.
   * - HoltWinters
     - 13
     - ``7251cd8`` kept the default violation window instead of forcing a seasonal window.

MatrixProfile changed its distance calculation in ``342626d``.
Its six changed AUPR values differ by at most 0.0005.
StandardAbsoluteDeviation reads the mean from VarianceMeter, following ``78a5513``.
Its changed AUPR moved from 0.1344 to 0.1320.
These source changes require separate explanations from platform rounding.
Five reruns with older source or window settings reproduced reference AUROC and AUPR exactly.
They covered Inqmad on arrhythmia, RRCF on glass, and LODA on NAB's ``art_daily_flatmiddle``.
They also covered FluxEV and HoltWinters on NAB's ``art_daily_jumpsdown``.

The audit used macOS arm64, Python 3.13.2, NumPy 2.2.6, SciPy 1.18.1, and scikit-learn 1.7.2.
The cache key includes source contents, job settings, platform, Python, and installed package versions.
A cache hit cannot establish agreement across platforms.
This run did not use a second operating system.

For a comparison across platforms, keep source, seed, and data files fixed.
Use tolerances of 0.005 for AUROC, 0.02 for false alert rates, and 1.0 for NAB scores.
AUPR has no cross-platform pass threshold.
Timing comparisons need fresh runs with ``--jobs 1 --no-cache`` on the same machine.
The audit changed the throughput badge to 4.7k points/s. Its previous 5.8k value included rows outside ODDS.
Cached timings and different dataset coverage cannot measure a speed change.
