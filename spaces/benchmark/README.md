---
title: PySAD Benchmarks, Choosing Anomaly Detector & Datasets
emoji: 📊
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: bsd-3-clause
short_description: PySAD benchmarks, detector selector & datasets.
---

# PySAD Benchmarks, Choosing Anomaly Detector & Datasets

Interactive benchmark tables, detector filter tool, and dataset licensing reference for [PySAD](https://github.com/selimfirat/pysad) ([Documentation](https://pysad.readthedocs.io/en/stable/)). All data files come directly from `benchmarks/results/`, `pysad.models.__all__`, and `pysad.utils.Data`.

## Included tabs

- **ODDS Multivariate** (`?tab=odds`): Prequential AUROC, mean rank, and per-point latency across 17 ODDS datasets, with sortable tables, a Pareto frontier chart, and direct links to the Playground and API reference.
- **Drift Streams** (`?tab=drift`): Prequential AUROC and AUPR across 17 concept-drift streams (KDD Cup 99, INSECTS, SMD, SMAP, MSL).
- **Univariate (NAB & UCR)** (`?tab=univariate`): NAB 58-series event scores, 14-series seasonal subset scores, and UCR 84-series results.
- **Cross-Library** (`?tab=compare`): All 6 libraries (PySAD, PyOD, River, CapyMOA, Alibi Detect, StreamAD) compared in one Pareto figure and table under the same 17-dataset ODDS protocol, plus pairwise library views.
- **Scaling & Calibration** (`?tab=scaling`): Dimensionality scaling (`d = 2` to `1,000`), 1,000,000-point memory stability, and probability calibration alert rates.
- **Choosing Anomaly Detector** (`?tab=selector`): Filters PySAD detectors by input kind, concept drift, seasonality, `explain_partial`, `predict_partial`, feature-bound requirements, and latency budget, and updates a clickable copy-ready `|` pipeline snippet.
- **Datasets** (`?tab=datasets`): Lists all 13 `pysad.utils.Data` loaders with license terms, redistribution status, legal steps for restricted sources (UCR, Yahoo S5, SWaT), and searchable SHA-256 checksums.

## PySAD Hugging Face Spaces & Guides

- **Playground + Notebooks**: [selimfirat/pysad-playground](https://huggingface.co/spaces/selimfirat/pysad-playground) ([JupyterLite Notebooks](https://selimfirat-pysad-playground.static.hf.space/notebooks/lab/index.html?path=nyc_taxi_alerts.ipynb))
- **Documentation**: [pysad.readthedocs.io](https://pysad.readthedocs.io/en/stable/) ([Live Dashboard Guide](https://pysad.readthedocs.io/en/latest/guides/live_dashboard.html), [MCP Guide](https://pysad.readthedocs.io/en/latest/guides/mcp.html))
- **Self-hosted / HF PRO Space templates**: See `spaces/studio/`, `spaces/live/`, and `spaces/mcp/` in the [GitHub repository](https://github.com/selimfirat/pysad/tree/master/spaces).

## Run locally

```bash
rm -rf /tmp/pysad-benchmark && mkdir -p /tmp/pysad-benchmark
cp spaces/benchmark/index.html spaces/benchmark/README.md /tmp/pysad-benchmark/
python spaces/benchmark/build_data.py --out /tmp/pysad-benchmark/benchmark_data.json
python -m http.server 7861 --directory /tmp/pysad-benchmark
```
