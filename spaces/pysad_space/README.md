---
title: PySAD Space
emoji: 📊
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: bsd-3-clause
short_description: PySAD benchmarks, selector, browser playground & notebooks.
---

# PySAD Space

Unified browser environment for [PySAD](https://github.com/selimfirat/pysad) ([Documentation](https://pysad.readthedocs.io/en/stable/) · [Real-World Use Cases](https://pysad.readthedocs.io/en/latest/use_cases.html)). Explore streaming anomaly detection across real-world domains (space & satellite telemetry, financial fraud, AIOps logs & metrics, industrial IoT, network security, and traffic/demand spikes) with prequential benchmark tables, an interactive detector selector, a WebAssembly streaming playground via [Pyodide](https://pyodide.org), embedded [JupyterLite](https://jupyterlite.readthedocs.io/) notebooks, and dataset licensing metadata in one static Hugging Face Space. All benchmark records derive directly from `benchmarks/results/`, `pysad.models.__all__`, and `pysad.utils.Data`.

## Sections

- **Benchmarks** (`?tab=odds`, `?tab=drift`, `?tab=univariate`, `?tab=compare`, `?tab=scaling`): Prequential AUROC, AUPR, mean rank, and per-point latency across 17 ODDS datasets, 17 concept-drift streams (including NASA SMAP/MSL spacecraft telemetry, SMD server clusters, and KDD network traffic), 58 NAB series, and 84 UCR series, together with unified cross-library comparisons (PySAD, PyOD, River, CapyMOA, Alibi Detect, StreamAD), dimensionality scaling (`d = 2` to `1,000`), calibration alert rates, and 1,000,000-point traced memory stability.
- **Choosing Anomaly Detector** (`?tab=selector`): Filters streaming detectors by input type, concept drift, seasonality, `explain_partial`, `predict_partial`, feature-bound requirements, and latency budget, generates a copy-ready `|` pipeline snippet, and loads selected candidates directly into the Playground.
- **Playground** (`?tab=playground`): Compares up to three streaming detectors point by point in browser WebAssembly on synthetic drift, NAB NYC Taxi demand, ODDS Arrhythmia, or your own telemetry/log CSV kept in browser memory, with `ConformalProbabilityCalibrator` and `SPOTProbabilityCalibrator`, spike injection, a live 60 FPS canvas, and `LODA.explain_partial()` feature attribution.
- **Notebooks** (`?tab=notebooks`): Embedded JupyterLite environment running `nyc_taxi_alerts.ipynb` and `quickstart.ipynb` locally in WebAssembly under `./notebooks/`.
- **Datasets** (`?tab=datasets`): Covers all 13 `pysad.utils.Data` loaders with license terms, redistribution status, legal steps for restricted sources (UCR, Yahoo S5, SWaT), and searchable SHA-256 checksums.

## Companion Spaces and Documentation

- **Server-Side Lab & Live SSE Dashboard**: [selimfirat/pysad-studio](https://huggingface.co/spaces/selimfirat/pysad-studio) (Gradio experiments, extra explainers, and Server-Sent Events streaming).
- **Hosted MCP Server**: [selimfirat/pysad-mcp](https://huggingface.co/spaces/selimfirat/pysad-mcp) (Streamable HTTP Model Context Protocol endpoint).
- **Documentation**: [pysad.readthedocs.io](https://pysad.readthedocs.io/en/stable/) ([Real-World Use Cases](https://pysad.readthedocs.io/en/latest/use_cases.html), [Live Dashboard Guide](https://pysad.readthedocs.io/en/latest/guides/live_dashboard.html), [MCP Guide](https://pysad.readthedocs.io/en/latest/guides/mcp.html)).

## Run locally

```bash
python scripts/sync_hf_spaces.py --spaces space --stage-only --stage-dir /tmp/pysad-spaces
python -m http.server 7860 --directory /tmp/pysad-spaces/space
```
