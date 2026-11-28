---
title: PySAD Streaming Anomaly Detection Playground & Notebooks
emoji: 📡
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: bsd-3-clause
short_description: Live browser playground & notebooks for PySAD.
---

# PySAD Playground & JupyterLite Notebooks

Browser environment for prequential streaming anomaly detection in [PySAD](https://github.com/selimfirat/pysad) ([Documentation](https://pysad.readthedocs.io/en/stable/)). Python runs locally in WebAssembly via [Pyodide](https://pyodide.org), paired with [JupyterLite example notebooks](./notebooks/lab/index.html?path=nyc_taxi_alerts.ipynb).

- **Streams and local CSV input**: Test the 4-sensor synthetic drift stream, NAB NYC Taxi series, ODDS Arrhythmia (274 features), or an uploaded CSV kept in browser memory.
- **Automatic detector discovery**: Starts with `LocalOutlierProbability`, `RSHash`, and `LODA`, and loads additional compatible detectors from `manifest.json` or the `?detectors=` query parameter.
- **JupyterLite notebooks**: Runs bundled example notebooks under `/notebooks/` (for example `./notebooks/lab/index.html?path=nyc_taxi_alerts.ipynb`).
- **Probability calibration and spike injection**: Compare `ConformalProbabilityCalibrator` and `SPOTProbabilityCalibrator`, set alert thresholds, and inject spikes into chosen features.
- **Worker execution and attribution**: Scores points in a Web Worker, renders the live 60 FPS canvas, and computes `LODA.explain_partial()` contributions.

## PySAD Hugging Face Spaces & Guides

- **Benchmarks, Choosing Anomaly Detector & Datasets**: [selimfirat/pysad-benchmark](https://huggingface.co/spaces/selimfirat/pysad-benchmark) ([Choosing Anomaly Detector](https://selimfirat-pysad-benchmark.static.hf.space/?tab=selector), [Datasets](https://selimfirat-pysad-benchmark.static.hf.space/?tab=datasets))
- **Documentation**: [pysad.readthedocs.io](https://pysad.readthedocs.io/en/stable/) ([Live Dashboard Guide](https://pysad.readthedocs.io/en/latest/guides/live_dashboard.html), [MCP Guide](https://pysad.readthedocs.io/en/latest/guides/mcp.html))
- **Self-hosted / HF PRO Space templates**: See `spaces/studio/`, `spaces/live/`, and `spaces/mcp/` in the [GitHub repository](https://github.com/selimfirat/pysad/tree/master/spaces).

## Run locally

```bash
python scripts/sync_hf_spaces.py --spaces playground --stage-only --stage-dir /tmp/pysad-spaces
python -m http.server 7860 --directory /tmp/pysad-spaces/playground
```
