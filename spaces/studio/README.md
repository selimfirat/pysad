---
title: PySAD Full Gradio Lab
emoji: 🧪
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
python_version: "3.12"
pinned: false
license: bsd-3-clause
short_description: Full PySAD Gradio lab: detectors, drift & explainability.
---

# PySAD Gradio Lab

Server-side Gradio interface for [PySAD](https://github.com/selimfirat/pysad) ([Documentation](https://pysad.readthedocs.io/en/stable/)). Reads streaming detectors, probability calibrators, explainable models (`explain_partial`), and drift monitors from the installed package.

## Capabilities

- **Detectors and calibrators**: Compare 1 to 3 detectors on synthetic drift streams, NAB NYC Taxi, ODDS Arrhythmia, ULB Credit Card Fraud (30 features), synthetic graph edges (`MIDAS`), or uploaded CSV files.
- **Feature attribution**: Run `explain_partial` on `LODA`, `HalfSpaceTrees`, `FeedbackHST`, `KitNet`, and `OnlineIsolationForest`.
- **Concept drift adaptation**: Evaluate `DriftAdaptiveDetector` with drift monitors such as `ADWINMeter`, `DDMMeter`, `EDDMMeter`, `PageHinkleyMeter`, and `KSWINMeter`.

## PySAD Hugging Face Spaces

- **Benchmarks, Choosing Anomaly Detector & Datasets**: [selimfirat/pysad-benchmark](https://huggingface.co/spaces/selimfirat/pysad-benchmark)
- **Browser Playground + Notebooks**: [selimfirat/pysad-playground](https://huggingface.co/spaces/selimfirat/pysad-playground)
- **Live Dashboard Guide**: [docs](https://pysad.readthedocs.io/en/latest/guides/live_dashboard.html)
- **MCP Server Guide**: [docs](https://pysad.readthedocs.io/en/latest/guides/mcp.html)
