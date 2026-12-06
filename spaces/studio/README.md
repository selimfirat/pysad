---
title: PySAD Studio & Live SSE Lab
emoji: 🧪
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: bsd-3-clause
short_description: PySAD server lab: Gradio experiments & live SSE streaming.
---

# PySAD Studio & Live SSE Lab

Server-side Docker environment for [PySAD](https://github.com/selimfirat/pysad) ([Documentation](https://pysad.readthedocs.io/en/stable/) · [Real-World Use Cases](https://pysad.readthedocs.io/en/latest/use_cases.html)) combining the Gradio experiment workbench (`/`) and the FastAPI Server-Sent Events (SSE) live streaming dashboard (`/live`). Prototype real-world streaming detectors (for fraud transactions, sensor & space telemetry, network edge graphs, and demand spikes) with automatic discovery of detectors, probability calibrators, explainable models (`explain_partial`), and drift monitors from the installed package.

## Capabilities

- **Real-world streams & custom CSVs**: Compare 1 to 3 detectors on ULB Credit Card Fraud (30 features), NAB NYC Taxi demand, ODDS Arrhythmia, synthetic graph edges (`MIDAS`), concept-drift streams, or uploaded telemetry/sensor CSV files.
- **Feature attribution**: Run `explain_partial` on `LODA`, `HalfSpaceTrees`, `FeedbackHST`, `KitNet`, and `OnlineIsolationForest` to inspect which features triggered an alert.
- **Concept drift adaptation**: Evaluate `DriftAdaptiveDetector` with drift monitors such as `ADWINMeter`, `DDMMeter`, `EDDMMeter`, `PageHinkleyMeter`, and `KSWINMeter`.
- **Live SSE dashboard (`/live`)**: Stream prequential scores over Server-Sent Events, inject synthetic `+6 sigma` spikes mid-stream, and copy the matching `pysad-live` CLI flags.

## PySAD Hugging Face Spaces

- **PySAD Space (Benchmarks, Selector, Playground & Notebooks)**: [selimfirat/pysad-space](https://huggingface.co/spaces/selimfirat/pysad-space) ([Choosing Anomaly Detector](https://selimfirat-pysad-space.static.hf.space/?tab=selector), [Datasets](https://selimfirat-pysad-space.static.hf.space/?tab=datasets))
- **Hosted MCP Server**: [selimfirat/pysad-mcp](https://huggingface.co/spaces/selimfirat/pysad-mcp)
- **Guides**: [Real-World Use Cases](https://pysad.readthedocs.io/en/latest/use_cases.html), [Live Dashboard Guide](https://pysad.readthedocs.io/en/latest/guides/live_dashboard.html), [MCP Server Guide](https://pysad.readthedocs.io/en/latest/guides/mcp.html)
