---
title: PySAD Live Streaming Dashboard
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: bsd-3-clause
short_description: Real-time SSE streaming dashboard powered by PySAD.
---

# PySAD Live Streaming Dashboard

Server-side streaming dashboard for [PySAD](https://github.com/selimfirat/pysad) ([Documentation](https://pysad.readthedocs.io/en/latest/guides/live_dashboard.html)) using Server-Sent Events (SSE).

- Reads available detectors and probability calibrators from the installed `pysad` package.
- Streams Synthetic Drift, NAB NYC Taxi, ODDS Arrhythmia, ULB Credit Card Fraud, or uploaded CSV files.
- Injects synthetic spikes during an active stream and prints the equivalent `pysad-live` CLI flags.

## PySAD Hugging Face Spaces

- **Benchmarks, Choosing Anomaly Detector & Datasets**: [selimfirat/pysad-benchmark](https://huggingface.co/spaces/selimfirat/pysad-benchmark)
- **Browser Playground + Notebooks**: [selimfirat/pysad-playground](https://huggingface.co/spaces/selimfirat/pysad-playground)
- **Full Gradio Lab**: [selimfirat/pysad-studio](https://huggingface.co/spaces/selimfirat/pysad-studio)
- **Remote MCP Server**: [selimfirat/pysad-mcp](https://huggingface.co/spaces/selimfirat/pysad-mcp)
