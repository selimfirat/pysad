---
title: PySAD Hosted MCP Server
emoji: 🔌
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: bsd-3-clause
short_description: Remote Streamable HTTP MCP server for PySAD.
---

# PySAD Hosted MCP Server

Streamable HTTP [Model Context Protocol (MCP)](https://modelcontextprotocol.io) server for [PySAD](https://github.com/selimfirat/pysad) ([MCP Documentation](https://pysad.readthedocs.io/en/latest/guides/mcp.html) · [Real-World Use Cases](https://pysad.readthedocs.io/en/latest/use_cases.html)). Connect AI assistants and agents to score live telemetry, financial transactions, AIOps metrics, and drifting streams with calibrated alerts and feature explanations.

- **Endpoint**: `https://selimfirat-pysad-mcp.hf.space/mcp`
- **Registered tools**: Exposes detectors from `pysad.models.__all__`, statistics and drift meters from `pysad.statistics.__all__`, `pysad_explain`, `pysad_stream`, and stateful session tools (with arbitrary local CSV paths disabled).
- **HTTP test UI**: Lists registered tools at `/api/tools` and invokes individual tools at `/api/try`.

## PySAD Hugging Face Spaces

- **PySAD Space (Benchmarks, Selector, Playground & Notebooks)**: [selimfirat/pysad-space](https://huggingface.co/spaces/selimfirat/pysad-space) ([Choosing Anomaly Detector](https://selimfirat-pysad-space.static.hf.space/?tab=selector), [Datasets](https://selimfirat-pysad-space.static.hf.space/?tab=datasets))
- **Studio & Live SSE Lab**: [selimfirat/pysad-studio](https://huggingface.co/spaces/selimfirat/pysad-studio)
