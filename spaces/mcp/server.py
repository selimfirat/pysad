"""Hosted Remote PySAD MCP Server (Streamable HTTP + Browser Workbench) for Hugging Face Spaces."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Mount, Route

import pysad
from pysad.mcp.server import create_mcp_server

SPACE_DIR = Path(__file__).resolve().parent
ENDPOINT_URL = "https://selimfirat-pysad-mcp.hf.space/mcp"
MAX_TRY_BODY_BYTES = 128 * 1024

mcp_server = create_mcp_server(allow_local_csv=False)
_mcp_http_app = mcp_server.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


def _categorize_tool(name: str) -> str:
    if name in {
        "initialize_detector",
        "initialize_calibrator",
        "initialize_stream",
        "score_point",
        "score_batch",
        "get_status",
        "reset_session",
        "list_detectors",
        "list_calibrators",
        "list_data_sources",
    }:
        return "session"
    if name == "pysad_explain":
        return "explain"
    if name == "pysad_stream":
        return "pipeline"
    if name.endswith("meter"):
        return "statistic"
    return "detector"


async def _tool_inventory() -> list[dict[str, Any]]:
    tools = await mcp_server.list_tools()
    items = [
        {
            "name": tool.name,
            "category": _categorize_tool(tool.name),
            "description": tool.description or "",
            "inputSchema": getattr(tool, "input_schema", None)
            or getattr(tool, "inputSchema", None),
        }
        for tool in tools
    ]
    return sorted(items, key=lambda x: (x["category"], x["name"]))


async def health(request: Request) -> JSONResponse:
    """Return service health and auto-discovered MCP tool counts."""
    tools = await _tool_inventory()
    return JSONResponse(
        {
            "status": "ok",
            "pysad_version": pysad.__version__,
            "endpoint": ENDPOINT_URL,
            "tool_count": len(tools),
            "detector_count": sum(1 for t in tools if t["category"] == "detector"),
            "statistic_count": sum(1 for t in tools if t["category"] == "statistic"),
            "session_count": sum(1 for t in tools if t["category"] == "session"),
        }
    )


async def api_tools(request: Request) -> JSONResponse:
    """Return all auto-discovered MCP tools and their schemas."""
    tools = await _tool_inventory()
    return JSONResponse(
        {"pysad_version": pysad.__version__, "endpoint": ENDPOINT_URL, "tools": tools}
    )


def _parse_try_request(raw_body: bytes) -> tuple[str, dict[str, Any]] | JSONResponse:
    if len(raw_body) > MAX_TRY_BODY_BYTES:
        return JSONResponse({"error": "Request body exceeds 128 KB limit."}, status_code=413)
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        return JSONResponse({"error": f"Invalid JSON: {exc}"}, status_code=400)

    tool_name = str(payload.get("name", "")).strip()
    arguments = payload.get("arguments") or {}
    if not tool_name or not isinstance(arguments, dict):
        return JSONResponse({"error": "Provide 'name' and object 'arguments'."}, status_code=400)

    data_arg = arguments.get("data")
    if isinstance(data_arg, list) and len(data_arg) > 500:
        return JSONResponse(
            {"error": "Browser try workbench limits 'data' to 500 points."}, status_code=400
        )
    return tool_name, arguments


def _decode_text_content(content: Any) -> Any:
    if len(content) == 1 and hasattr(content[0], "text"):
        try:
            return json.loads(content[0].text)
        except json.JSONDecodeError:
            return content[0].text
    return [c.model_dump() for c in content]


def _format_tool_result(tool_name: str, result: Any) -> JSONResponse:
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return JSONResponse({"tool": tool_name, "result": structured})

    content = getattr(result, "content", None)
    if content is not None:
        return JSONResponse({"tool": tool_name, "result": _decode_text_content(content)})

    if isinstance(result, tuple) and len(result) == 2:
        items, struct = result
        formatted = struct if struct is not None else [c.model_dump() for c in items]
        return JSONResponse({"tool": tool_name, "result": formatted})
    return JSONResponse({"tool": tool_name, "result": result})


async def api_try(request: Request) -> JSONResponse:
    """Execute a bounded MCP tool call for interactive browser testing."""
    parsed = _parse_try_request(await request.body())
    if isinstance(parsed, JSONResponse):
        return parsed
    tool_name, arguments = parsed

    try:
        result = await mcp_server.call_tool(tool_name, arguments)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return _format_tool_result(tool_name, result)


async def index(request: Request) -> HTMLResponse:
    """Serve the hosted MCP Server guide and interactive tool workbench."""
    html = (SPACE_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@contextlib.asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    """Run the MCP Streamable HTTP session manager across the Starlette lifespan."""
    async with mcp_server.session_manager.run():
        yield


app = Starlette(
    lifespan=lifespan,
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/tools", api_tools, methods=["GET"]),
        Route("/api/try", api_try, methods=["POST"]),
        Mount("/", app=_mcp_http_app),
    ],
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "7860"))
    )
