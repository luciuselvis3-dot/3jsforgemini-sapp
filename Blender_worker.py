"""Stateless Streamable HTTP MCP server for headless Blender 3D .glb generation."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.staticfiles import StaticFiles

from blender_worker import (
    DEFAULT_BLENDER_BIN,
    DEFAULT_HEIGHT,
    DEFAULT_SAMPLES,
    DEFAULT_TIMEOUT,
    DEFAULT_WIDTH,
    BlenderBuildError,
    run_blender_build,
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("blender-mcp-server")

PORT = int(os.getenv("PORT", "7860"))
HOST = os.getenv("HOST", "0.0.0.0")
EXPORTS_DIR = Path(os.getenv("EXPORTS_DIR", "./exports")).resolve()
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def get_public_base_url() -> str:
    """Resolve the public HTTPS base URL for generated /exports download links."""
    explicit = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if explicit:
        return explicit

    # Hugging Face Spaces sets SPACE_HOST automatically (e.g. user-space.hf.space).
    space_host = os.getenv("SPACE_HOST", "").strip().strip("/")
    if space_host:
        if space_host.startswith(("http://", "https://")):
            return space_host
        return f"https://{space_host}"

    return f"http://localhost:{PORT}"


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


mcp = FastMCP(
    name="blender-3d-asset-server",
    instructions=(
        "Generate procedural 3D .glb models and CPU-rendered Cycles preview PNGs "
        "using headless Blender. Pass either a descriptive natural-language prompt "
        "or a JSON scene specification with an 'objects' array."
    ),
    stateless_http=True,
    json_response=True,
    streamable_http_path="/mcp",
)


@mcp.tool()
async def generate_3d_asset(prompt_or_spec: str, filename: str) -> str:
    """Generate a procedural 3D .glb model and CPU-rendered preview PNG in headless Blender.

    Args:
        prompt_or_spec: Natural-language description (e.g., "matte black sci-fi lamp with brass accents")
            or a JSON specification string containing an "objects" list of primitives and PBR materials.
        filename: Desired output basename (without extension or with .glb). Sanitized safely on disk.

    Returns:
        Text summary containing public download URLs for the exported .glb and preview .png.
    """
    if not prompt_or_spec or not prompt_or_spec.strip():
        return "Error: 'prompt_or_spec' must not be empty."

    try:
        result = await run_blender_build(
            prompt_or_spec=prompt_or_spec,
            filename=filename,
            exports_dir=EXPORTS_DIR,
            blender_bin=DEFAULT_BLENDER_BIN,
            samples=DEFAULT_SAMPLES,
            width=DEFAULT_WIDTH,
            height=DEFAULT_HEIGHT,
            timeout_seconds=DEFAULT_TIMEOUT,
        )
    except ValueError as exc:
        return f"Invalid filename: {exc}"
    except BlenderBuildError as exc:
        logger.exception("Blender build failed for %s", filename)
        return f"Blender build failed: {exc}"

    base_url = get_public_base_url()
    glb_url = f"{base_url}/exports/{result.filename}.glb"
    png_url = f"{base_url}/exports/{result.filename}.png"

    dx, dy, dz = result.dimensions_m
    return (
        f"3D asset generated successfully.\n"
        f"- GLB Model: {glb_url} ({_format_bytes(result.glb_size_bytes)})\n"
        f"- Preview PNG: {png_url} ({_format_bytes(result.png_size_bytes)})\n"
        f"- Mode: {result.mode}\n"
        f"- Geometry: {result.objects} object(s), {result.vertices:,} vertices, {result.polygons:,} polygons\n"
        f"- Bounding Box (m): {dx:.3f} x {dy:.3f} x {dz:.3f}\n"
        f"- Renderer: {result.render_engine} ({result.render_samples} samples, OpenImageDenoise)\n"
        f"- Blender: {result.blender_version}"
    )


async def health_check(_: Request) -> JSONResponse:
    """Simple health probe for container platforms and reverse proxies."""
    glb_count = sum(1 for _ in EXPORTS_DIR.glob("*.glb"))
    blender_found = shutil.which(DEFAULT_BLENDER_BIN) is not None
    return JSONResponse(
        {
            "status": "ok" if blender_found else "degraded",
            "service": "blender-3d-asset-server",
            "mcp_endpoint": "/mcp",
            "exports_route": "/exports",
            "blender_available": blender_found,
            "exported_glb_count": glb_count,
            "public_base_url": get_public_base_url(),
        }
    )


def create_app():
    """Build the Starlette ASGI app exposing /mcp, /exports, and /health."""
    app = mcp.streamable_http_app()
    app.mount("/exports", StaticFiles(directory=str(EXPORTS_DIR)), name="exports")
    app.add_route("/health", health_check, methods=["GET"])
    return app


app = create_app()


def main() -> None:
    logger.info(
        "Starting blender-3d-asset-server on http://%s:%d (MCP: /mcp, Exports: /exports)",
        HOST,
        PORT,
    )
    uvicorn.run(app, host=HOST, port=PORT, log_level=os.getenv("LOG_LEVEL", "info").lower())


if __name__ == "__main__":
    main()
