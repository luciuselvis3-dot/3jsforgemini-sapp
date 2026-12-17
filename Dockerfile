FROM debian:bookworm-slim

ARG BLENDER_MAJOR=4.2
ARG BLENDER_VERSION=4.2.23

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PORT=7860 \
    HOST=0.0.0.0 \
    EXPORTS_DIR=/app/exports \
    BLENDER_BIN=/usr/local/bin/blender \
    RENDER_SAMPLES=48 \
    RENDER_WIDTH=800 \
    RENDER_HEIGHT=600 \
    BLENDER_TIMEOUT_SECONDS=180

# Minimal headless runtime libraries for Blender Cycles CPU + OpenImageDenoise (no X11/GUI needed).
# If you ever switch from Cycles CPU to EEVEE, also install `xvfb` and wrap blender with `xvfb-run -a`.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        xz-utils \
        libgl1 \
        libegl1 \
        libxi6 \
        libxrender1 \
        libxkbcommon0 \
        libsm6 \
        libice6 \
        libxfixes3 \
        libgomp1 \
    && curl -fsSL "https://download.blender.org/release/Blender${BLENDER_MAJOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
        -o /tmp/blender.tar.xz \
    && mkdir -p /opt/blender \
    && tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm -f /tmp/blender.tar.xz \
    && ln -s /opt/blender/blender /usr/local/bin/blender \
    && rm -rf /var/lib/apt/lists/*

# Install uv from the official image.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy project metadata first for better Docker layer caching.
COPY pyproject.toml ./
RUN uv python install 3.11 && uv sync --no-dev

# Copy application source and create exports directory.
COPY server.py blender_worker.py README.md ./
RUN mkdir -p /app/exports

# Optional: run as non-root user (compatible with Hugging Face Spaces UID 1000).
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1

CMD ["uv", "run", "--no-dev", "python", "server.py"]
