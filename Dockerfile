FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PORT=8000

# System deps needed by matplotlib/pillow/scipy/shapely wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml server.py README.md ./

RUN uv sync --no-dev

EXPOSE 8000

CMD ["sh", "-c", "uv run server.py --transport streamable-http --host 0.0.0.0 --port ${PORT}"]
