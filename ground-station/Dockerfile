# Ground station API. Build from this folder:
#   docker build -t ground-station .
#   docker run --rm -p 9000:9000 -v "$PWD/missions:/data" ground-station
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so editing the source does not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# iproute2: `ip mptcp endpoint add`, for the S5 simulation setup. After the
# dependency layers, so they stay cached.
RUN apt-get update \
    && apt-get install -y --no-install-recommends iproute2 \
    && rm -rf /var/lib/apt/lists/*

# Packages land in /data (mount a volume there to keep them).
ENV GS_STORAGE__DATA_DIR=/data \
    GS_SERVER__HOST=0.0.0.0 \
    GS_SERVER__PORT=9000
# Listen with Multipath TCP for the drone's S5 setup: -e GS_SERVER__MPTCP=true
VOLUME /data
EXPOSE 9000

CMD ["uv", "run", "--no-sync", "app"]
