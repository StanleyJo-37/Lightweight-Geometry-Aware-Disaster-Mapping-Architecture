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

# Packages land in /data (mount a volume there to keep them).
ENV GS_DATA_DIR=/data \
    GS_HOST=0.0.0.0 \
    GS_PORT=9000
# Listen with Multipath TCP for the drone's S5 setup: -e GS_MPTCP=true
VOLUME /data
EXPOSE 9000

CMD ["uv", "run", "--no-sync", "app"]
