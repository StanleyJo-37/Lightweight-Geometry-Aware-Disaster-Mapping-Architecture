# Drone app. Build from this folder:
#   docker build -t drone-app .
#   docker run --rm --network host \
#     -v "$PWD/recordings:/app/recordings:ro" -v "$PWD/missions:/app/missions" \
#     -e DRONE_UPLINK__URL=http://localhost:9000/uplink drone-app
#
# Settings are the DRONE_* environment variables (see src/app/config.py).
# uv installs the exact Python the project pins (requires-python in pyproject.toml).
FROM debian:bookworm-slim

# A recent uv: it can only download the Python versions it knows about, and
# this project pins an exact patch release.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# iproute2: `tc` and `ip` for the netem faults and the MPTCP endpoints (needs
# cap_add: [NET_ADMIN]). libgomp1: torch.
RUN apt-get update \
    && apt-get install -y --no-install-recommends iproute2 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (large: torch, TensorRT), so editing the source does not reinstall them.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# Not baked into the image, mount them: the recorded flight, the model files,
# the mission logs and the disk queue. Relative paths in the config resolve here.
VOLUME ["/app/recordings", "/app/models", "/app/missions", "/app/queue"]

CMD ["uv", "run", "--no-sync", "python", "-m", "app.main"]
