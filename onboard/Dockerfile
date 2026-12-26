# Drone app. Build from this folder:
#   docker build -t drone-app .
#   docker run --rm --network host \
#     -v "$PWD/recordings:/app/recordings:ro" -v "$PWD/missions:/app/missions" \
#     -e DRONE_UPLINK__URL=http://localhost:9000/uplink drone-app
#
# Settings are the DRONE_* environment variables (see src/app/config.py).
# For the Gazebo camera add DRONE_CAMERA__BACKEND=gazebo and
# DRONE_CAMERA__GAZEBO_TOPIC=<topic from `gz topic -l`>. --network host lets it
# find the simulator, and GZ_PARTITION must match the simulator's (both default
# to "drone", see simulation/docker-compose.yml).
#
# uv installs the exact Python the project pins (requires-python in pyproject.toml).
# Ubuntu 24.04 because the Gazebo Python bindings are built for its Python 3.12.
FROM ubuntu:24.04

# A recent uv: it can only download the Python versions it knows about, and
# this project pins an exact patch release.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1

# iproute2: `tc` and `ip` for the netem faults and the MPTCP endpoints (needs
# cap_add: [NET_ADMIN]). libgomp1: torch. The python3-gz-* packages are the
# Gazebo Harmonic bindings for the gazebo camera, from the Gazebo apt repository.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl iproute2 libgomp1 \
    && curl -fsSL https://packages.osrfoundation.org/gazebo.gpg \
        -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable noble main" \
        > /etc/apt/sources.list.d/gazebo-stable.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3-gz-transport13 python3-gz-msgs10 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (large: torch, TensorRT), so editing the source does not reinstall them.
# The build-model group is left out: it is for making the engine, not for running it. So are
# TensorRT's builder libraries (about 6 GB), deleted in this same layer or they would still count.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project \
    && rm .venv/lib/python3.12/site-packages/tensorrt_libs/libnvinfer_builder_resource_*

COPY src ./src
RUN uv sync --frozen --no-dev

# Let the venv see the system Gazebo bindings. A .pth file goes after the venv's
# own packages, so the venv's protobuf stays the one in use (PYTHONPATH would
# put the older system copy first).
RUN echo /usr/lib/python3/dist-packages \
    > "$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/system-gazebo.pth"

# procps: `pkill`, used by the fault scripts (simulation/netem/clear.sh). Down here
# so the dependency layers above stay cached.
RUN apt-get update \
    && apt-get install -y --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/*

# The Gazebo partition this app joins; the simulator must use the same one.
ENV GZ_PARTITION=drone

# Not baked into the image, mount them: the recorded flight, the model files,
# the mission logs and the disk queue. Relative paths in the config resolve here.
VOLUME ["/app/recordings", "/app/models", "/app/missions", "/app/queue"]

CMD ["uv", "run", "--no-sync", "python", "-m", "app.main"]
