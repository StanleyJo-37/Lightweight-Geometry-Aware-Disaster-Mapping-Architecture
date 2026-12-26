
import hashlib
import json
from typing import Literal
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.utils.classes import SemanticClass


class SharedBaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

class UplinkConfig(SharedBaseConfig):
    url: str = "http://localhost:9000/uplink"
    # An upload fails when no chunk is confirmed for this long (not when it
    # takes long overall), so a slow but moving upload never times out.
    timeout_s: float = 10.0
    # Reserved: chunks are sent one at a time for now (see Uplink.upload).
    max_in_flight_bytes: int = Field(default=262144, ge=1)

class LogConfig(SharedBaseConfig):
    dir: Path = Path("missions")
    console: bool = True  # also print each event to stderr
    
class CameraConfig(SharedBaseConfig):
    backend: Literal["replay", "gazebo"] = "replay"
    fps: float = 2.0
    # gazebo: the camera sensor's image topic. The default is the PX4 x500_mono_cam_down
    # model in the michael world (simulation/world/michael.sdf); `gz topic -l` lists the real ones.
    gazebo_topic: str = "/world/michael/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/image"
    recording_dir: Path = Path("recordings/dummy")
    replay_speed: float = Field(default=1.0, gt=0)

class InferenceConfig(SharedBaseConfig):
    backend: Literal["fake", "onnx", "tensorrt"] = "fake"
    seed: int = 0
    onnx_path: Path = Path("model/onnx/lora_model_fp32.onnx")
    engine_path: Path = Path("model/trt/model.engine")
    # Put the depth map on the telemetry altitude (needs a position on the frame; without one the depth stays as the model gave it).
    depth_from_altitude: bool = True

class TelemetryConfig(SharedBaseConfig):
    # replay: the positions saved with the camera's recording. mavsdk: PX4 over MAVLink.
    backend: Literal["none", "replay", "mavsdk"] = "replay"
    address: str = "udp://:14540"  # MAVSDK connection URL; PX4 SITL's usual MAVLink port
    keep_s: float = Field(default=30.0, gt=0)  # how much position history to keep
    max_age_s: float = Field(default=2.0, gt=0)  # a position further from the capture time is not used

class PackagerConfig(SharedBaseConfig):
    damage_weights: dict[SemanticClass, float] = {
        SemanticClass.BUILDING_MINOR_DAMAGE: 1.0,
        SemanticClass.BUILDING_MAJOR_DAMAGE: 2.0,
        SemanticClass.BUILDING_TOTAL_DESTRUCTION: 3.0,
        SemanticClass.ROAD_BLOCKED: 1.0,
    }

# Resilient Mechanisms -- Start
class StoreAndForwardConfig(SharedBaseConfig):
    enabled: bool = False
    queue_dir: Path = Path("queue")
    
class AdaptiveQualityConfig(SharedBaseConfig):
    enabled: bool = False
    start_level: Literal["high", "medium", "low"] = "high"
    frame_interval_s: float = Field(default=0.5, gt=0)  # 2 fps
    speed_window: int = Field(default=20, ge=1)  # speeds in the harmonic mean
    size_window: int = Field(default=20, ge=1)  # sizes in the per-level average
    margin: float = Field(default=0.85, gt=0, le=1)  # FESTIVE
    step_down_wait_s: float = Field(default=2.0, gt=0)  # backup: oldest new frame waited this long
    step_up_min_frames: int = Field(default=4, ge=1)  # new frames sent at a level before stepping up
    tick_s: float = Field(default=0.25, gt=0)  # fallback evaluation period

class DamageFirstConfig(SharedBaseConfig):
    enabled: bool = False

class MultipathTCPConfig(SharedBaseConfig):
    enabled: bool = False
    # The ground station's address on the second path. A new connection goes there when
    # the uplink url's address does not answer: MPTCP only adds paths to a connection
    # that is already open. None = only the url's address.
    backup_host: str | None = None
    
# Resilient Mechanisms -- End

# The mechanisms each setup turns on (spec section 9): cumulative from S1 to S5.
SETUPS: dict[str, dict[str, bool]] = {
    "S1": {"store_and_forward": False, "adaptive_quality": False, "damage_first": False, "multipath_tcp": False},
    "S2": {"store_and_forward": True, "adaptive_quality": False, "damage_first": False, "multipath_tcp": False},
    "S3": {"store_and_forward": True, "adaptive_quality": True, "damage_first": False, "multipath_tcp": False},
    "S4": {"store_and_forward": True, "adaptive_quality": True, "damage_first": True, "multipath_tcp": False},
    "S5": {"store_and_forward": True, "adaptive_quality": True, "damage_first": True, "multipath_tcp": True},
}


class RunConfig(SharedBaseConfig):
    """Which cell of the experiment matrix this run is (5 setups x 4 faults x
    3 seeds). A label for the logs: the mechanisms themselves come from the
    sender settings, and a setup that disagrees with them is refused."""

    setup: Literal["S1", "S2", "S3", "S4", "S5"] | None = None
    fault: Literal["F1", "F2", "F3", "F4"] | None = None
    seed: int | None = None  # the netem seed (F3 jitter)

    @property
    def name(self) -> str | None:
        """S3-F2-seed1, or None until all three are set."""
        if self.setup and self.fault and self.seed is not None:
            return f"{self.setup}-{self.fault}-seed{self.seed}"
        return None


class SenderConfig(SharedBaseConfig):
    store_and_forward: StoreAndForwardConfig = StoreAndForwardConfig()
    adaptive_quality: AdaptiveQualityConfig = AdaptiveQualityConfig()
    damage_first: DamageFirstConfig = DamageFirstConfig()
    multipath_tcp: MultipathTCPConfig = MultipathTCPConfig()
    
    retry_delay_s: float = 2.0
    stats_interval_s: float = Field(default=1.0, gt=0)  # queue_stats event period
    drain_timeout_s: float = 60.0


    

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DRONE_", env_nested_delimiter="__", extra="forbid"
    )
    # Names this mission on the ground station. Default: the start timestamp.
    mission_id: str | None = None
    uplink: UplinkConfig = UplinkConfig()
    log: LogConfig = LogConfig()
    camera: CameraConfig = CameraConfig()
    inference: InferenceConfig = InferenceConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    packager: PackagerConfig = PackagerConfig()
    sender: SenderConfig = SenderConfig()
    run: RunConfig = RunConfig()

    @model_validator(mode="after")
    def _setup_matches_mechanisms(self):
        if self.run.setup is None:
            return self
        actual = {k: getattr(self.sender, k).enabled for k in SETUPS["S1"]}
        wrong = {k: v for k, v in SETUPS[self.run.setup].items() if actual[k] != v}
        if wrong:
            raise ValueError(
                f"run.setup {self.run.setup} needs "
                + ", ".join(f"sender.{k}.enabled={v}" for k, v in wrong.items())
            )
        return self


def config_hash(settings: Settings) -> str:
    """Short, stable fingerprint of the effective config (same config -> same hash)."""
    text = json.dumps(settings.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
