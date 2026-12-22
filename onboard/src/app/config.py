
import hashlib
import json
from typing import Literal
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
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
    # model in the baylands world; `gz topic -l` lists the real ones.
    gazebo_topic: str = "/world/baylands/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/image"
    recording_dir: Path = Path("recordings/dummy")
    replay_speed: float = Field(default=1.0, gt=0)

class InferenceConfig(SharedBaseConfig):
    backend: Literal["fake", "onnx", "tensorrt"] = "fake"
    seed: int = 0
    onnx_path: Path = Path("models/model.onnx")
    engine_path: Path = Path("models/model.engine")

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
    
# Resilient Mechanisms -- End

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


def config_hash(settings: Settings) -> str:
    """Short, stable fingerprint of the effective config (same config -> same hash)."""
    text = json.dumps(settings.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
