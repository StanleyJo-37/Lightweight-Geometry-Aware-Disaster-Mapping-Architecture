import hashlib
import json
from typing import Literal
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from onboard.src.onboard.utils.classes import SemanticClass


class SharedBaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

class UplinkConfig(SharedBaseConfig):
    url: str = "http://localhost:9000/uplink"

class LogConfig(SharedBaseConfig):
    dir: Path = Path("missions")
    
class CameraConfig(SharedBaseConfig):
    backend: Literal["replay"] = "replay"
    fps: float = 2.0
    recording_dir: Path = Path("recordings/dummy")
    replay_speed: float = Field(1.0, gt=0)

class InferenceConfig(SharedBaseConfig):
    backend: Literal["fake", "onnx", "tensorrt"] = "tensorrt"
    seed: int = 0
    onnx_path: Path = Path("models/model.onnx")
    engine_path: Path = Path("models/model.engine")

class TelemetryConfig(SharedBaseConfig):
    telemetry_val: float = 2.0

class PackagerConfig(SharedBaseConfig):
    damage_weights: dict[SemanticClass, float] = {
        SemanticClass.BUILDING_MINOR_DAMAGE: 1.0,
        SemanticClass.BUILDING_MAJOR_DAMAGE: 2.0,
        SemanticClass.BUILDING_TOTAL_DESTRUCTION: 3.0,
        SemanticClass.ROAD_BLOCKED: 1.0,
    }

class SenderConfig(SharedBaseConfig):
    sender_val: float = 2.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DRONE_", env_nested_delimiter="__", extra="forbid"
    )
    uplink: UplinkConfig = UplinkConfig()
    log: LogConfig = LogConfig()
    camera: CameraConfig = CameraConfig(replay_speed=1.0)
    inference: InferenceConfig = InferenceConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    packager: PackagerConfig = PackagerConfig()
    sender: SenderConfig = SenderConfig()


def config_hash(settings: Settings) -> str:
    """Short, stable fingerprint of the effective config (same config -> same hash)."""
    text = json.dumps(settings.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
