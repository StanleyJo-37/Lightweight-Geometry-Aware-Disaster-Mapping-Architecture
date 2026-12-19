from typing import Literal
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SharedBaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RunConfig(SharedBaseConfig):
    setup: Literal["S1", "S2", "S3", "S4", "S5"] = "S1"
    fault: Literal["F1", "F2", "F3", "F4"] = "F1"
    seed: int = 1


class UplinkConfig(SharedBaseConfig):
    url: str = "http://localhost:9000/uplink"


class PathsConfig(SharedBaseConfig):
    log_dir: Path = Path()


class CameraConfig(SharedBaseConfig):
    backend: Literal["replay"] = "replay"
    fps: float = 2.0
    recording_dir: Path = Path("recordings/dummy")
    replay_speed: float = Field(1.0, gt=0)


class InferenceConfig(SharedBaseConfig):
    onnx_path: Path = Path("/models/model.onnx")


class TelemetryConfig(SharedBaseConfig):
    telemetry_val: float = 2.0


class PackagerConfig(SharedBaseConfig):
    packager_val: float = 2.0


class SenderConfig(SharedBaseConfig):
    sender_val: float = 2.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DRONE_", env_nested_delimiter="__", extra="forbid"
    )
    run: RunConfig = RunConfig()
    uplink: UplinkConfig = UplinkConfig()
    paths: PathsConfig = PathsConfig()
    camera: CameraConfig = CameraConfig()
    inference: InferenceConfig = InferenceConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    packager: PackagerConfig = PackagerConfig()
    sender: SenderConfig = SenderConfig()
