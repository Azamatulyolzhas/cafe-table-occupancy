"""Application settings.

Priority (highest first): explicit overrides > environment variables > .env > settings.yaml.
Environment variables use the prefix ``TOCC_`` and ``__`` between nested keys,
e.g. ``TOCC_OCCUPANCY__ENTER_SECONDS=5``. ``TOCC_CONFIG`` points to another YAML file.

Every threshold the code uses lives here; modules receive the relevant section
instead of reading globals, so tests can pass their own values.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_YAML = ROOT_DIR / "configs" / "settings.yaml"

_yaml_path: ContextVar[Path | None] = ContextVar("tocc_yaml_path", default=None)

Anchor = Literal["bottom_center", "center"]
ClockMode = Literal["wall", "video"]
ModelSize = Literal["nano", "small", "medium"]  # larger RF-DETR weights are not Apache-2.0


def resolve_path(value: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


class AppSettings(BaseModel):
    log_level: str = "INFO"
    data_dir: Path = Path("data")


class DatabaseSettings(BaseModel):
    url: str = "sqlite:///data/tocc.db"

    def resolved_url(self) -> str:
        """SQLite URLs with relative paths are resolved against the project root."""
        prefix = "sqlite:///"
        if self.url.startswith(prefix) and self.url != "sqlite:///:memory:":
            path = Path(self.url[len(prefix) :])
            if not path.is_absolute():
                return prefix + (ROOT_DIR / path).as_posix()
        return self.url


class CameraConfig(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    source: str
    enabled: bool = True
    zones_file: Path | None = None  # default: <zones.dir>/<id>.json


class SourceSettings(BaseModel):
    reconnect_seconds: float = Field(3.0, gt=0)
    open_timeout_seconds: float = Field(10.0, gt=0)
    read_timeout_seconds: float = Field(10.0, gt=0)
    outage_seconds: float = Field(10.0, gt=0)
    loop_files: bool = True
    fallback_file_fps: float = Field(25.0, gt=0)
    # Files only: 0.25 plays 4x slower. Lets slow hardware sample a fast timelapse densely;
    # with occupancy.clock = video the scene time is unaffected.
    playback_rate: float = Field(1.0, gt=0)


class DetectionSettings(BaseModel):
    # rfdetr: PyTorch. openvino: exported model (tocc export-model), much faster on Intel CPUs/iGPUs.
    backend: Literal["rfdetr", "openvino"] = "rfdetr"
    model_size: ModelSize = "nano"
    # rfdetr: auto | cpu | cuda | mps.  openvino: auto | cpu | gpu | npu (gpu = Intel integrated graphics).
    device: str = "auto"
    # Fine-tuned weights (.pth from notebooks/finetune_colab.ipynb); None = COCO weights of model_size.
    checkpoint: Path | None = None
    # openvino only: exported .xml; None = data/models/<model_name>-openvino/<model_name>.xml
    model_path: Path | None = None
    resolution: int = Field(0, ge=0)
    cpu_threads: int = Field(0, ge=0)  # torch threads on CPU; 0 = library default (often too many)
    confidence: float = Field(0.4, gt=0, le=1)
    nms_iou: float = Field(0.7, gt=0, le=1)
    person_classes: list[str] = ["person"]  # fine-tuned model: [guest, staff]
    staff_classes: list[str] = ["staff"]  # detections of these classes are staff (if the model has them)
    item_classes: list[str] = ["cup", "bowl", "bottle", "wine glass", "fork", "knife", "spoon"]
    belonging_classes: list[str] = ["laptop", "handbag", "backpack", "cell phone"]

    def model_name(self) -> str:
        """rfdetr-<size> for COCO weights, the checkpoint's file name for fine-tuned ones."""
        return Path(self.checkpoint).stem if self.checkpoint else f"rfdetr-{self.model_size}"

    def openvino_model_path(self) -> Path:
        if self.model_path is not None:
            return resolve_path(self.model_path)
        name = self.model_name()
        return resolve_path(Path("data/models") / f"{name}-openvino" / f"{name}.xml")


class CleanlinessSettings(BaseModel):
    """NEEDS_CLEANING from a second detector trained on `table_dirty` (pipeline/cleanliness.py).

    Times are scene seconds. The model is asked only about tables without guests.
    """

    enabled: bool = False
    backend: Literal["rfdetr", "openvino"] = "rfdetr"
    checkpoint: Path = Path("data/models/rfdetr-nano-table_dirty.pth")
    # openvino only: exported .xml; None = data/models/<checkpoint name>-openvino/<checkpoint name>.xml
    model_path: Path | None = None
    device: str = "auto"
    confidence: float = Field(0.5, gt=0, le=1)
    dirty_classes: list[str] = ["table_dirty"]
    check_interval_seconds: float = Field(5.0, gt=0)  # between checks of one empty table
    confirm_checks: int = Field(3, ge=1)  # equal answers in a row to change the verdict

    def detection_settings(self, base: DetectionSettings) -> DetectionSettings:
        """Settings for the second detector: this model, its own backend and threshold."""
        return base.model_copy(
            update={
                "backend": self.backend,
                "checkpoint": self.checkpoint,
                "model_path": self.model_path,
                "device": self.device,
                "confidence": self.confidence,
                "resolution": 0,  # the checkpoint knows its resolution
            }
        )


class TrackingSettings(BaseModel):
    activation_threshold: float = Field(0.4, gt=0, le=1)
    high_conf_threshold: float = Field(0.5, gt=0, le=1)
    minimum_consecutive_frames: int = Field(2, ge=1)
    lost_track_buffer_seconds: float = Field(5.0, gt=0)
    minimum_iou: float = Field(0.1, ge=0, le=1)


class PipelineSettings(BaseModel):
    detect_fps: float = Field(2.0, ge=0)  # 0 = unlimited
    render_max_fps: float = Field(30.0, gt=0)
    jpeg_quality: int = Field(75, ge=10, le=100)
    status_heartbeat_seconds: float = Field(1.0, gt=0)


class ZoneSettings(BaseModel):
    dir: Path = Path("configs/zones")
    anchor: Anchor = "bottom_center"
    min_area_fraction: float = Field(0.003, ge=0, lt=1)  # of the frame area
    min_compactness: float = Field(0.2, ge=0, le=1)  # 4*pi*A/P^2; lower = sliver
    max_overlap_fraction: float = Field(0.1, ge=0, le=1)  # of the smaller polygon


class OccupancySettings(BaseModel):
    enter_seconds: float = Field(5.0, ge=0)
    leave_seconds: float = Field(20.0, ge=0)
    presence_hold_seconds: float = Field(1.5, ge=0)
    count_increase_delay: float = Field(2.0, ge=0)
    count_decrease_delay: float = Field(10.0, ge=0)
    count_empty_delay: float = Field(10.0, ge=0)
    count_history_size: int = Field(10, ge=1)
    # Status after guests leave when the cleanliness model has no verdict (or is off).
    after_leave_status: Literal["free", "needs_cleaning"] = "free"
    clean_confirm_seconds: float = Field(8.0, ge=0)
    item_min: int = Field(2, ge=1)
    clock: ClockMode = "wall"
    time_scale: float = Field(1.0, gt=0)

    def with_overrides(self, overrides: OccupancyOverrides | None) -> OccupancySettings:
        """Per-table thresholds: values set in the zone file win over the global ones."""
        if overrides is None:
            return self
        return self.model_copy(update=overrides.model_dump(exclude_none=True))


class OccupancyOverrides(BaseModel):
    """Per-table threshold overrides (stored in the zone JSON). Unset = use global."""

    enter_seconds: float | None = Field(None, ge=0)
    leave_seconds: float | None = Field(None, ge=0)
    presence_hold_seconds: float | None = Field(None, ge=0)
    count_increase_delay: float | None = Field(None, ge=0)
    count_decrease_delay: float | None = Field(None, ge=0)
    count_empty_delay: float | None = Field(None, ge=0)
    after_leave_status: Literal["free", "needs_cleaning"] | None = None
    clean_confirm_seconds: float | None = Field(None, ge=0)
    item_min: int | None = Field(None, ge=1)


class FilterSettings(BaseModel):
    """Who counts as a guest (see occupancy/filters.py). Times are scene seconds."""

    settled_enabled: bool = True
    settle_seconds: float = Field(3.0, ge=0)  # stand/sit still in a table zone before counting
    move_ratio: float = Field(0.35, gt=0)  # "still" = anchor moved less than this x box height
    count_untracked: bool = True  # people the tracker has not confirmed yet count as settled
    staff_roaming_enabled: bool = True
    visit_seconds: float = Field(2.0, ge=0)  # still this long at a table = a visit
    staff_min_tables: int = Field(2, ge=2)  # completed visits at this many tables = staff
    guest_confirm_seconds: float = Field(60.0, gt=0)  # still this long at one table = guest for good
    track_forget_seconds: float = Field(30.0, gt=0)  # drop history of tracks not seen this long


class PrivacySettings(BaseModel):
    blur_people: bool = True
    blur_kernel: int = Field(25, ge=3)


class AlertSettings(BaseModel):
    wait_alert_seconds: float = Field(300, gt=0)
    clean_alert_seconds: float = Field(600, gt=0)
    webhook_url: str | None = None


class ApiSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    cors_origins: list[str] = ["http://localhost:5173"]


class BotSettings(BaseModel):
    enabled: bool = False
    token: SecretStr | None = None
    allowed_chat_ids: list[int] = []


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TOCC_",
        env_nested_delimiter="__",
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app: AppSettings = AppSettings()
    database: DatabaseSettings = DatabaseSettings()
    cameras: list[CameraConfig] = [CameraConfig(id="cam1", source="0")]
    source: SourceSettings = SourceSettings()
    detection: DetectionSettings = DetectionSettings()
    tracking: TrackingSettings = TrackingSettings()
    pipeline: PipelineSettings = PipelineSettings()
    zones: ZoneSettings = ZoneSettings()
    occupancy: OccupancySettings = OccupancySettings()
    filters: FilterSettings = FilterSettings()
    cleanliness: CleanlinessSettings = CleanlinessSettings()
    privacy: PrivacySettings = PrivacySettings()
    alerts: AlertSettings = AlertSettings()
    api: ApiSettings = ApiSettings()
    bot: BotSettings = BotSettings()

    @field_validator("cameras")
    @classmethod
    def _unique_camera_ids(cls, cameras: list[CameraConfig]) -> list[CameraConfig]:
        ids = [camera.id for camera in cameras]
        if len(ids) != len(set(ids)):
            raise ValueError(f"camera ids must be unique: {ids}")
        return cameras

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_file = _yaml_path.get() or Path(os.environ.get("TOCC_CONFIG", DEFAULT_YAML))
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings, dotenv_settings]
        if yaml_file.exists():
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=yaml_file))
        return tuple(sources)

    def zones_path(self, camera_id: str) -> Path:
        """Zone file of a camera: its explicit zones_file, else <zones.dir>/<camera_id>.json."""
        for camera in self.cameras:
            if camera.id == camera_id and camera.zones_file is not None:
                return resolve_path(camera.zones_file)
        return resolve_path(self.zones.dir) / f"{camera_id}.json"

    def camera(self, camera_id: str) -> CameraConfig:
        for camera in self.cameras:
            if camera.id == camera_id:
                return camera
        raise KeyError(f"unknown camera {camera_id!r}")


def load_settings(yaml_path: Path | None = None, **overrides: object) -> Settings:
    """Build settings, optionally from another YAML file and with explicit overrides."""
    token = _yaml_path.set(yaml_path)
    try:
        return Settings(**overrides)  # type: ignore[arg-type]
    finally:
        _yaml_path.reset(token)
