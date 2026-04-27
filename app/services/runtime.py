from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from app.core.config import Settings
from app.models.registry import ModelRegistry
from app.services.model_manager import ModelManager


@dataclass(slots=True)
class RuntimeState:
    settings: Settings
    registry: ModelRegistry
    model_manager: ModelManager
    ready: bool = False
    startup_completed_at: datetime | None = None
    shutdown_completed_at: datetime | None = None
    unified_endpoint: str = "/v1/inference"

    def mark_ready(self) -> None:
        self.ready = True
        self.startup_completed_at = datetime.now(timezone.utc)

    def mark_stopped(self) -> None:
        self.ready = False
        self.shutdown_completed_at = datetime.now(timezone.utc)
