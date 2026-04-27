from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "service.toml"
DEFAULT_MODEL_REGISTRY_PATH = ROOT_DIR / "config" / "models.json"
ENV_PREFIX = "BERT_API_"
ENV_NAME_MAP = {
    "config_path": "CONFIG_FILE",
    "model_registry_path": "MODEL_REGISTRY_FILE",
    "service_name": "SERVICE_NAME",
    "environment": "ENVIRONMENT",
    "host": "HOST",
    "port": "PORT",
    "log_level": "LOG_LEVEL",
    "preload_mode": "PRELOAD_MODE",
    "max_batch_size": "MAX_BATCH_SIZE",
    "max_texts_per_request": "MAX_TEXTS_PER_REQUEST",
    "max_text_length": "MAX_TEXT_LENGTH",
    "cache_ttl_seconds": "CACHE_TTL_SECONDS",
    "rate_limit_per_minute": "RATE_LIMIT_PER_MINUTE",
}


@dataclass(slots=True)
class Settings:
    service_name: str = "nlp-inference-service"
    environment: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    preload_mode: str = "lazy"
    max_batch_size: int = 8
    max_texts_per_request: int = 8
    max_text_length: int = 4000
    cache_ttl_seconds: int = 300
    rate_limit_per_minute: int = 60
    config_path: str = str(DEFAULT_CONFIG_PATH)
    model_registry_path: str = str(DEFAULT_MODEL_REGISTRY_PATH)

    @classmethod
    def load(cls) -> "Settings":
        file_path = Path(
            os.getenv(f"{ENV_PREFIX}{ENV_NAME_MAP['config_path']}", DEFAULT_CONFIG_PATH)
        )
        file_values = _load_toml_config(file_path)
        merged = cls(**file_values, config_path=str(file_path))
        env_values = _load_env_overrides()

        for field_name, value in env_values.items():
            setattr(merged, field_name, value)

        merged.config_path = str(file_path)
        merged.model_registry_path = str(
            _normalize_path(Path(merged.model_registry_path))
        )
        return merged

    def loggable_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_toml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    with path.open("rb") as config_file:
        raw_config = tomllib.load(config_file)

    service_config = raw_config.get("service", {})
    runtime_config = raw_config.get("runtime", {})
    return {
        "service_name": service_config.get("name", Settings.service_name),
        "environment": service_config.get("environment", Settings.environment),
        "host": runtime_config.get("host", Settings.host),
        "port": runtime_config.get("port", Settings.port),
        "log_level": runtime_config.get("log_level", Settings.log_level),
        "preload_mode": runtime_config.get("preload_mode", Settings.preload_mode),
        "max_batch_size": runtime_config.get(
            "max_batch_size", Settings.max_batch_size
        ),
        "max_texts_per_request": runtime_config.get(
            "max_texts_per_request", Settings.max_texts_per_request
        ),
        "max_text_length": runtime_config.get(
            "max_text_length", Settings.max_text_length
        ),
        "model_registry_path": runtime_config.get(
            "model_registry_path", str(DEFAULT_MODEL_REGISTRY_PATH)
        ),
        "cache_ttl_seconds": runtime_config.get(
            "cache_ttl_seconds", Settings.cache_ttl_seconds
        ),
        "rate_limit_per_minute": runtime_config.get(
            "rate_limit_per_minute", Settings.rate_limit_per_minute
        ),
    }


def _load_env_overrides() -> dict[str, Any]:
    overrides: dict[str, Any] = {}

    for field_name, env_suffix in ENV_NAME_MAP.items():
        if field_name == "config_path":
            continue

        env_key = f"{ENV_PREFIX}{env_suffix}"
        raw_value = os.getenv(env_key)
        if raw_value is None:
            continue

        overrides[field_name] = _cast_setting(field_name, raw_value)

    return overrides


def _cast_setting(field_name: str, value: str) -> Any:
    integer_fields = {
        "port",
        "max_batch_size",
        "max_texts_per_request",
        "max_text_length",
        "cache_ttl_seconds",
        "rate_limit_per_minute",
    }
    if field_name in integer_fields:
        return int(value)
    return value


def _normalize_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return ROOT_DIR / path
