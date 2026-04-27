from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ALLOWED_LABEL_SOURCES = {"config", "model_config"}


class RegistryValidationError(ValueError):
    """Raised when the model registry config is malformed."""


@dataclass(frozen=True, slots=True)
class ModelRegistryEntry:
    id: str
    hf_model_name: str
    task_type: str
    labels_source: str
    default_top_k: int
    supported_languages: tuple[str, ...]
    routing_aliases: tuple[str, ...]
    preload: bool
    device_preference: str
    max_sequence_length: int | None
    auto_routing_enabled: bool
    labels: tuple[str, ...] = ()

    def resolved_labels(self, model_instance: Any | None = None) -> tuple[str, ...]:
        if self.labels:
            return self.labels

        if self.labels_source != "model_config" or model_instance is None:
            return ()

        model_config = getattr(model_instance, "config", model_instance)
        id2label = getattr(model_config, "id2label", None)
        if not isinstance(id2label, dict):
            return ()

        return tuple(
            label for _, label in sorted(id2label.items(), key=lambda item: int(item[0]))
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "hf_model_name": self.hf_model_name,
            "task_type": self.task_type,
            "labels_source": self.labels_source,
            "labels": list(self.labels),
            "default_top_k": self.default_top_k,
            "supported_languages": list(self.supported_languages),
            "routing_aliases": list(self.routing_aliases),
            "preload": self.preload,
            "device_preference": self.device_preference,
            "max_sequence_length": self.max_sequence_length,
            "auto_routing_enabled": self.auto_routing_enabled,
        }


@dataclass(frozen=True, slots=True)
class ModelRegistry:
    entries: tuple[ModelRegistryEntry, ...]

    def ids(self) -> tuple[str, ...]:
        return tuple(entry.id for entry in self.entries)

    def hf_model_names(self) -> tuple[str, ...]:
        return tuple(entry.hf_model_name for entry in self.entries)

    def to_response(self) -> list[dict[str, Any]]:
        return [entry.to_dict() for entry in self.entries]


def load_model_registry(path: str | Path) -> ModelRegistry:
    registry_path = Path(path)
    if not registry_path.exists():
        raise RegistryValidationError(f"Registry file does not exist: {registry_path}")

    with registry_path.open("r", encoding="utf-8") as registry_file:
        raw_registry = json.load(registry_file)

    raw_models = raw_registry.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise RegistryValidationError("Registry must define a non-empty 'models' list")

    seen_ids: set[str] = set()
    seen_aliases: set[str] = set()
    entries: list[ModelRegistryEntry] = []

    for index, raw_model in enumerate(raw_models):
        entry = _parse_entry(raw_model, index=index)
        if entry.id in seen_ids:
            raise RegistryValidationError(f"Duplicate model id: {entry.id}")

        duplicate_aliases = seen_aliases.intersection(entry.routing_aliases)
        if duplicate_aliases:
            duplicates = ", ".join(sorted(duplicate_aliases))
            raise RegistryValidationError(f"Duplicate routing aliases: {duplicates}")

        seen_ids.add(entry.id)
        seen_aliases.update(entry.routing_aliases)
        entries.append(entry)

    return ModelRegistry(entries=tuple(entries))


def _parse_entry(raw_model: Any, *, index: int) -> ModelRegistryEntry:
    if not isinstance(raw_model, dict):
        raise RegistryValidationError(f"Model entry at index {index} must be an object")

    required_string_fields = ("id", "hf_model_name", "task_type", "labels_source")
    parsed_fields: dict[str, Any] = {}

    for field_name in required_string_fields:
        parsed_fields[field_name] = _require_string(raw_model, field_name, index=index)

    labels_source = parsed_fields["labels_source"]
    if labels_source not in ALLOWED_LABEL_SOURCES:
        raise RegistryValidationError(
            f"Model '{parsed_fields['id']}' has invalid labels_source '{labels_source}'"
        )

    labels = _optional_string_list(raw_model, "labels", index=index)
    if labels_source == "config" and not labels:
        raise RegistryValidationError(
            f"Model '{parsed_fields['id']}' must define labels when labels_source='config'"
        )

    default_top_k = _require_int(raw_model, "default_top_k", index=index, minimum=1)
    supported_languages = _optional_string_list(
        raw_model, "supported_languages", index=index
    )
    routing_aliases = _optional_string_list(raw_model, "routing_aliases", index=index)
    preload = _optional_bool(raw_model, "preload", default=False, index=index)
    device_preference = _optional_string(
        raw_model, "device_preference", default="auto", index=index
    )
    max_sequence_length = _optional_int(
        raw_model, "max_sequence_length", default=None, index=index, minimum=1
    )
    auto_routing_enabled = _optional_bool(
        raw_model, "auto_routing_enabled", default=True, index=index
    )

    return ModelRegistryEntry(
        id=parsed_fields["id"],
        hf_model_name=parsed_fields["hf_model_name"],
        task_type=parsed_fields["task_type"],
        labels_source=labels_source,
        labels=tuple(labels),
        default_top_k=default_top_k,
        supported_languages=tuple(supported_languages),
        routing_aliases=tuple(routing_aliases),
        preload=preload,
        device_preference=device_preference,
        max_sequence_length=max_sequence_length,
        auto_routing_enabled=auto_routing_enabled,
    )


def _require_string(raw_model: dict[str, Any], field_name: str, *, index: int) -> str:
    value = raw_model.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise RegistryValidationError(
            f"Model entry at index {index} must define non-empty string '{field_name}'"
        )
    return value


def _optional_string(
    raw_model: dict[str, Any], field_name: str, *, default: str, index: int
) -> str:
    value = raw_model.get(field_name, default)
    if not isinstance(value, str) or not value.strip():
        raise RegistryValidationError(
            f"Model entry at index {index} must define string '{field_name}'"
        )
    return value


def _optional_string_list(
    raw_model: dict[str, Any], field_name: str, *, index: int
) -> list[str]:
    value = raw_model.get(field_name, [])
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise RegistryValidationError(
            f"Model entry at index {index} must define list[str] '{field_name}'"
        )
    return value


def _require_int(
    raw_model: dict[str, Any], field_name: str, *, index: int, minimum: int
) -> int:
    value = raw_model.get(field_name)
    if not isinstance(value, int) or value < minimum:
        raise RegistryValidationError(
            f"Model entry at index {index} must define integer '{field_name}' >= {minimum}"
        )
    return value


def _optional_int(
    raw_model: dict[str, Any],
    field_name: str,
    *,
    default: int | None,
    index: int,
    minimum: int,
) -> int | None:
    value = raw_model.get(field_name, default)
    if value is None:
        return None
    if not isinstance(value, int) or value < minimum:
        raise RegistryValidationError(
            f"Model entry at index {index} must define integer '{field_name}' >= {minimum}"
        )
    return value


def _optional_bool(
    raw_model: dict[str, Any], field_name: str, *, default: bool, index: int
) -> bool:
    value = raw_model.get(field_name, default)
    if not isinstance(value, bool):
        raise RegistryValidationError(
            f"Model entry at index {index} must define boolean '{field_name}'"
        )
    return value
