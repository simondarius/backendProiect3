from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from app.core.config import Settings
from app.models.registry import ModelRegistry, ModelRegistryEntry


class Predictor(Protocol):
    def predict(
        self,
        text: str,
        top_k: int | None = None,
        return_full_scores: bool = False,
    ) -> list[dict[str, float | str]]:
        """Run inference and return normalized label-score pairs."""


class PredictorFactory(Protocol):
    def create(self, entry: ModelRegistryEntry) -> Predictor:
        """Create a predictor for a registry entry."""


class HuggingFacePredictor:
    def __init__(self, entry: ModelRegistryEntry) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "torch and transformers are required for Hugging Face inference"
            ) from exc

        self._entry = entry
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(entry.hf_model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            entry.hf_model_name
        )
        self._model.eval()

    def predict(
        self,
        text: str,
        top_k: int | None = None,
        return_full_scores: bool = False,
    ) -> list[dict[str, float | str]]:
        encoded = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self._entry.max_sequence_length,
        )

        with self._torch.inference_mode():
            outputs = self._model(**encoded)
            probabilities = self._torch.softmax(outputs.logits, dim=1)[0]

        labels = self._entry.resolved_labels(self._model)
        if not labels:
            labels = tuple(str(index) for index in range(len(probabilities)))

        predictions = [
            {
                "label": labels[index],
                "score": float(probability.item()),
            }
            for index, probability in enumerate(probabilities)
        ]
        predictions.sort(key=lambda item: float(item["score"]), reverse=True)
        if return_full_scores:
            return predictions

        limit = top_k or self._entry.default_top_k
        return predictions[:limit]


class HuggingFacePredictorFactory:
    def create(self, entry: ModelRegistryEntry) -> HuggingFacePredictor:
        return HuggingFacePredictor(entry)


@dataclass
class ModelLoadRecord:
    predictor: Predictor
    load_count: int = 1
    prediction_count: int = 0
    loaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class ModelManager:
    def __init__(
        self,
        registry: ModelRegistry,
        settings: Settings,
        predictor_factory: PredictorFactory | None = None,
    ) -> None:
        self._registry = registry
        self._settings = settings
        self._predictor_factory = predictor_factory or HuggingFacePredictorFactory()
        self._records: dict[str, ModelLoadRecord] = {}
        self._locks = {
            entry.id: threading.Lock()
            for entry in self._registry.entries
        }
        self._registry_entries = {
            entry.id: entry
            for entry in self._registry.entries
        }
        self._key_to_id = self._build_key_index()

    def get_or_load(self, model_key: str) -> Predictor:
        model_id = self._resolve_model_id(model_key)
        record = self._records.get(model_id)
        if record is not None:
            return record.predictor

        with self._locks[model_id]:
            record = self._records.get(model_id)
            if record is not None:
                return record.predictor

            entry = self._registry_entries[model_id]
            predictor = self._predictor_factory.create(entry)
            self._records[model_id] = ModelLoadRecord(predictor=predictor)
            return predictor

    def predict(
        self,
        model_key: str,
        text: str,
        top_k: int | None = None,
        return_full_scores: bool = False,
    ) -> list[dict[str, float | str]]:
        model_id = self._resolve_model_id(model_key)
        predictor = self.get_or_load(model_id)
        record = self._records[model_id]
        record.prediction_count += 1
        return predictor.predict(
            text,
            top_k=top_k,
            return_full_scores=return_full_scores,
        )

    def preload_models(self) -> tuple[str, ...]:
        if self._settings.preload_mode == "lazy":
            return ()
        if self._settings.preload_mode != "eager":
            raise ValueError(
                f"Unsupported preload_mode '{self._settings.preload_mode}'"
            )

        preloaded: list[str] = []
        for entry in self._registry.entries:
            if not entry.preload:
                continue
            self.get_or_load(entry.id)
            preloaded.append(entry.id)
        return tuple(preloaded)

    def list_model_metadata(self) -> list[dict[str, Any]]:
        state = self.inspect_load_state()
        return [
            entry.to_dict() | state[entry.id]
            for entry in self._registry.entries
        ]

    def inspect_load_state(self) -> dict[str, dict[str, Any]]:
        load_state: dict[str, dict[str, Any]] = {}
        for entry in self._registry.entries:
            record = self._records.get(entry.id)
            load_state[entry.id] = {
                "loaded": record is not None,
                "load_count": record.load_count if record else 0,
                "prediction_count": record.prediction_count if record else 0,
                "loaded_at": record.loaded_at.isoformat() if record else None,
            }
        return load_state

    def _resolve_model_id(self, model_key: str) -> str:
        model_id = self._key_to_id.get(model_key)
        if model_id is None:
            raise KeyError(f"Unknown model key '{model_key}'")
        return model_id

    def get_entry(self, model_key: str) -> ModelRegistryEntry:
        model_id = self._resolve_model_id(model_key)
        return self._registry_entries[model_id]

    def _build_key_index(self) -> dict[str, str]:
        key_to_id: dict[str, str] = {}
        for entry in self._registry.entries:
            registry_keys = (entry.id, entry.hf_model_name, *entry.routing_aliases)
            for key in registry_keys:
                key_to_id[key] = entry.id
        return key_to_id
