from __future__ import annotations

import json
import os
import tempfile
import unittest

from app.models.registry import RegistryValidationError, load_model_registry


class DummyConfig:
    id2label = {0: "sadness", 1: "joy"}


class DummyModel:
    config = DummyConfig()


class RegistryLoaderTestCase(unittest.TestCase):
    def test_registry_parses_current_models(self) -> None:
        registry = load_model_registry("config/models.json")

        self.assertEqual(len(registry.entries), 4)
        self.assertEqual(registry.entries[0].id, "toxicity")
        self.assertEqual(
            registry.entries[0].resolved_labels(),
            (
                "toxic",
                "obscene",
                "insult",
                "identity_hate",
                "threat",
                "severe_toxic",
            ),
        )

    def test_registry_falls_back_to_model_config_labels(self) -> None:
        registry = load_model_registry("config/models.json")
        emotion_entry = next(
            entry for entry in registry.entries if entry.id == "emotion"
        )

        self.assertEqual(
            emotion_entry.resolved_labels(DummyModel()),
            ("sadness", "joy"),
        )

    def test_registry_rejects_malformed_entries(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(
                {
                    "models": [
                        {
                            "id": "bad-model",
                            "hf_model_name": "example/bad-model",
                            "task_type": "classification",
                            "labels_source": "config",
                            "default_top_k": 0,
                        }
                    ]
                },
                handle,
            )
            invalid_path = handle.name

        try:
            with self.assertRaises(RegistryValidationError):
                load_model_registry(invalid_path)
        finally:
            os.unlink(invalid_path)
