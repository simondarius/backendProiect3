from __future__ import annotations

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from app.core.config import Settings
from app.models.registry import load_model_registry
from app.services.model_manager import ModelManager


class FakePredictor:
    def __init__(self, instance_id: int) -> None:
        self.instance_id = instance_id

    def predict(
        self,
        text: str,
        top_k: int | None = None,
        return_full_scores: bool = False,
    ) -> list[dict[str, float | str]]:
        results = [
            {"label": "positive", "score": 0.75},
            {"label": "negative", "score": 0.25},
        ]
        if return_full_scores:
            return results
        return results[: top_k or 2]


class FakePredictorFactory:
    def __init__(self, sleep_seconds: float = 0.0) -> None:
        self.sleep_seconds = sleep_seconds
        self.create_calls = 0
        self._lock = threading.Lock()

    def create(self, entry):  # type: ignore[no-untyped-def]
        with self._lock:
            self.create_calls += 1
            instance_id = self.create_calls
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)
        return FakePredictor(instance_id=instance_id)


class ModelManagerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = load_model_registry("config/models.json")
        self.settings = Settings.load()

    def test_repeated_get_or_load_returns_same_instance(self) -> None:
        factory = FakePredictorFactory()
        manager = ModelManager(
            registry=self.registry,
            settings=self.settings,
            predictor_factory=factory,
        )

        first = manager.get_or_load("toxicity")
        second = manager.get_or_load("toxicity")

        self.assertIs(first, second)
        self.assertEqual(factory.create_calls, 1)

    def test_parallel_first_load_only_initializes_once(self) -> None:
        factory = FakePredictorFactory(sleep_seconds=0.05)
        manager = ModelManager(
            registry=self.registry,
            settings=self.settings,
            predictor_factory=factory,
        )

        with ThreadPoolExecutor(max_workers=8) as executor:
            predictors = list(executor.map(lambda _: manager.get_or_load("emotion"), range(8)))

        self.assertEqual(factory.create_calls, 1)
        self.assertTrue(all(predictor is predictors[0] for predictor in predictors))

    def test_preload_models_respects_eager_mode_and_registry_flags(self) -> None:
        factory = FakePredictorFactory()
        settings = Settings.load()
        settings.preload_mode = "eager"
        manager = ModelManager(
            registry=self.registry,
            settings=settings,
            predictor_factory=factory,
        )

        preloaded = manager.preload_models()

        self.assertEqual(preloaded, ("toxicity", "emotion", "stars"))
        self.assertEqual(factory.create_calls, 3)
