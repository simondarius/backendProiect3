from __future__ import annotations

import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.main import create_app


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
            {"label": "positive", "score": 0.9},
            {"label": "negative", "score": 0.1},
        ]
        if return_full_scores:
            return results
        return results[: top_k or 2]


class FakePredictorFactory:
    def __init__(self) -> None:
        self.create_calls = 0

    def create(self, entry):  # type: ignore[no-untyped-def]
        self.create_calls += 1
        return FakePredictor(instance_id=self.create_calls)


class AppTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.original_env = os.environ.copy()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self.original_env)

    def test_health_endpoint_returns_200(self) -> None:
        with TestClient(create_app()) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_ready_endpoint_reflects_env_overrides(self) -> None:
        os.environ["BERT_API_PRELOAD_MODE"] = "eager"
        os.environ["BERT_API_MAX_BATCH_SIZE"] = "16"

        with TestClient(create_app(predictor_factory=FakePredictorFactory())) as client:
            response = client.get("/ready")
            runtime = client.app.state.runtime

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["preload_mode"], "eager")
        self.assertEqual(response.json()["max_batch_size"], 16)
        self.assertEqual(runtime.settings.preload_mode, "eager")
        self.assertEqual(runtime.settings.max_batch_size, 16)

    def test_models_endpoint_is_generated_from_registry(self) -> None:
        with TestClient(create_app()) as client:
            response = client.get("/models")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["count"], 4)
        self.assertEqual(body["models"][0]["id"], "toxicity")
        self.assertEqual(
            body["models"][0]["hf_model_name"],
            "unitary/toxic-bert",
        )
        self.assertFalse(body["models"][0]["loaded"])

    def test_new_dummy_registry_entry_requires_no_routing_changes(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(
                {
                    "models": [
                        {
                            "id": "dummy-sentiment",
                            "hf_model_name": "example/dummy-model",
                            "task_type": "sentiment",
                            "labels_source": "config",
                            "labels": ["negative", "positive"],
                            "default_top_k": 2,
                            "supported_languages": ["en"],
                            "routing_aliases": ["dummy", "dummy_bert"],
                            "preload": False,
                            "device_preference": "cpu",
                            "max_sequence_length": 128,
                            "auto_routing_enabled": True,
                        }
                    ]
                },
                handle,
            )
            dummy_registry_path = handle.name

        os.environ["BERT_API_MODEL_REGISTRY_FILE"] = dummy_registry_path

        try:
            with TestClient(create_app()) as client:
                response = client.get("/models")
        finally:
            os.unlink(dummy_registry_path)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)
        self.assertEqual(response.json()["models"][0]["id"], "dummy-sentiment")
        self.assertEqual(
            response.json()["models"][0]["routing_aliases"],
            ["dummy", "dummy_bert"],
        )

    def test_app_lazy_mode_loads_on_first_prediction_and_reuses_instance(self) -> None:
        os.environ["BERT_API_PRELOAD_MODE"] = "lazy"
        factory = FakePredictorFactory()

        with TestClient(create_app(predictor_factory=factory)) as client:
            before = client.get("/models/load-state").json()
            first_prediction = client.app.state.runtime.model_manager.predict(
                "toxicity",
                "first request",
            )
            after_first = client.get("/models/load-state").json()
            second_prediction = client.app.state.runtime.model_manager.predict(
                "toxicity",
                "second request",
            )
            after_second = client.get("/models/load-state").json()

        self.assertEqual(before["models"]["toxicity"]["loaded"], False)
        self.assertEqual(after_first["models"]["toxicity"]["loaded"], True)
        self.assertEqual(after_first["models"]["toxicity"]["load_count"], 1)
        self.assertEqual(after_second["models"]["toxicity"]["load_count"], 1)
        self.assertEqual(after_second["models"]["toxicity"]["prediction_count"], 2)
        self.assertEqual(factory.create_calls, 1)
        self.assertEqual(first_prediction, second_prediction)

    def test_inference_endpoint_supports_single_text(self) -> None:
        factory = FakePredictorFactory()

        with TestClient(create_app(predictor_factory=factory)) as client:
            response = client.post(
                "/v1/inference",
                json={
                    "text": "market outlook improved",
                    "models": ["financial"],
                    "top_k": 1,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["request_type"], "inference")
        self.assertEqual(body["input_count"], 1)
        self.assertEqual(body["results"][0]["input_index"], 0)
        self.assertEqual(body["results"][0]["models"][0]["model_key"], "financial")
        self.assertEqual(len(body["results"][0]["models"][0]["results"]), 1)

    def test_inference_endpoint_supports_multiple_texts(self) -> None:
        factory = FakePredictorFactory()

        with TestClient(create_app(predictor_factory=factory)) as client:
            response = client.post(
                "/v1/inference",
                json={
                    "texts": ["first input", "second input"],
                    "models": ["toxicity", "emotion"],
                    "return_full_scores": True,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["input_count"], 2)
        self.assertEqual(body["model_count"], 2)
        self.assertEqual(body["results"][1]["input_index"], 1)
        self.assertEqual(len(body["results"][0]["models"]), 2)
        self.assertEqual(body["results"][0]["models"][0]["top_k"], None)
        self.assertEqual(
            body["results"][0]["models"][0]["results"][0]["label"],
            "positive",
        )
