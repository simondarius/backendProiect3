from __future__ import annotations

import unittest

from pydantic import ValidationError

from app.api.schemas import (
    InferRequest,
    InferenceResponse,
    ModelResult,
    PipelineRequest,
    RequestLimitError,
    ScoreResult,
)
from app.core.config import Settings


class SchemaTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings.load()
        self.settings.max_texts_per_request = 2
        self.settings.max_text_length = 10

    def test_single_text_normalizes_to_list(self) -> None:
        request = InferRequest(text="hello", models=["toxicity"])

        self.assertEqual(request.normalized_inputs, ["hello"])

    def test_text_list_normalizes_to_list(self) -> None:
        request = InferRequest(texts=["hello", "world"], models=["toxicity"])

        self.assertEqual(request.normalized_inputs, ["hello", "world"])

    def test_invalid_payload_rejects_text_and_texts_together(self) -> None:
        with self.assertRaises(ValidationError):
            InferRequest(
                text="hello",
                texts=["world"],
                models=["toxicity"],
            )

    def test_empty_string_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            InferRequest(text="   ", models=["toxicity"])

    def test_oversized_batch_is_rejected(self) -> None:
        request = InferRequest(texts=["one", "two", "three"], models=["toxicity"])

        with self.assertRaises(RequestLimitError):
            request.enforce_limits(self.settings)

    def test_oversized_text_is_rejected(self) -> None:
        request = InferRequest(text="abcdefghijk", models=["toxicity"])

        with self.assertRaises(RequestLimitError):
            request.enforce_limits(self.settings)

    def test_pipeline_request_accepts_shared_inputs(self) -> None:
        request = PipelineRequest(texts=["hello"], steps=["toxicity", "emotion"])

        self.assertEqual(request.normalized_inputs, ["hello"])
        self.assertEqual(request.steps, ["toxicity", "emotion"])

    def test_response_serialization_is_deterministic(self) -> None:
        response = InferenceResponse(
            input_count=1,
            model_count=1,
            results=[
                {
                    "input_index": 0,
                    "text": "hello",
                    "models": [
                        ModelResult(
                            model_key="toxicity",
                            requested_model_key="toxicity",
                            hf_model_name="unitary/toxic-bert",
                            task_type="toxicity",
                            input_index=0,
                            labels=["positive"],
                            top_k=1,
                            results=[ScoreResult(label="positive", score=0.9)],
                        )
                    ],
                }
            ],
        )

        self.assertEqual(
            response.model_dump(),
            {
                "request_type": "inference",
                "input_count": 1,
                "model_count": 1,
                "results": [
                    {
                        "input_index": 0,
                        "text": "hello",
                        "models": [
                            {
                                "model_key": "toxicity",
                                "requested_model_key": "toxicity",
                                "hf_model_name": "unitary/toxic-bert",
                                "task_type": "toxicity",
                                "input_index": 0,
                                "labels": ["positive"],
                                "top_k": 1,
                                "results": [
                                    {
                                        "label": "positive",
                                        "score": 0.9,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        )
