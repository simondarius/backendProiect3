from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.config import Settings


class RequestLimitError(ValueError):
    """Raised when normalized request inputs exceed configured limits."""


class TextInputMixin(BaseModel):
    text: str | None = None
    texts: list[str] | None = None

    @model_validator(mode="after")
    def validate_input_payload(self) -> "TextInputMixin":
        provided_text = self.text is not None
        provided_texts = self.texts is not None

        if provided_text == provided_texts:
            raise ValueError("Provide exactly one of 'text' or 'texts'")

        normalized_inputs = self.normalized_inputs
        if not normalized_inputs:
            raise ValueError("At least one input text is required")
        return self

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Input text must not be empty")
        return value

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("Input texts must not be empty")
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Input texts must not contain empty strings")
        return value

    @property
    def normalized_inputs(self) -> list[str]:
        if self.text is not None:
            return [self.text]
        return list(self.texts or [])

    def enforce_limits(self, settings: Settings) -> None:
        if len(self.normalized_inputs) > settings.max_texts_per_request:
            raise RequestLimitError(
                f"Request exceeds max_texts_per_request={settings.max_texts_per_request}"
            )

        oversized = [
            index
            for index, text in enumerate(self.normalized_inputs)
            if len(text) > settings.max_text_length
        ]
        if oversized:
            raise RequestLimitError(
                f"Input text at index {oversized[0]} exceeds max_text_length={settings.max_text_length}"
            )


class InferRequest(TextInputMixin):
    models: list[str] = Field(min_length=1)
    top_k: int | None = Field(default=None, gt=0)
    return_full_scores: bool = False
    language_routing: bool = False

    @field_validator("models")
    @classmethod
    def validate_models(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("At least one model is required")
        for item in value:
            if not item.strip():
                raise ValueError("Model keys must not be empty")
        return value

    def resolved_top_k(self, default_top_k: int) -> int | None:
        if self.return_full_scores:
            return None
        return self.top_k or default_top_k


class PipelineRequest(TextInputMixin):
    steps: list[str] = Field(min_length=1)
    top_k: int | None = Field(default=None, gt=0)
    return_full_scores: bool = False
    language_routing: bool = False

    @field_validator("steps")
    @classmethod
    def validate_steps(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("At least one pipeline step is required")
        for item in value:
            if not item.strip():
                raise ValueError("Pipeline step keys must not be empty")
        return value

    def resolved_top_k(self, default_top_k: int) -> int | None:
        if self.return_full_scores:
            return None
        return self.top_k or default_top_k


class ScoreResult(BaseModel):
    label: str
    score: float


class ModelResult(BaseModel):
    model_key: str
    requested_model_key: str
    hf_model_name: str
    task_type: str
    input_index: int
    labels: list[str]
    top_k: int | None = None
    results: list[ScoreResult]


class PipelineStepResult(BaseModel):
    step_index: int
    model_key: str
    requested_model_key: str
    hf_model_name: str
    task_type: str
    input_index: int
    labels: list[str]
    top_k: int | None = None
    results: list[ScoreResult]


class InputInferenceResult(BaseModel):
    input_index: int
    text: str
    models: list[ModelResult]


class PipelineInputResult(BaseModel):
    input_index: int
    text: str
    steps: list[PipelineStepResult]


class InferenceResponse(BaseModel):
    request_type: Literal["inference"] = "inference"
    input_count: int
    model_count: int
    results: list[InputInferenceResult]


class PipelineResponse(BaseModel):
    request_type: Literal["pipeline"] = "pipeline"
    input_count: int
    step_count: int
    results: list[PipelineInputResult]
