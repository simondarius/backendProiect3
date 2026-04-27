from __future__ import annotations

from app.api.schemas import (
    InferRequest,
    InferenceResponse,
    InputInferenceResult,
    ModelResult,
    PipelineInputResult,
    PipelineRequest,
    PipelineResponse,
    PipelineStepResult,
    ScoreResult,
)
from app.services.model_manager import ModelManager


def build_inference_response(
    request: InferRequest, manager: ModelManager
) -> InferenceResponse:
    results: list[InputInferenceResult] = []

    for input_index, text in enumerate(request.normalized_inputs):
        model_results: list[ModelResult] = []
        for requested_model_key in request.models:
            entry = manager.get_entry(requested_model_key)
            predictions = manager.predict(
                requested_model_key,
                text,
                top_k=request.resolved_top_k(entry.default_top_k),
                return_full_scores=request.return_full_scores,
            )
            score_results = [
                ScoreResult(label=str(item["label"]), score=float(item["score"]))
                for item in predictions
            ]
            model_results.append(
                ModelResult(
                    model_key=entry.id,
                    requested_model_key=requested_model_key,
                    hf_model_name=entry.hf_model_name,
                    task_type=entry.task_type,
                    input_index=input_index,
                    labels=[result.label for result in score_results],
                    top_k=None if request.return_full_scores else len(score_results),
                    results=score_results,
                )
            )

        results.append(
            InputInferenceResult(
                input_index=input_index,
                text=text,
                models=model_results,
            )
        )

    return InferenceResponse(
        input_count=len(request.normalized_inputs),
        model_count=len(request.models),
        results=results,
    )


def build_pipeline_response(
    request: PipelineRequest, manager: ModelManager
) -> PipelineResponse:
    results: list[PipelineInputResult] = []

    for input_index, text in enumerate(request.normalized_inputs):
        step_results: list[PipelineStepResult] = []
        for step_index, requested_model_key in enumerate(request.steps):
            entry = manager.get_entry(requested_model_key)
            predictions = manager.predict(
                requested_model_key,
                text,
                top_k=request.resolved_top_k(entry.default_top_k),
                return_full_scores=request.return_full_scores,
            )
            score_results = [
                ScoreResult(label=str(item["label"]), score=float(item["score"]))
                for item in predictions
            ]
            step_results.append(
                PipelineStepResult(
                    step_index=step_index,
                    model_key=entry.id,
                    requested_model_key=requested_model_key,
                    hf_model_name=entry.hf_model_name,
                    task_type=entry.task_type,
                    input_index=input_index,
                    labels=[result.label for result in score_results],
                    top_k=None if request.return_full_scores else len(score_results),
                    results=score_results,
                )
            )

        results.append(
            PipelineInputResult(
                input_index=input_index,
                text=text,
                steps=step_results,
            )
        )

    return PipelineResponse(
        input_count=len(request.normalized_inputs),
        step_count=len(request.steps),
        results=results,
    )
