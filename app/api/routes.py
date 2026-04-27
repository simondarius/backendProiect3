from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.schemas import (
    InferRequest,
    InferenceResponse,
    PipelineRequest,
    PipelineResponse,
    RequestLimitError,
)
from app.services.inference import build_inference_response, build_pipeline_response
from app.services.runtime import RuntimeState


router = APIRouter()


def _runtime(request: Request) -> RuntimeState:
    return request.app.state.runtime


@router.get("/", tags=["service"])
async def root(request: Request) -> dict[str, object]:
    runtime = _runtime(request)
    return {
        "service": runtime.settings.service_name,
        "environment": runtime.settings.environment,
        "status": "ready" if runtime.ready else "starting",
        "health_endpoint": "/health",
        "ready_endpoint": "/ready",
        "models_endpoint": "/models",
        "model_load_state_endpoint": "/models/load-state",
        "inference_endpoint": runtime.unified_endpoint,
        "supported_models": list(runtime.registry.hf_model_names()),
    }


@router.get("/health", tags=["health"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", tags=["health"])
async def ready(request: Request) -> JSONResponse:
    runtime = _runtime(request)
    status_code = 200 if runtime.ready else 503
    body = {
        "status": "ready" if runtime.ready else "starting",
        "preload_mode": runtime.settings.preload_mode,
        "max_batch_size": runtime.settings.max_batch_size,
    }
    return JSONResponse(status_code=status_code, content=body)


@router.get("/models", tags=["models"])
async def models(request: Request) -> dict[str, object]:
    runtime = _runtime(request)
    return {
        "models": runtime.model_manager.list_model_metadata(),
        "count": len(runtime.registry.entries),
    }


@router.get("/models/load-state", tags=["models"])
async def model_load_state(request: Request) -> dict[str, object]:
    runtime = _runtime(request)
    return {
        "models": runtime.model_manager.inspect_load_state(),
        "count": len(runtime.registry.entries),
    }


@router.post("/v1/inference", response_model=InferenceResponse, tags=["inference"])
async def inference(request: Request, payload: InferRequest) -> InferenceResponse:
    runtime = _runtime(request)
    try:
        payload.enforce_limits(runtime.settings)
        return build_inference_response(payload, runtime.model_manager)
    except RequestLimitError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/v1/pipeline", response_model=PipelineResponse, tags=["inference"])
async def pipeline(request: Request, payload: PipelineRequest) -> PipelineResponse:
    runtime = _runtime(request)
    try:
        payload.enforce_limits(runtime.settings)
        return build_pipeline_response(payload, runtime.model_manager)
    except RequestLimitError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
