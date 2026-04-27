from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import Settings
from app.core.logging import configure_logging
from app.models.registry import load_model_registry
from app.services.model_manager import ModelManager, PredictorFactory
from app.services.runtime import RuntimeState


LOGGER = logging.getLogger("app.lifecycle")


def build_lifespan(
    predictor_factory: PredictorFactory | None = None,
):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = Settings.load()
        configure_logging(settings.log_level)
        registry = load_model_registry(settings.model_registry_path)
        model_manager = ModelManager(
            registry=registry,
            settings=settings,
            predictor_factory=predictor_factory,
        )
        preloaded_models = model_manager.preload_models()
        runtime = RuntimeState(
            settings=settings,
            registry=registry,
            model_manager=model_manager,
        )
        runtime.mark_ready()

        app.state.settings = settings
        app.state.runtime = runtime
        LOGGER.info(
            "Service starting with settings=%s model_count=%s preloaded_models=%s",
            settings.loggable_dict(),
            len(registry.entries),
            list(preloaded_models),
        )

        yield

        runtime.mark_stopped()
        LOGGER.info("Service shutdown completed")

    return lifespan


def create_app(
    predictor_factory: PredictorFactory | None = None,
) -> FastAPI:
    app = FastAPI(
        title="NLP Inference Service",
        version="0.1.0",
        lifespan=build_lifespan(predictor_factory=predictor_factory),
    )
    app.include_router(router)
    return app


app = create_app()
