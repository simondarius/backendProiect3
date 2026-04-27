from __future__ import annotations

import uvicorn

from app.main import app
from app.core.config import Settings


if __name__ == "__main__":
    settings = Settings.load()
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )
