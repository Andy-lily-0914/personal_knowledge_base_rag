from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import documents, query
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.database import init_db


settings = get_settings()
configure_logging(settings.log_level)


@asynccontextmanager
async def lifespan(_: FastAPI):
    import logging

    logger = logging.getLogger("app.lifecycle")
    logger.info("[startup] ensuring data directories")
    settings.ensure_dirs()
    logger.info("[startup] initializing database")
    init_db()
    logger.info("[startup] application ready")
    yield
    logger.info("[shutdown] application stopping")


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router, prefix=settings.api_prefix)
app.include_router(query.router, prefix=settings.api_prefix)


@app.get(f"{settings.api_prefix}/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
