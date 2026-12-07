"""FastAPI application factory. Run with: uvicorn app.main:app --port 8001"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import bookings, chat, documents, health
from app.container import Container, build_container
from app.core.config import get_settings


def create_app(container: Container | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container or build_container(get_settings())
        yield
        app.state.container.engine.dispose()

    app = FastAPI(
        title="Palm Mind RAG backend",
        description="Document ingestion and conversational RAG with interview booking.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    for router in (documents.router, chat.router, bookings.router):
        app.include_router(router, prefix="/api/v1")
    return app


app = create_app()
