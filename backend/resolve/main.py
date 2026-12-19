"""FastAPI application."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from resolve.config import get_settings
from resolve.observability import tracing_status


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Resolve API", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "tracing": tracing_status()}

    return app


app = create_app()
