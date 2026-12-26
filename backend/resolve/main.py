"""FastAPI application."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from resolve.checkpoint import close_checkpointer
from resolve.config import get_settings
from resolve.demo import demo_info
from resolve.hardening import install as install_hardening
from resolve.memory import reset_store
from resolve.observability import tracing_status
from resolve.routes.admin import router as admin_router
from resolve.routes.approvals import router as approvals_router
from resolve.routes.chat import router as chat_router
from resolve.routes.feedback import router as feedback_router
from resolve.routes.memory import router as memory_router


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    reset_store()
    await close_checkpointer()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Resolve API", version="0.1.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )
    install_hardening(app)

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "tracing": tracing_status()}

    @app.get("/api/demo")
    async def demo() -> dict[str, object]:
        """Customers to try in the public demo (empty unless DEMO_MODE is on)."""
        return demo_info()

    app.include_router(chat_router)
    app.include_router(approvals_router)
    app.include_router(memory_router)
    app.include_router(feedback_router)
    app.include_router(admin_router)

    return app


app = create_app()
