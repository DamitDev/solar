"""Solar Control - Stateless multi-replica coordinator with Socket.IO."""

import logging
import os
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import socketio
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from app.auth import auth_middleware
from app.config import settings
from app.routes.cursor import router as cursor_router
from app.routes.frontend import create_frontend_router
from app.routes.management import router as management_router
from app.routes.openai import router as openai_router
from app.socketio_app import sio


def _get_version() -> str:
    try:
        return version("solar-control")
    except PackageNotFoundError:
        return "0.0.0-dev"


__version__ = _get_version()

log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, log_level, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logging.getLogger("uvicorn").setLevel(getattr(logging, log_level, logging.INFO))
logging.getLogger("uvicorn.error").setLevel(getattr(logging, log_level, logging.INFO))
logging.getLogger("uvicorn.access").setLevel(getattr(logging, log_level, logging.INFO))


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.database import close_db, init_db
    from app.database.logs import gateway_logger
    from app.database.pool_metrics import install_pool_metrics
    from app.gateway import gateway
    from app.redis_state import close_redis, init_redis

    logger.info("Starting Solar Control v%s ...", __version__)

    # Fail fast on liveness settings that cannot work together: the failure mode
    # is silent (live requests reaped between beats, a ceiling that never
    # applies, or a non-positive instance-state window that blanks the view and
    # spins the client's aging clock) and only shows up as the routing view
    # misbehaving.
    liveness_error = settings.liveness_invariant_error()
    if liveness_error:
        raise RuntimeError(liveness_error)

    engine = await init_db(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
    )
    install_pool_metrics(engine)
    logger.info("PostgreSQL connected (pool_size=%d)", settings.db_pool_size)

    # Initialize Redis
    await init_redis(settings.redis_url, socket_timeout=settings.redis_socket_timeout_s)
    logger.info("Redis connected")

    # Start gateway logger (buffered writes)
    await gateway_logger.start()

    # Start gateway background tasks (registry refresh + health probes)
    await gateway.start_background_tasks()

    # Start reconciliation engine (S-041)
    from app.services.reconciliation import reconciler

    await reconciler.start()
    logger.info("Reconciliation engine started")

    # Start instance-state sampler (status page history)
    from app.services.state_sampler import state_sampler

    await state_sampler.start()
    logger.info("State sampler started")

    # Start state-history retention cleanup (daily)
    from app.services.state_retention import state_history_retention

    await state_history_retention.start()
    logger.info("State history retention started")

    # Start status-page daily rollup materializer (closed UTC days)
    from app.services.status_rollup import status_rollup

    await status_rollup.start()
    logger.info("Status daily rollup started")

    # Periodic authoritative routing snapshot: one replica per interval
    # re-broadcasts it so connected WebUI clients reconcile instead of drifting.
    from app.socketio_app.webui_handlers import start_snapshot_broadcaster

    await start_snapshot_broadcaster()

    logger.info("Solar Control started successfully")

    yield

    logger.info("Shutting down Solar Control...")

    try:
        await gateway.stop_background_tasks()
    finally:
        await gateway.close()

    # Release the probe/poll DNS executors and their worker threads; atexit
    # only runs at process exit, after the lifespan teardown.
    try:
        from app.services.host_resolver import shutdown_host_resolver

        shutdown_host_resolver()
    except Exception as e:  # noqa: BLE001
        logger.error("Error shutting down host resolver: %s", e)

    try:
        from app.services.uploads import close_oci_client

        await close_oci_client()
    except Exception as e:  # noqa: BLE001
        logger.error("Error closing OCI push client: %s", e)

    try:
        await gateway_logger.stop()
    except Exception as e:  # noqa: BLE001
        logger.error("Error stopping gateway logger: %s", e)

    try:
        from app.cursor_proxy.service import close_session as close_cursor_session

        await close_cursor_session()
    except Exception as e:  # noqa: BLE001
        logger.error("Error closing cursor proxy session: %s", e)

    try:
        await reconciler.stop()
    except Exception as e:  # noqa: BLE001
        logger.error("Error stopping reconciler: %s", e)

    try:
        await state_sampler.stop()
    except Exception as e:  # noqa: BLE001
        logger.error("Error stopping state sampler: %s", e)

    try:
        from app.socketio_app.webui_handlers import stop_snapshot_broadcaster

        await stop_snapshot_broadcaster()
    except Exception as e:  # noqa: BLE001
        logger.error("Error stopping routing snapshot broadcaster: %s", e)

    try:
        await state_history_retention.stop()
    except Exception as e:  # noqa: BLE001
        logger.error("Error stopping state history retention: %s", e)

    try:
        await status_rollup.stop()
    except Exception as e:  # noqa: BLE001
        logger.error("Error stopping status daily rollup: %s", e)

    try:
        from app.services.status_summary import status_summary_service

        await status_summary_service.stop()
    except Exception as e:  # noqa: BLE001
        logger.error("Error stopping status summary refresh: %s", e)

    await close_redis()
    await close_db()
    logger.info("Solar Control shut down")


# FastAPI app (handles REST routes)
app = FastAPI(
    title="Solar Control",
    description="Stateless coordinator for solar-host instances with multi-tenant OpenAI-compatible API gateway.",
    version=__version__,
    lifespan=lifespan,
    swagger_ui_parameters={"persistAuthorization": True},
)

# CORS: intentionally open to any origin. No allow-list or env knob is
# needed — cross-origin browser access (e.g. the dev-mode status SPA) is
# always permitted. Do not tighten this without a new decision.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Authentication middleware
app.middleware("http")(auth_middleware)


@app.exception_handler(HTTPException)
async def _model_not_found_handler(request: Request, exc: HTTPException):
    """Render OpenAI-shaped errors as ``{"error": {...}}`` on ``/v1/*``.

    FastAPI's default handler wraps ``HTTPException.detail`` in
    ``{"detail": ...}``. Gateway errors carry an OpenAI error body (e.g.
    ``model_not_found``), so OpenAI-compatible clients need the standard
    ``error.code`` shape instead. Scoped to the gateway prefix: management
    routes keep the ``{"detail": ...}`` envelope the WebUI parses, and a
    future `/api/*` error dict that happens to carry a ``code`` key cannot
    silently change shape.
    """
    detail = exc.detail
    if (
        (
            request.url.path.startswith("/v1/")
            or request.url.path.startswith("/cursor/v1/")
        )
        and isinstance(detail, dict)
        and detail.get("code")
    ):
        content: dict[str, Any] = {"error": detail}
    else:
        content = {"detail": detail}
    return JSONResponse(
        status_code=exc.status_code, content=content, headers=exc.headers
    )


# Routes
app.include_router(openai_router)
app.include_router(cursor_router)
app.include_router(management_router)

# Embedded status SPA (only registers routes when the built dist/ exists).
# Frontend routes are low-priority: regular path operations (/api, /v1, ...)
# always take precedence.
app.include_router(create_frontend_router(), prefix="/status")


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "solar-control", "version": __version__}


@app.get("/metrics")
async def metrics():
    """Prometheus pool-health metrics (management key required, scrape-time gauges)."""
    from app.database.pool_metrics import render_metrics

    return Response(render_metrics(), media_type="text/plain; version=0.0.4")


@app.get("/ready")
async def readiness_check():
    """Readiness probe - checks DB and Redis connectivity."""
    try:
        from sqlalchemy import text

        from app.database.connection import get_session_factory, run_isolated
        from app.redis_state.connection import redis_client

        async def _check_db() -> None:
            async with get_session_factory()() as session:
                await session.execute(text("SELECT 1"))

        await run_isolated(_check_db())
        r = redis_client()
        await r.ping()
        return {"status": "ready"}
    except Exception as e:  # noqa: BLE001
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=503, content={"status": "not_ready", "error": str(e)}
        )


@app.get("/")
async def root():
    return {
        "service": "solar-control",
        "version": __version__,
        "description": "Stateless multi-replica coordinator with multi-tenant OpenAI gateway",
        "endpoints": {
            "openai": [
                "/v1/models",
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/classify",
                "/v1/systemone",
                "/v1/embeddings",
                "/v1/rerank",
                "/v1/audio/transcriptions",
            ],
            "cursor": [
                "/cursor/v1/models",
                "/cursor/v1/chat/completions",
            ],
            "management": [
                "/api/hosts",
                "/api/endpoints",
                "/api/gateway/stats",
                "/api/gateway/requests",
                "/api/models/availability",
                "/api/models/distribute",
                "/api/resources",
                "/api/instances/migrate",
                "/api/resources/reservations",
                "/api/intents",
                "/api/intents/{id}",
                "/api/catalog/models",
                "/api/catalog/models/{name}",
                "/api/catalog/models/{name}/versions",
                "/api/catalog/models/{name}/versions/{version}",
                "/api/storage/hosts",
                "/api/uploads",
                "/api/uploads/{id}",
            ],
            "realtime": [
                "Socket.IO /hosts (host connections)",
                "Socket.IO /webui (WebUI connections)",
            ],
        },
    }


# Mount Socket.IO on top of FastAPI
sio_asgi_app = socketio.ASGIApp(sio, other_asgi_app=app)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:sio_asgi_app", host=settings.host, port=settings.port, reload=True
    )
