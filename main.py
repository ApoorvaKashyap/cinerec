"""Main entry point for the CineRec FastAPI application.

This module configures the FastAPI app, sets up middleware, lifespan events,
routes, and custom exception handlers.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from redis import Redis
from rq import Queue
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.constants import AVATAR_DIR, FRONTEND_URL
from src.database.connection import create_db_and_tables
from src.ml.config import EMBEDDINGS_PATH
from src.ml.engine.search import load_embeddings
from src.routers import (
    admin,
    dashboard,
    data,
    movies,
    questionnaire,
    ratings,
    users,
    utils,
    watch_history,
    watchlist,
)

# RQ queue — available app-wide via app.state.queue
redis_conn = Redis()
task_queue = Queue(connection=redis_conn)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, Any]:
    """Lifespan event handler for the FastAPI application.

    This handles startup and shutdown events, such as setting up logging,
    creating database tables, loading machine learning embeddings, and
    attaching the background task queue to the app state.

    Args:
        app: The FastAPI application instance.

    Yields:
        None
    """
    LOG_DIR = Path(".logs")
    LOG_DIR.mkdir(exist_ok=True)
    logger.add(
        LOG_DIR / "cinerec.log",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        level="INFO",
        diagnose=False,
        enqueue=True,
        format="{time:YYYY-MM-DD HH:MM:ss} | {level} | {name}:{line} | {message}",
    )
    logger.info("Starting up")
    create_db_and_tables()
    if EMBEDDINGS_PATH.exists():
        load_embeddings()
    else:
        logger.warning(
            "Embeddings not found — run pipeline first via "
            "POST /data/v1/pipeline/rebuild"
        )
    app.state.queue = task_queue
    yield
    logger.info("Shutting down")


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/media", StaticFiles(directory=AVATAR_DIR.parent), name="media")

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]


FAVICON_PATH = "static/images/favicon.ico"


@app.get("/docs", include_in_schema=False)
def overridden_swagger() -> HTMLResponse:
    """Provides a custom Swagger UI interface.

    Overrides the default Swagger UI to include a custom title and favicon.

    Returns:
        HTMLResponse: The customized Swagger UI page.
    """
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="CineRec - Swagger UI",
        swagger_favicon_url=FAVICON_PATH,
    )


@app.get("/redoc", include_in_schema=False)
def overridden_redoc() -> HTMLResponse:
    """Provides a custom ReDoc interface.

    Overrides the default ReDoc UI to include a custom title and favicon.

    Returns:
        HTMLResponse: The customized ReDoc page.
    """
    return get_redoc_html(
        openapi_url="/openapi.json",
        title="CineRec - ReDoc",
        redoc_favicon_url=FAVICON_PATH,
    )


@app.get("/")
async def get_home() -> dict:
    """Handles requests to the root endpoint.

    Returns:
        dict: A welcome message.
    """
    return {"message": "Welcome to the FastAPI application!"}


@app.get("/health")
async def health_check() -> dict:
    """Checks the health status of the API.

    Returns:
        dict: A dictionary containing the health status.
    """
    return {"status": "healthy"}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    """Serves the application's favicon.

    Returns:
        FileResponse: The favicon image file.
    """
    return FileResponse(FAVICON_PATH)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handles uncaught exceptions globally across the application.

    Catches any unhandled exceptions, returns a 500 Internal Server Error,
    and includes appropriate CORS headers.

    Args:
        request: The incoming FastAPI request.
        exc: The caught exception.

    Returns:
        JSONResponse: A structured error response.
    """
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
        headers={
            "Access-Control-Allow-Origin": FRONTEND_URL,
            "Access-Control-Allow-Credentials": "true",
        },
    )


app.include_router(admin.router, prefix="/api/v1")
app.include_router(dashboard.router, prefix="/api/v1")
app.include_router(data.router, prefix="/data/v1")
app.include_router(movies.router, prefix="/api/v1")
app.include_router(questionnaire.router, prefix="/api/v1")
app.include_router(ratings.router, prefix="/api/v1")
app.include_router(users.router, prefix="/api/v1")
app.include_router(utils.router, prefix="/utils/v1")
app.include_router(watch_history.router, prefix="/api/v1")
app.include_router(watchlist.router, prefix="/api/v1")
