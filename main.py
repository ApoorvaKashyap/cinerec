from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from src.constants import FRONTEND_URL
from src.database.connection import create_db_and_tables
from src.routers import users, utils


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, Any]:
    # Startup tasks
    logger.add(
        "/var/log/cinerec/cinerec.log",
        diagnose=False,
        retention="10 days",
        enqueue=True,
        format="{time:YYYY-MM-DD at HH:mm:ss} | {level} | {name} | {message}",
    )
    logger.info("Starting up")
    create_db_and_tables()

    yield
    # Shutdown tasks


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)

app.mount("/static", StaticFiles(directory="static"), name="static")

FAVICON_PATH = "static/images/favicon.ico"


@app.get("/docs", include_in_schema=False)
def overridden_swagger() -> HTMLResponse:
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="CineRec - Swagger UI",
        swagger_favicon_url=FAVICON_PATH,
    )


@app.get("/redoc", include_in_schema=False)
def overridden_redoc() -> HTMLResponse:
    return get_redoc_html(
        openapi_url="/openapi.json",
        title="CineRec - ReDoc",
        redoc_favicon_url=FAVICON_PATH,
    )


@app.get("/")
async def get_home() -> dict:
    return {"message": "Welcome to the FastAPI application!"}


@app.get("/health")
async def health_check() -> dict:
    return {"status": "healthy"}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    return FileResponse(FAVICON_PATH)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(users.router, prefix="/api/v1")
app.include_router(utils.router, prefix="/utils/v1")
