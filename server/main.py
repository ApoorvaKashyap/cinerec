from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from src.database.connection import create_db_and_tables
from src.routers import users


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, Any]:
    # Startup tasks
    create_db_and_tables()
    yield
    # Shutdown tasks


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def get_home() -> dict:
    return {"message": "Welcome to the FastAPI application!"}


@app.get("/health")
async def health_check() -> dict:
    return {"status": "healthy"}


app.include_router(users.router, prefix="/api/v1")
