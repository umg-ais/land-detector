"""
AIS Data API — FastAPI + asyncpg + TimescaleDB.

Uruchomienie lokalne:
    uvicorn src.api.main:app --reload --port 8000

W Dockerze:
    docker compose up api
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.database import init_pool, close_pool
from src.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_pool()
    yield
    await close_pool()


app = FastAPI(
    title="AIS Data API",
    description="REST API do danych AIS z TimescaleDB",
    lifespan=lifespan,
)

# CORS — Dash i API mogą chodzić na różnych portach
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/health")
async def health():
    return {"status": "ok"}
