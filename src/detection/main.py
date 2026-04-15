"""
AIS Anomaly Detector — FastAPI service.

Uruchomienie lokalne:
    uvicorn src.detection.main:app --reload --port 8001

W Dockerze:
    docker compose up detector
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.detection.routes import router
from src.detection import land as land_mod

app = FastAPI(
    title="AIS Anomaly Detector",
    description="Serwis detekcji anomalii AIS — reguły progowe (SCA, TA, POS, DAT, LAND).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/health")
def health() -> dict:
    """Root-level /health — zawiera info o załadowaniu rastra LAND."""
    raster = land_mod._load_raster()
    land_info: dict = {
        "path": land_mod.LAND_RASTER_PATH,
        "loaded": raster is not None,
    }
    if raster is not None:
        land_info["mask_shape"] = list(raster["mask"].shape)
        land_info["meta"]       = raster["meta"].tolist()
    return {"status": "ok", "service": "detector", "land_raster": land_info}
