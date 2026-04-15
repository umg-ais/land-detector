"""
Endpointy serwisu detektora anomalii.

Format wejścia/wyjścia: orient=split (kompatybilny z pd.read_json
i z PositionResponse z głównego API).
"""

from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.detection.rules import detect_anomalies
from src.detection import land as land_mod

router = APIRouter()


# ── Schematy ──────────────────────────────────────────────────────────────────
class SplitFrame(BaseModel):
    """DataFrame w formacie orient=split."""
    columns: list[str]
    data:    list[list[Any]]


class DetectResponse(BaseModel):
    columns:       list[str]
    data:          list[list[Any]]
    count:         int
    anomaly_count: int


# ── POST /detect ──────────────────────────────────────────────────────────────
@router.post("/detect", response_model=DetectResponse)
def detect(payload: SplitFrame) -> DetectResponse:
    """
    Bezstanowy detektor: przyjmuje pozycje AIS w formacie orient=split,
    zwraca te same wiersze rozszerzone o kolumny anomaly_*.
    """
    try:
        df = pd.DataFrame(payload.data, columns=payload.columns)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Nieprawidłowy payload: {exc}") from exc

    try:
        out = detect_anomalies(df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # timestamp -> ISO string żeby JSON się serializował
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce") \
            .dt.strftime("%Y-%m-%dT%H:%M:%S%z")

    out = out.where(pd.notna(out), None)

    return DetectResponse(
        columns=list(out.columns),
        data=out.values.tolist(),
        count=len(out),
        anomaly_count=int(out["anomaly_any"].sum()) if "anomaly_any" in out.columns else 0,
    )


@router.get("/health")
def health() -> dict:
    """Zwraca też status rastra LAND — diagnostyka czy plik jest zamontowany."""
    raster = land_mod._load_raster()
    land_info: dict = {
        "path": land_mod.LAND_RASTER_PATH,
        "loaded": raster is not None,
    }
    if raster is not None:
        land_info["mask_shape"] = list(raster["mask"].shape)
        land_info["meta"]       = raster["meta"].tolist()
    return {"status": "ok", "service": "detector", "land_raster": land_info}
