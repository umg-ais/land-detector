"""
Schematy Pydantic dla API.
"""

from datetime import datetime
from pydantic import BaseModel, Field


class PositionQuery(BaseModel):
    """Parametry zapytania o pozycje AIS (wszystkie opcjonalne, łączalne)."""
    mmsi:      list[int] | None = None
    ship_type: list[str] | None = None
    lat_min:   float | None = None
    lat_max:   float | None = None
    lon_min:   float | None = None
    lon_max:   float | None = None
    time_from: datetime | None = None
    time_to:   datetime | None = None
    limit:     int = Field(default=50_000, ge=1, le=500_000)
    offset:    int = Field(default=0, ge=0)
    order:     str = Field(default="asc", pattern="^(asc|desc)$")


class PositionResponse(BaseModel):
    """Odpowiedź z pozycjami — format orient=split, kompatybilny z pd.read_json."""
    columns: list[str]
    data:    list[list]
    count:   int
    limit:   int
    offset:  int
