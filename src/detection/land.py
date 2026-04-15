"""
Klasyfikacja pozycji AIS względem lądu/morza na bazie rastra GDEM.

Raster `dist_raster.npz` (produkt build_from_gdem z preprocess/) zawiera:
  - mask        — bool raster ląd (True) / morze (False)
  - dist_land   — odległość od najbliższego piksela lądu [°]
  - dist_ocean  — odległość od najbliższego piksela morza [°]
  - meta        — (lat_min, lon_min, res_lat) georeferencja

Ścieżka rastra ustawiana przez env var LAND_RASTER_PATH (domyślnie
/app/data/dist_raster.npz — patrz docker-compose.yml, wolumen ./data).

Klasyfikacja trójstopniowa (jak w Twoim skrypcie):
  - "land"   — raster=ląd i odległość od morza ≥ certain_land_km
  - "coast"  — strefa przybrzeżna z obu stron wybrzeża
  - "sea"    — raster=morze i odległość od lądu > coastal_zone_km
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

LAND_RASTER_PATH = os.environ.get("LAND_RASTER_PATH", "/app/data/dist_raster.npz")

# Progi domyślne — można nadpisać env varami, żeby nie rekompilować kontenera
CERTAIN_LAND_KM  = float(os.environ.get("LAND_CERTAIN_KM",  "5.0"))
COASTAL_ZONE_KM  = float(os.environ.get("LAND_COASTAL_KM",  "0.5"))


@lru_cache(maxsize=1)
def _load_raster():
    """Leniwie wczytuje raster. Cache trzyma go w pamięci procesu."""
    if not os.path.exists(LAND_RASTER_PATH):
        return None
    d = np.load(LAND_RASTER_PATH)
    return {
        "mask":       d["mask"],
        "dist_land":  d["dist_land"],
        "dist_ocean": d["dist_ocean"],
        "meta":       d["meta"],
    }


def raster_available() -> bool:
    return _load_raster() is not None


def classify_points(
    lats: np.ndarray,
    lons: np.ndarray,
    certain_land_km: float = CERTAIN_LAND_KM,
    coastal_zone_km: float = COASTAL_ZONE_KM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Zwraca (location, dist_land_km, dist_ocean_km).
    location ∈ {"land", "coast", "sea"}. Gdy raster niedostępny — wszystko "sea"
    z dystansami NaN (żeby downstream nie wybuchał).
    """
    n = len(lats)
    r = _load_raster()
    if r is None:
        return (
            np.full(n, "sea", dtype=object),
            np.full(n, np.nan, dtype=np.float32),
            np.full(n, np.nan, dtype=np.float32),
        )

    mask       = r["mask"]
    dist_land  = r["dist_land"]
    dist_ocean = r["dist_ocean"]
    lat_min, lon_min, res = r["meta"]

    # NaN w pozycjach → zdekodujemy do "sea" z NaN dystansami
    valid = np.isfinite(lats) & np.isfinite(lons)
    i = np.zeros(n, dtype=int)
    j = np.zeros(n, dtype=int)
    i[valid] = np.clip(((lats[valid] - lat_min) / res).astype(int), 0, mask.shape[0] - 1)
    j[valid] = np.clip(((lons[valid] - lon_min) / res).astype(int), 0, mask.shape[1] - 1)

    on_land   = np.where(valid, mask[i, j], False)
    d_land_km = np.where(valid, dist_land[i, j]  * 111.0, np.nan)
    d_sea_km  = np.where(valid, dist_ocean[i, j] * 111.0, np.nan)

    loc = np.full(n, "sea", dtype=object)
    loc[ on_land & (d_land_km >= certain_land_km)] = "land"
    loc[ on_land & (d_land_km <  certain_land_km)] = "coast"
    loc[~on_land & (d_sea_km  <  coastal_zone_km)] = "coast"

    return loc, d_land_km.astype(np.float32), d_sea_km.astype(np.float32)
