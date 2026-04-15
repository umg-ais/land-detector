"""
Reguły detekcji anomalii AIS — wersja startowa, oparta wyłącznie na progach.

Wejście: DataFrame z kolumnami:
    timestamp, mmsi, latitude, longitude, speed, course, heading
    (opcjonalnie) ship_type, type_of_mobile

Wyjście: ten sam DataFrame z dołożonymi kolumnami:
    real_speed, time_diff, heading_diff, distance,
    anomaly_SCA, anomaly_TA, anomaly_POS, anomaly_DAT,
    is_buoy, anomaly_any

Wszystkie obliczenia są wykonywane per MMSI (groupby), żeby diff()
nie przeskakiwał między różnymi statkami.

Boje (Aids to Navigation) są wykrywane po polach `type_of_mobile`/`ship_type`
i wykluczane z detekcji — wszystkie kolumny anomaly_* dla nich = False.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.detection.land import classify_points, raster_available

# ── Progi reguł ───────────────────────────────────────────────────────────────
# Zmieniaj tutaj — kalibracja detektora.
SCA_MAX_SPEED       = 35.0   # [kn]   maksymalna sensowna prędkość statku handlowego
SCA_SPEED_DELTA     = 10.0   # [kn]   różnica między speed (SOG) a real_speed (z GPS)
TA_HEADING_DELTA    = 45.0   # [°]    skok kursu między dwiema próbkami
POS_MAX_DISTANCE_NM = 5.0    # [NM]   maksymalna odległość między dwiema próbkami

# Tokeny używane przez DMA do oznaczania nie-statków (boje, stacje bazowe).
# Sprawdzane w polach `type_of_mobile` ORAZ `ship_type` (case-insensitive).
_BUOY_TOKENS = (
    "aton",                # Aid to Navigation
    "aids to navigation",
    "base station",        # naziemne stacje AIS
    "sar aircraft",        # samoloty SAR — też nie statki
)


# ── Helpery ───────────────────────────────────────────────────────────────────
def _haversine_nm(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Odległość po geoidzie w milach morskich (NM)."""
    R_NM = 3440.065  # promień Ziemi w milach morskich
    lat1r = np.radians(lat1)
    lat2r = np.radians(lat2)
    dlat  = np.radians(lat2 - lat1)
    dlon  = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 2 * R_NM * np.arcsin(np.sqrt(a))


def _is_buoy_mask(df: pd.DataFrame) -> pd.Series:
    """Zwraca boolowską maskę: True dla rekordów które są bojami / stacjami bazowymi."""
    mask = pd.Series(False, index=df.index)
    for col in ("type_of_mobile", "ship_type"):
        if col in df.columns:
            col_lower = df[col].astype("string").str.lower().fillna("")
            for token in _BUOY_TOKENS:
                mask = mask | col_lower.str.contains(token, na=False)
    return mask


# ── Główna funkcja ────────────────────────────────────────────────────────────
def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Wykrywa anomalie regułowe na DataFrame pozycji AIS.

    Kolumny wynikowe:
        anomaly_SCA — Speed & Course Anomaly (przekroczona prędkość lub niezgodność z GPS)
        anomaly_TA  — Turn Anomaly (skok heading > 45°)
        anomaly_POS — Positional / teleport (skok pozycji > 5 NM między próbkami)
        anomaly_DAT — Data-related (brakujące wartości)
        anomaly_any — sumaryczna flaga
    """
    if df.empty:
        return df.assign(
            real_speed=pd.Series(dtype=float),
            time_diff=pd.Series(dtype=float),
            heading_diff=pd.Series(dtype=float),
            distance=pd.Series(dtype=float),
            anomaly_SCA=pd.Series(dtype=bool),
            anomaly_TA=pd.Series(dtype=bool),
            anomaly_POS=pd.Series(dtype=bool),
            anomaly_DAT=pd.Series(dtype=bool),
            is_buoy=pd.Series(dtype=bool),
            anomaly_any=pd.Series(dtype=bool),
        )

    df = df.copy()

    # Wymagane kolumny
    required = {"timestamp", "mmsi", "latitude", "longitude", "speed", "course"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Brak wymaganych kolumn: {sorted(missing)}")

    if "heading" not in df.columns:
        df["heading"] = np.nan

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)

    # ── Cechy obliczane per statek (groupby chroni przed przeskokami między MMSI)
    g = df.groupby("mmsi", sort=False)

    df["time_diff"] = g["timestamp"].diff().dt.total_seconds()

    prev_lat = g["latitude"].shift()
    prev_lon = g["longitude"].shift()
    distance_nm = _haversine_nm(prev_lat, prev_lon, df["latitude"], df["longitude"])
    df["distance"] = distance_nm

    # real_speed [kn] = NM / godziny
    hours = df["time_diff"] / 3600.0
    with np.errstate(divide="ignore", invalid="ignore"):
        df["real_speed"] = np.where(hours > 0, distance_nm / hours, np.nan)

    df["heading_diff"] = g["heading"].diff().abs()

    # ── Reguły ────────────────────────────────────────────────────────────────
    df["anomaly_SCA"] = (
        (df["speed"] > SCA_MAX_SPEED)
        | ((df["real_speed"] - df["speed"]).abs() > SCA_SPEED_DELTA)
    ).fillna(False)

    df["anomaly_TA"] = (df["heading_diff"] > TA_HEADING_DELTA).fillna(False)

    df["anomaly_POS"] = (df["distance"] > POS_MAX_DISTANCE_NM).fillna(False)

    df["anomaly_DAT"] = (
        df["speed"].isna()
        | df["course"].isna()
        | df["heading"].isna()
    )

    # ── LAND (pozycja fizycznie na lądzie wg rastra GDEM) ─────────────────────
    # Jeśli raster nie jest dostępny, kolumny dostają wartości neutralne,
    # żeby downstream (Dash / filtry) mógł spokojnie działać.
    if raster_available():
        loc, d_land_km, d_sea_km = classify_points(
            df["latitude"].to_numpy(), df["longitude"].to_numpy(),
        )
        df["location"]       = loc
        df["dist_land_km"]   = d_land_km
        df["dist_ocean_km"]  = d_sea_km
        df["anomaly_LAND"]   = (loc == "land")
    else:
        df["location"]       = "unknown"
        df["dist_land_km"]   = np.nan
        df["dist_ocean_km"]  = np.nan
        df["anomaly_LAND"]   = False

    # ── Wykluczenie boi ───────────────────────────────────────────────────────
    # Dla reguł ruchowych (SCA/TA/POS/DAT) boje nie mają sensu — zerujemy je.
    # LAND celowo NIE jest zerowane: stacje bazowe i boje są na lądzie z natury
    # i stanowią ground-truth poprawnego działania rastra; chcemy je widzieć.
    df["is_buoy"] = _is_buoy_mask(df)
    for col in ("anomaly_SCA", "anomaly_TA", "anomaly_POS", "anomaly_DAT"):
        df.loc[df["is_buoy"], col] = False

    df["anomaly_any"] = (
        df["anomaly_SCA"] | df["anomaly_TA"]
        | df["anomaly_POS"] | df["anomaly_DAT"]
        | df["anomaly_LAND"]
    )

    return df
