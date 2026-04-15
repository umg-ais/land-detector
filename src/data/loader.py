"""
Ładowanie danych AIS z różnych źródeł.

Obsługiwane formaty:
- pickle (format DTU / DMA)
- CSV (surowe dane DMA)
"""

import pickle
import pandas as pd
from pathlib import Path


REQUIRED_COLUMNS = {"timestamp", "latitude", "longitude", "speed", "course", "mmsi"}


def load_pickle(path: str | Path) -> pd.DataFrame:
    """Wczytaj plik pickle z repozytorium DTU."""
    path = Path(path)
    with open(path, "rb") as f:
        obj = pickle.load(f)

    # DTU zapisuje trajektorie sekwencyjnie — obj może być listą słowników lub DataFrame
    if isinstance(obj, pd.DataFrame):
        df = obj
    elif isinstance(obj, list):
        df = pd.DataFrame(obj)
    elif isinstance(obj, dict):
        df = pd.DataFrame([obj])
    else:
        raise ValueError(f"Nieznany format pickle: {type(obj)}")

    return _normalize_columns(df)


def load_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Wczytaj surowy plik CSV z danymi AIS (format DMA lub inny)."""
    df = pd.read_csv(path, **kwargs)
    return _normalize_columns(df)


def load_sample() -> pd.DataFrame:
    """Zwróć małą próbkę syntetycznych danych AIS do testów wizualizacji."""
    import numpy as np

    rng = np.random.default_rng(42)
    n = 200

    # Symulujemy dwa statki poruszające się po Bałtyku (okolice Gdańska)
    vessels = []
    for mmsi, (lat0, lon0, heading) in enumerate(
        [(54.35, 18.65, 1.0), (54.50, 18.30, -0.5)], start=100000001
    ):
        lats = lat0 + np.cumsum(rng.normal(0.002 * heading, 0.001, n))
        lons = lon0 + np.cumsum(rng.normal(0.003, 0.001, n))
        timestamps = pd.date_range("2024-01-15 08:00", periods=n, freq="30s")
        speed = rng.uniform(8, 14, n)
        course = (np.degrees(np.arctan2(np.diff(lons, prepend=lons[0]),
                                        np.diff(lats, prepend=lats[0]))) % 360)
        vessels.append(pd.DataFrame({
            "timestamp": timestamps,
            "mmsi": mmsi,
            "latitude": lats,
            "longitude": lons,
            "speed": speed,
            "course": course,
            "label": "normal",
        }))

    # Trzeci statek z anomalią (nagłe zawrócenie)
    lats = 54.40 + np.cumsum(rng.normal(0.002, 0.001, n))
    lons = 18.55 + np.cumsum(rng.normal(0.003, 0.001, n))
    lats[80:120] = lats[80:120][::-1]  # zawrócenie
    lons[80:120] = lons[80:120][::-1]
    vessels.append(pd.DataFrame({
        "timestamp": pd.date_range("2024-01-15 08:00", periods=n, freq="30s"),
        "mmsi": 200000001,
        "latitude": lats,
        "longitude": lons,
        "speed": rng.uniform(2, 14, n),
        "course": rng.uniform(0, 360, n),
        "label": "anomaly",
    }))

    return pd.concat(vessels, ignore_index=True)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ujednolicenie nazw kolumn (małe litery, aliasy)."""
    df.columns = df.columns.str.lower().str.strip()

    aliases = {
        "lat": "latitude",
        "lon": "longitude",
        "lng": "longitude",
        "sog": "speed",
        "cog": "course",
        "ts": "timestamp",
        "time": "timestamp",
        "basedatetime": "timestamp",
    }
    df = df.rename(columns=aliases)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    return df
