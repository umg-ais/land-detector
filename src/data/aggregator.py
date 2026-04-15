"""
Agregacja i downsampling trajektorii AIS przed wizualizacją.
"""

import numpy as np
import pandas as pd


def aggregate_trajectories(
    df: pd.DataFrame,
    max_vessels: int = 200,
    max_points_per_vessel: int = 200,
    min_points: int = 3,
    sort_by: str = "points",  # "points" | "random"
) -> pd.DataFrame:
    """
    Redukuje dane do formy nadającej się do płynnej wizualizacji.

    1. Filtruje statki z za małą liczbą punktów.
    2. Wybiera top N statków (wg liczby punktów lub losowo).
    3. Downsampling: zostawia max_points_per_vessel punktów na trasę
       (równomiernie rozłożonych w czasie).

    Zwraca DataFrame z tymi samymi kolumnami co wejście.
    """
    if df.empty:
        return df

    # Zlicz punkty per MMSI
    counts = df.groupby("mmsi").size().rename("n_points")
    valid = counts[counts >= min_points]

    if valid.empty:
        return df

    # Wybór statków
    if sort_by == "points":
        top_mmsi = valid.sort_values(ascending=False).head(max_vessels).index
    else:
        rng = np.random.default_rng(42)
        top_mmsi = rng.choice(valid.index, size=min(max_vessels, len(valid)), replace=False)

    df = df[df["mmsi"].isin(top_mmsi)].copy()

    # Downsampling per MMSI — bez groupby.apply żeby uniknąć problemów z kolumnami
    if "timestamp" in df.columns:
        df = df.sort_values(["mmsi", "timestamp"])

    selected_rows: list[pd.DataFrame] = []
    for mmsi_val, grp in df.groupby("mmsi"):
        if len(grp) <= max_points_per_vessel:
            selected_rows.append(grp)
        else:
            idx = np.round(np.linspace(0, len(grp) - 1, max_points_per_vessel)).astype(int)
            selected_rows.append(grp.iloc[idx])

    return pd.concat(selected_rows, ignore_index=True)


def vessel_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Zwraca ramkę ze statystykami per statek."""
    agg: dict = {
        "n_points": ("mmsi", "count"),
        "speed_mean": ("speed", "mean"),
        "speed_max": ("speed", "max"),
    }
    if "timestamp" in df.columns:
        agg["t_start"] = ("timestamp", "min")
        agg["t_end"] = ("timestamp", "max")
    if "ship_type" in df.columns:
        agg["ship_type"] = ("ship_type", "first")
    if "name" in df.columns:
        agg["name"] = ("name", "first")

    summary = df.groupby("mmsi").agg(**agg).reset_index()
    summary["speed_mean"] = summary["speed_mean"].round(1)
    summary["speed_max"] = summary["speed_max"].round(1)
    if "t_start" in summary.columns:
        summary["duration_min"] = (
            (summary["t_end"] - summary["t_start"]).dt.total_seconds() / 60
        ).round(0).astype(int)
    return summary
