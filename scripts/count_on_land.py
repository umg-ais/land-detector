"""
Policz próbki z CSV AIS względem klasyfikacji ląd/morze z rastra.

Uruchomienie:
    python scripts/count_on_land.py <csv_path> [raster_npz] [--ignore-buoys]

Wypisuje liczność klas "land" / "coast" / "sea" i procenty. Dodatkowo rozbija
"land" na typy ruchome (z kolumny "Type of mobile" jeśli jest w CSV), żeby
zobaczyć które pozycje na lądzie to boje/stacje bazowe (pomijalne) a które
to faktycznie statki (Class A/B).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

# żeby import "src.detection.land" działał przy uruchomieniu z katalogu repo
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.detection.land import classify_points, raster_available  # noqa: E402
import src.detection.land as land_mod  # noqa: E402


LAT_COLS = ("Latitude", "latitude", "lat")
LON_COLS = ("Longitude", "longitude", "lon")
TYPE_COLS = ("Type of mobile", "type_of_mobile")


def _pick(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main() -> int:
    if len(sys.argv) < 2:
        print("Użycie: python scripts/count_on_land.py <csv> [raster_npz] [--ignore-buoys]")
        return 1

    csv_path = sys.argv[1]
    ignore_buoys = "--ignore-buoys" in sys.argv
    extra_args = [a for a in sys.argv[2:] if a != "--ignore-buoys"]
    raster_path = extra_args[0] if extra_args else "data/dist_raster.npz"

    # Podmień ścieżkę rastra w module (zanim wywołamy classify_points)
    land_mod.LAND_RASTER_PATH = raster_path
    land_mod._load_raster.cache_clear()  # type: ignore[attr-defined]

    if not raster_available():
        print(f"BŁĄD: nie znaleziono rastra: {raster_path}")
        print("Uruchom najpierw: python scripts/build_land_raster.py <gdem.tif>")
        return 2

    print(f"Wczytuję: {csv_path}")
    # CSV zaczyna się od komentarza "# Timestamp,..." — dlatego comment="#"
    df = pd.read_csv(csv_path, comment="#", low_memory=False)

    lat_col = _pick(df, LAT_COLS)
    lon_col = _pick(df, LON_COLS)
    type_col = _pick(df, TYPE_COLS)
    if not lat_col or not lon_col:
        print(f"BŁĄD: nie znalazłem kolumn lat/lon w {list(df.columns)}")
        return 3

    print(f"Pró­bek: {len(df):,}  ({lat_col}, {lon_col})")
    df = df.dropna(subset=[lat_col, lon_col])
    print(f"Po usunięciu NaN:   {len(df):,}")

    if ignore_buoys and type_col:
        before = len(df)
        df = df[~df[type_col].astype(str).str.contains(
            "Base Station|AtoN|SAR Aircraft", case=False, na=False
        )]
        print(f"Po odfiltrowaniu boi/stacji: {len(df):,} (usunięto {before - len(df):,})")

    loc, d_land, d_sea = classify_points(
        df[lat_col].to_numpy(dtype=float),
        df[lon_col].to_numpy(dtype=float),
    )

    counts = pd.Series(loc).value_counts()
    total = len(loc)
    print("\nKlasyfikacja:")
    for cls in ("land", "coast", "sea"):
        n = int(counts.get(cls, 0))
        print(f"  {cls:5s}: {n:>10,}  ({n / total * 100:5.2f}%)")

    # Rozbicie "land" po type_of_mobile, jeśli jest
    if type_col:
        land_mask = loc == "land"
        if land_mask.any():
            print("\nPozycje 'land' wg Type of mobile:")
            breakdown = df.loc[land_mask, type_col].fillna("(brak)").value_counts()
            for label, n in breakdown.items():
                print(f"  {label:25s}: {n:>8,}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
