"""
Preprocessing surowych danych AIS z DMA (plik ZIP).

Czyta plik ZIP strumieniowo (bez pełnego wypakowania), filtruje dane
i zapisuje małe pliki CSV do data/processed/.

Użycie:
    python3 scripts/preprocess_dma.py --zip aisdk-2025-02-27.zip
    python3 scripts/preprocess_dma.py --zip aisdk-2025-02-27.zip --hours 2
    python3 scripts/preprocess_dma.py --zip aisdk-2025-02-27.zip --area gdansk
    python3 scripts/preprocess_dma.py --zip aisdk-2025-02-27.zip --rows 50000
"""

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Predefiniowane obszary geograficzne
# ---------------------------------------------------------------------------
AREAS = {
    "gdansk":   dict(lat_min=54.2, lat_max=54.7, lon_min=18.3, lon_max=19.0),
    "baltic":   dict(lat_min=54.0, lat_max=57.0, lon_min=14.0, lon_max=21.0),
    "denmark":  dict(lat_min=54.5, lat_max=58.0, lon_min=8.0,  lon_max=13.0),
    "all":      None,
}

VESSEL_TYPES = {
    "classA": "Class A",
    "all": None,
}

CHUNK = 200_000  # wierszy na raz


def stream_zip_csv(zip_path: Path) -> tuple[str, io.BufferedIOBase]:
    """Zwraca (nazwę pliku CSV, otwarty strumień) z pierwszego pliku w ZIP."""
    z = zipfile.ZipFile(zip_path)
    csv_name = next(n for n in z.namelist() if n.endswith(".csv"))
    return csv_name, z.open(csv_name)


def preprocess(
    zip_path: Path,
    out_dir: Path,
    hours: float | None,
    area: str,
    vessel_type: str,
    max_rows: int | None,
    sample_frac: float | None,
) -> None:
    csv_name, stream = stream_zip_csv(zip_path)
    print(f"Czytam: {csv_name}")

    bbox = AREAS.get(area)
    vtype_filter = VESSEL_TYPES.get(vessel_type)

    chunks = []
    total_read = 0
    total_kept = 0

    # Nagłówek DMA zaczyna się od "# Timestamp" — nie używamy comment="#"
    # bo to by usunęło nagłówek. Zamiast tego czyścimy nazwy kolumn po wczytaniu.
    reader = pd.read_csv(
        stream,
        chunksize=CHUNK,
        low_memory=False,
        on_bad_lines="skip",
    )

    t_start = None

    for chunk in reader:
        total_read += len(chunk)

        # --- normalizacja kolumn ---
        chunk.columns = (chunk.columns
                         .str.strip()
                         .str.lstrip("#").str.strip()
                         .str.lower()
                         .str.replace(" ", "_"))
        chunk = chunk.rename(columns={"sog": "speed", "cog": "course"})

        # --- timestamp ---
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], dayfirst=True, errors="coerce")
        chunk = chunk.dropna(subset=["timestamp", "latitude", "longitude"])

        if t_start is None and not chunk.empty:
            t_start = chunk["timestamp"].min()

        # --- filtr czasowy ---
        if hours is not None and t_start is not None:
            t_end = t_start + pd.Timedelta(hours=hours)
            chunk = chunk[chunk["timestamp"] <= t_end]

        # --- filtr typu statku ---
        if vtype_filter and "type_of_mobile" in chunk.columns:
            chunk = chunk[chunk["type_of_mobile"] == vtype_filter]

        # --- filtr geograficzny ---
        if bbox:
            chunk = chunk[
                chunk["latitude"].between(bbox["lat_min"], bbox["lat_max"]) &
                chunk["longitude"].between(bbox["lon_min"], bbox["lon_max"])
            ]

        # --- próbkowanie ---
        if sample_frac and len(chunk) > 0:
            chunk = chunk.sample(frac=sample_frac, random_state=42)

        if chunk.empty:
            continue

        total_kept += len(chunk)
        chunks.append(chunk[[
            "timestamp", "mmsi", "latitude", "longitude",
            "speed", "course", "heading",
            "type_of_mobile", "name", "ship_type",
        ]])

        print(f"  wczytano {total_read:,} | zachowano {total_kept:,}", end="\r")

        if max_rows and total_kept >= max_rows:
            print(f"\nOsiągnięto limit {max_rows:,} wierszy.")
            break

        # Jeśli minął horyzont czasowy — przerywamy
        if hours is not None and t_start is not None:
            last_ts = chunk["timestamp"].max()
            if last_ts > t_start + pd.Timedelta(hours=hours):
                break

    print()
    if not chunks:
        print("Brak danych po filtrowaniu.")
        return

    df = pd.concat(chunks, ignore_index=True)
    if max_rows:
        df = df.head(max_rows)

    # --- zapis ---
    tag = f"{area}_{vessel_type}"
    if hours:
        tag += f"_{hours}h"
    if max_rows:
        tag += f"_{max_rows//1000}k"

    stem = Path(csv_name).stem
    out_path = out_dir / f"{stem}_{tag}.csv"
    df.to_csv(out_path, index=False)
    size_mb = out_path.stat().st_size / 1e6
    print(f"Zapisano: {out_path}  ({len(df):,} wierszy, {size_mb:.1f} MB)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocessing danych AIS DMA")
    parser.add_argument("--zip", required=True, help="Ścieżka do pliku ZIP")
    parser.add_argument("--out", default="data/processed", help="Katalog wyjściowy")
    parser.add_argument("--hours", type=float, default=None,
                        help="Ogranicz do N godzin od początku pliku")
    parser.add_argument("--area", default="all", choices=list(AREAS),
                        help="Obszar geograficzny")
    parser.add_argument("--vessel", default="classA", choices=list(VESSEL_TYPES),
                        help="Typ statku")
    parser.add_argument("--rows", type=int, default=None,
                        help="Maksymalna liczba wierszy wyjściowych")
    parser.add_argument("--sample", type=float, default=None,
                        help="Frakcja losowego próbkowania (0.0–1.0)")
    args = parser.parse_args()

    zip_path = Path(args.zip)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    preprocess(
        zip_path=zip_path,
        out_dir=out_dir,
        hours=args.hours,
        area=args.area,
        vessel_type=args.vessel,
        max_rows=args.rows,
        sample_frac=args.sample,
    )


if __name__ == "__main__":
    main()
