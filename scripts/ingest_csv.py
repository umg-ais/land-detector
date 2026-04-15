"""
Batch ingestion: załaduj przetworzone pliki CSV (lub ZIP z CSV w środku) do TimescaleDB.

Używa protokołu COPY (asyncpg.copy_records_to_table) — znacznie szybszy
niż INSERT wiersz po wierszu.

Tabele docelowe:
  vessel      — dane identyfikacyjne statku (prawie niezmienne)
  voyage      — dane rejsu: nowy rekord gdy zmienia się nav_status/draught/destination/eta/cargo_type
  ais_position — pozycje per wiadomość dynamiczna

Użycie:
    python scripts/ingest_csv.py data/processed/aisdk-2025-02-27.csv
    python scripts/ingest_csv.py aisdk-2025-02-27.zip
    python scripts/ingest_csv.py data/processed/
    python scripts/ingest_csv.py data/processed/ --db postgresql://user:pass@host:5432/ais
"""

import argparse
import asyncio
import zipfile
from pathlib import Path

import asyncpg
import pandas as pd

CHUNK_SIZE = 50_000
DEFAULT_DB = "postgresql://ais:ais@localhost:5432/ais"

# Kolumny w tabeli ais_position (kolejność musi pasować do schematu)
POSITION_COLUMNS = [
    "timestamp", "mmsi", "latitude", "longitude",
    "speed", "course", "heading", "rot",
    "data_source_id",
]

# Kolumny w tabeli vessel
VESSEL_TEXT_COLUMNS = [
    "name", "ship_type", "type_of_mobile",
    "callsign", "type_of_position_fixing_device",
]
VESSEL_NUMERIC_COLUMNS = [
    "imo", "length", "width",
    "size_a", "size_b", "size_c", "size_d",
]
VESSEL_COLUMNS = VESSEL_TEXT_COLUMNS + VESSEL_NUMERIC_COLUMNS

# Kolumny w tabeli voyage (pola zmieniające się per rejs)
VOYAGE_COLUMNS = ["nav_status", "draught", "destination", "eta", "cargo_type"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _open_csv(path: Path):
    """Zwraca iterator chunków DataFrame — obsługuje zarówno .csv jak i .zip."""
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        csv_name = path.stem + ".csv"
        if csv_name not in zf.namelist():
            candidates = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not candidates:
                raise ValueError(f"Brak pliku CSV w archiwum {path}")
            csv_name = candidates[0]
        return pd.read_csv(zf.open(csv_name), chunksize=CHUNK_SIZE, low_memory=False)
    return pd.read_csv(path, chunksize=CHUNK_SIZE, low_memory=False)


_JUNK = frozenset({"", "undefined", "unknown", "other", "n/a", "none"})


def _meaningful(v) -> str | None:
    """Zwraca None jeśli wartość jest pusta lub bezużyteczna."""
    if v is None:
        return None
    s = str(v).strip()
    return None if s.lower() in _JUNK else s


def _to_int(v) -> int | None:
    """Konwertuje na int; None przy braku danych."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return None


def _to_float(v) -> float | None:
    """Konwertuje na float; None przy braku danych."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        f = float(v)
        return None if pd.isna(f) else f
    except (ValueError, TypeError):
        return None


def _coerce_vessel(col: str, v):
    if col in VESSEL_NUMERIC_COLUMNS:
        return _to_int(v)
    return _meaningful(v)


def _voyage_key(row, cols: list[str]) -> tuple:
    """Krotka wartości voyage dla wiersza — używana do wykrywania zmian."""
    result = []
    for col in cols:
        v = getattr(row, col, None)
        if col == "draught":
            result.append(_to_float(v))
        else:
            result.append(_meaningful(v))
    return tuple(result)


# ── Vessel upsert ─────────────────────────────────────────────────────────────

async def upsert_vessels(pool: asyncpg.Pool, vessels: dict[int, dict]) -> None:
    """
    Wstaw lub zaktualizuj dane identyfikacyjne statków.
    Zasada: nigdy nie nadpisuj sensownej wartości przez None.
    """
    if not vessels:
        return

    mmsi_list = list(vessels.keys())
    v_cols = ", ".join(["mmsi"] + VESSEL_COLUMNS)

    async with pool.acquire() as conn:
        existing_rows = await conn.fetch(
            f"SELECT {v_cols} FROM vessel WHERE mmsi = ANY($1::bigint[])",
            mmsi_list,
        )
        existing = {row["mmsi"]: dict(row) for row in existing_rows}

        to_insert = []
        to_update = []

        for mmsi, new in vessels.items():
            if mmsi not in existing:
                to_insert.append(
                    tuple([mmsi] + [_coerce_vessel(k, new.get(k)) for k in VESSEL_COLUMNS])
                )
            else:
                old = existing[mmsi]
                merged = {}
                changed = []
                for k in VESSEL_COLUMNS:
                    new_val = _coerce_vessel(k, new.get(k))
                    old_val = old[k]
                    if new_val is not None and new_val != old_val:
                        merged[k] = new_val
                        changed.append(k)
                    else:
                        merged[k] = old_val

                if changed:
                    preview = ", ".join(
                        f"{k}: {old[k]!r}→{merged[k]!r}" for k in changed[:3]
                    )
                    print(f"  WARN MMSI {mmsi}: {preview}")
                    to_update.append(
                        tuple([mmsi] + [merged[k] for k in VESSEL_COLUMNS])
                    )

        if to_insert:
            col_names = ", ".join(["mmsi"] + VESSEL_COLUMNS)
            placeholders = ", ".join(f"${i+1}" for i in range(len(VESSEL_COLUMNS) + 1))
            await conn.executemany(
                f"INSERT INTO vessel ({col_names}) VALUES ({placeholders})",
                to_insert,
            )

        if to_update:
            set_clause = ", ".join(
                f"{k}=${i+2}" for i, k in enumerate(VESSEL_COLUMNS)
            )
            await conn.executemany(
                f"UPDATE vessel SET {set_clause}, updated_at=NOW() WHERE mmsi=$1",
                to_update,
            )

        if to_insert or to_update:
            print(f"  Statki: {len(to_insert)} nowych, {len(to_update)} zaktualizowanych")


# ── Voyage insert ─────────────────────────────────────────────────────────────

async def insert_voyages(
    pool: asyncpg.Pool,
    events: list[tuple],
) -> None:
    """
    Wstaw rekordy voyage. Każdy event to (mmsi, started_at, nav_status, draught,
    destination, eta, cargo_type).
    Pomija eventy identyczne z ostatnim rekordem w bazie dla danego MMSI.
    """
    if not events:
        return

    # Sprawdź ostatni stan w bazie dla każdego MMSI (żeby nie duplikować przez pliki)
    mmsi_list = list({e[0] for e in events})
    async with pool.acquire() as conn:
        last_rows = await conn.fetch(
            """
            SELECT DISTINCT ON (mmsi)
                mmsi, nav_status, draught, destination, eta, cargo_type
            FROM voyage
            WHERE mmsi = ANY($1::bigint[])
            ORDER BY mmsi, started_at DESC
            """,
            mmsi_list,
        )
    last_db = {row["mmsi"]: tuple(row[c] for c in VOYAGE_COLUMNS) for row in last_rows}

    to_insert = []
    last_seen: dict[int, tuple] = dict(last_db)  # działa jako bufor w trakcie pętli

    for event in events:
        mmsi, started_at, *voyage_vals = event
        key = tuple(voyage_vals)
        if key != last_seen.get(mmsi):
            to_insert.append(event)
            last_seen[mmsi] = key

    if to_insert:
        col_names = "mmsi, started_at, " + ", ".join(VOYAGE_COLUMNS)
        placeholders = ", ".join(f"${i+1}" for i in range(len(VOYAGE_COLUMNS) + 2))
        async with pool.acquire() as conn:
            await conn.executemany(
                f"INSERT INTO voyage ({col_names}) VALUES ({placeholders})",
                to_insert,
            )
        print(f"  Voyage: {len(to_insert)} nowych rekordów stanu rejsu")


# ── Source tracking ───────────────────────────────────────────────────────────

async def create_source(pool: asyncpg.Pool, path: Path) -> int:
    async with pool.acquire() as conn:
        return await conn.fetchval(
            "INSERT INTO data_source (filename) VALUES ($1) RETURNING id",
            path.name,
        )


async def update_source(pool: asyncpg.Pool, source_id: int, row_count: int) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE data_source SET row_count=$1 WHERE id=$2",
            row_count, source_id,
        )


# ── Główna funkcja ingestion ──────────────────────────────────────────────────

async def ingest_file(pool: asyncpg.Pool, path: Path, source_id: int) -> int:
    """Załaduj jeden plik CSV lub ZIP. Zwraca liczbę wstawionych wierszy pozycji."""
    total = 0
    vessels: dict[int, dict] = {}

    # Bufor zmian voyage: lista eventów (mmsi, started_at, *voyage_vals)
    voyage_events: list[tuple] = []
    # Ostatni znany stan voyage per MMSI (przez wszystkie chunki tego pliku)
    last_voyage_state: dict[int, tuple] = {}

    pos_data_cols = [c for c in POSITION_COLUMNS if c != "data_source_id"]
    all_raw_cols  = pos_data_cols + VESSEL_COLUMNS + VOYAGE_COLUMNS

    for chunk in _open_csv(path):
        # Normalizacja kolumn
        chunk.columns = (
            chunk.columns
            .str.strip()
            .str.lstrip("#").str.strip()
            .str.lower()
            .str.replace(" ", "_")
        )
        chunk = chunk.rename(columns={
            "sog":                 "speed",
            "cog":                 "course",
            "navigational_status": "nav_status",
        })

        if "timestamp" in chunk.columns:
            chunk["timestamp"] = pd.to_datetime(
                chunk["timestamp"], errors="coerce", dayfirst=True
            )

        for col in all_raw_cols:
            if col not in chunk.columns:
                chunk[col] = None

        chunk = chunk[all_raw_cols].dropna(
            subset=["timestamp", "mmsi", "latitude", "longitude"]
        )
        if chunk.empty:
            continue

        # ── Vessel: zbierz dane identyfikacyjne ─────────────────────────────
        for row in (
            chunk[["mmsi"] + VESSEL_COLUMNS]
            .drop_duplicates("mmsi")
            .itertuples(index=False)
        ):
            mmsi = int(row.mmsi)
            vessels[mmsi] = {col: getattr(row, col) for col in VESSEL_COLUMNS}

        # ── Voyage: wykryj zmiany stanu rejsu (posortowane po mmsi + czasie) ─
        voyage_chunk = chunk[["mmsi", "timestamp"] + VOYAGE_COLUMNS].copy()
        voyage_chunk = voyage_chunk.sort_values(["mmsi", "timestamp"])

        for row in voyage_chunk.itertuples(index=False):
            key = _voyage_key(row, VOYAGE_COLUMNS)
            # Pomiń wiersze gdzie wszystkie pola voyage są None (wiadomości dynamiczne)
            if all(v is None for v in key):
                continue
            mmsi = int(row.mmsi)
            if key != last_voyage_state.get(mmsi):
                ts = row.timestamp
                if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
                voyage_events.append((mmsi, ts, *key))
                last_voyage_state[mmsi] = key

        # ── Pozycje: COPY do ais_position ────────────────────────────────────
        pos = chunk[pos_data_cols].copy()
        pos["data_source_id"] = source_id
        pos["mmsi"] = pos["mmsi"].astype("int64")

        ts = pos["timestamp"]
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize("UTC")
        pos["timestamp"] = [t.to_pydatetime() for t in ts]

        records = [
            tuple(None if (isinstance(v, float) and pd.isna(v)) else v for v in row)
            for row in pos[POSITION_COLUMNS].itertuples(index=False, name=None)
        ]

        async with pool.acquire() as conn:
            await conn.copy_records_to_table(
                "ais_position",
                records=records,
                columns=POSITION_COLUMNS,
            )

        total += len(records)
        print(f"  {path.name}: {total:,} wierszy", end="\r")

    print(f"  {path.name}: {total:,} wierszy — gotowe")

    await upsert_vessels(pool, vessels)
    await insert_voyages(pool, voyage_events)

    return total


async def main(paths: list[Path], db_url: str) -> None:
    pool = await asyncpg.create_pool(db_url, min_size=2, max_size=5)

    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.glob("*.csv")))
            files.extend(sorted(p.glob("*.zip")))
        elif p.suffix.lower() in (".csv", ".zip"):
            files.append(p)
        else:
            print(f"Pomijam (nie CSV/ZIP): {p}")

    if not files:
        print("Brak plików CSV/ZIP do załadowania.")
        await pool.close()
        return

    print(f"Pliki do załadowania: {len(files)}")
    grand_total = 0

    for f in files:
        source_id = await create_source(pool, f)
        n = await ingest_file(pool, f, source_id)
        await update_source(pool, source_id, n)
        grand_total += n

    print(f"\nŁącznie załadowano: {grand_total:,} wierszy z {len(files)} plików")
    await pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Załaduj pliki CSV lub ZIP do TimescaleDB")
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--db", default=DEFAULT_DB,
                        help=f"URL bazy danych (domyślnie: {DEFAULT_DB})")
    args = parser.parse_args()
    asyncio.run(main(args.paths, args.db))
