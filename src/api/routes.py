"""
Endpointy API danych AIS.
"""

import os
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.database import get_pool
from src.api.models import PositionQuery, PositionResponse

# httpx importowany leniwie (w endpointcie /positions/anomalies),
# żeby brak tej biblioteki nie wywalał całego modułu routes.py.

router = APIRouter()

# URL serwisu detektora — w docker-compose ustawiane na http://detector:8001.
# Lokalnie domyślnie http://localhost:8001 (uruchomienie `uvicorn src.detection.main:app`).
DETECTOR_URL = os.environ.get("DETECTOR_URL", "http://localhost:8001")

POSITION_COLUMNS = [
    "timestamp", "mmsi", "latitude", "longitude",
    "speed", "course", "heading", "rot",
    "ship_type", "name",
]


# ---------------------------------------------------------------------------
# GET /data-range — zakres czasowy dostępnych danych
# ---------------------------------------------------------------------------

@router.get("/data-range")
async def get_data_range():
    """Zwraca min i max timestamp w tabeli ais_position."""
    sql = "SELECT MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts FROM ais_position"
    pool = get_pool()
    row = await pool.fetchrow(sql)
    return {
        "min_ts": row["min_ts"].isoformat() if row["min_ts"] else None,
        "max_ts": row["max_ts"].isoformat() if row["max_ts"] else None,
    }


# ---------------------------------------------------------------------------
# GET /fleet — pierwsza i ostatnia pozycja każdego statku w oknie czasowym
# ---------------------------------------------------------------------------

@router.get("/fleet")
async def get_fleet(
    time_from: datetime,
    time_to:   datetime,
    lat_min:   float | None = None,
    lat_max:   float | None = None,
    lon_min:   float | None = None,
    lon_max:   float | None = None,
    limit:     int = Query(default=10_000, ge=1, le=100_000),
):
    """
    Zwraca po jednym rekordzie na statek: pierwszą i ostatnią pozycję
    w zadanym oknie czasowym. Używa TimescaleDB first()/last().
    """
    conditions = ["p.timestamp BETWEEN $1 AND $2"]
    params: list = [time_from, time_to]
    idx = 3

    if lat_min is not None:
        conditions.append(f"p.latitude >= ${idx}"); params.append(lat_min); idx += 1
    if lat_max is not None:
        conditions.append(f"p.latitude <= ${idx}"); params.append(lat_max); idx += 1
    if lon_min is not None:
        conditions.append(f"p.longitude >= ${idx}"); params.append(lon_min); idx += 1
    if lon_max is not None:
        conditions.append(f"p.longitude <= ${idx}"); params.append(lon_max); idx += 1

    where = " AND ".join(conditions)

    sql = f"""
        SELECT
            p.mmsi,
            v.name,
            v.ship_type,
            first(p.latitude,  p.timestamp) AS first_lat,
            first(p.longitude, p.timestamp) AS first_lon,
            last(p.latitude,   p.timestamp) AS last_lat,
            last(p.longitude,  p.timestamp) AS last_lon,
            last(p.timestamp,  p.timestamp) AS last_seen,
            COUNT(*)                        AS point_count
        FROM ais_position p
        LEFT JOIN vessel v ON v.mmsi = p.mmsi
        WHERE {where}
        GROUP BY p.mmsi, v.name, v.ship_type
        ORDER BY point_count DESC
        LIMIT ${idx}
    """
    params.append(limit)

    pool = get_pool()
    rows = await pool.fetch(sql, *params)

    return [
        {
            "mmsi":        r["mmsi"],
            "name":        r["name"],
            "ship_type":   r["ship_type"],
            "first_lat":   r["first_lat"],
            "first_lon":   r["first_lon"],
            "last_lat":    r["last_lat"],
            "last_lon":    r["last_lon"],
            "last_seen":   r["last_seen"].isoformat() if r["last_seen"] else None,
            "point_count": r["point_count"],
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# GET /positions — pełne pozycje z filtrami
# ---------------------------------------------------------------------------

@router.get("/positions", response_model=PositionResponse)
async def get_positions(
    mmsi:      Annotated[list[int] | None, Query()] = None,
    ship_type: Annotated[list[str] | None, Query()] = None,
    lat_min:   float | None = None,
    lat_max:   float | None = None,
    lon_min:   float | None = None,
    lon_max:   float | None = None,
    time_from: datetime | None = None,
    time_to:   datetime | None = None,
    limit:     int = Query(default=50_000, ge=1, le=500_000),
    offset:    int = Query(default=0, ge=0),
    order:     str = Query(default="asc", pattern="^(asc|desc)$"),
):
    """
    Pobiera pozycje AIS z bazy danych. Wszystkie filtry opcjonalne i łączalne (AND).
    ship_type i name pobierane z tabeli vessel przez LEFT JOIN.
    Odpowiedź w formacie orient=split — kompatybilna z pd.read_json().
    """
    conditions: list[str] = []
    params: list = []
    idx = 1

    if mmsi:
        conditions.append(f"p.mmsi = ANY(${idx}::bigint[])")
        params.append(mmsi); idx += 1

    if ship_type:
        conditions.append(f"v.ship_type = ANY(${idx}::text[])")
        params.append(ship_type); idx += 1

    if lat_min is not None:
        conditions.append(f"p.latitude >= ${idx}"); params.append(lat_min); idx += 1
    if lat_max is not None:
        conditions.append(f"p.latitude <= ${idx}"); params.append(lat_max); idx += 1
    if lon_min is not None:
        conditions.append(f"p.longitude >= ${idx}"); params.append(lon_min); idx += 1
    if lon_max is not None:
        conditions.append(f"p.longitude <= ${idx}"); params.append(lon_max); idx += 1

    if time_from is not None:
        conditions.append(f"p.timestamp >= ${idx}"); params.append(time_from); idx += 1
    if time_to is not None:
        conditions.append(f"p.timestamp <= ${idx}"); params.append(time_to); idx += 1

    where = " AND ".join(conditions) if conditions else "TRUE"

    sql = f"""
        SELECT
            p.timestamp, p.mmsi, p.latitude, p.longitude,
            p.speed, p.course, p.heading, p.rot,
            v.ship_type, v.name
        FROM ais_position p
        LEFT JOIN vessel v ON v.mmsi = p.mmsi
        WHERE {where}
        ORDER BY p.timestamp {order}
        LIMIT ${idx} OFFSET ${idx + 1}
    """
    params.extend([limit, offset])

    pool = get_pool()
    rows = await pool.fetch(sql, *params)

    data = [
        [
            row["timestamp"].isoformat() if row["timestamp"] else None,
            row["mmsi"], row["latitude"], row["longitude"],
            row["speed"], row["course"], row["heading"], row["rot"],
            row["ship_type"], row["name"],
        ]
        for row in rows
    ]

    return PositionResponse(
        columns=POSITION_COLUMNS, data=data,
        count=len(data), limit=limit, offset=offset,
    )


# ---------------------------------------------------------------------------
# GET /vessels — lista statków z metadanymi
# ---------------------------------------------------------------------------

@router.get("/vessels")
async def get_vessels():
    """Zwraca listę statków z liczbą pomiarów i zakresem czasu."""
    sql = """
        SELECT
            v.mmsi, v.name, v.ship_type,
            COUNT(p.mmsi)    AS n_points,
            MIN(p.timestamp) AS first_seen,
            MAX(p.timestamp) AS last_seen
        FROM vessel v
        LEFT JOIN ais_position p ON p.mmsi = v.mmsi
        GROUP BY v.mmsi, v.name, v.ship_type
        ORDER BY n_points DESC
    """
    pool = get_pool()
    rows = await pool.fetch(sql)
    return [
        {
            "mmsi":       r["mmsi"],
            "name":       r["name"],
            "ship_type":  r["ship_type"],
            "n_points":   r["n_points"],
            "first_seen": r["first_seen"].isoformat() if r["first_seen"] else None,
            "last_seen":  r["last_seen"].isoformat() if r["last_seen"] else None,
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# GET /ship-types — lista typów statków
# ---------------------------------------------------------------------------

@router.get("/voyages")
async def get_voyages(
    mmsi:      int,
    time_from: datetime | None = None,
    time_to:   datetime | None = None,
):
    """
    Zwraca rekordy stanu rejsu dla podanego MMSI.
    Każdy rekord obowiązuje od started_at do następnego rekordu (lub teraz).
    Filtr time_from/time_to zawęża do rekordów aktywnych w podanym oknie.
    """
    conditions = ["mmsi = $1"]
    params: list = [mmsi]
    idx = 2

    # Rekord aktywny w oknie [time_from, time_to]:
    #   started_at <= time_to  AND  (następny started_at > time_from LUB brak następnego)
    # Uproszczenie: pobieramy wszystkie rekordy z started_at <= time_to
    # i jeden dodatkowy wcześniejszy (by objąć stan przed time_from)
    if time_to is not None:
        conditions.append(f"started_at <= ${idx}"); params.append(time_to); idx += 1

    where = " AND ".join(conditions)
    sql = f"""
        SELECT id, mmsi, started_at, nav_status, draught, destination, eta, cargo_type
        FROM voyage
        WHERE {where}
        ORDER BY started_at ASC
    """
    pool = get_pool()
    rows = await pool.fetch(sql, *params)

    result = []
    for r in rows:
        result.append({
            "id":          r["id"],
            "mmsi":        r["mmsi"],
            "started_at":  r["started_at"].isoformat() if r["started_at"] else None,
            "nav_status":  r["nav_status"],
            "draught":     r["draught"],
            "destination": r["destination"],
            "eta":         r["eta"],
            "cargo_type":  r["cargo_type"],
        })

    # Jeśli jest time_from: dodaj jeden rekord "przed oknem" żeby wiedzieć jaki stan był na początku
    if time_from is not None and result:
        first_in_window = next(
            (i for i, r in enumerate(result) if r["started_at"] >= time_from.isoformat()),
            None,
        )
        if first_in_window and first_in_window > 0:
            # Zostaw rekord tuż przed oknem jako kontekst
            result = result[first_in_window - 1:]
        elif first_in_window == 0:
            pass  # pierwszy rekord już w oknie lub wcześniej
        else:
            # Wszystkie rekordy przed time_from — zwróć tylko ostatni (aktualny stan)
            result = result[-1:]

    return result


# ---------------------------------------------------------------------------
# GET /positions/anomalies — pobranie pozycji + przekazanie do detektora
# ---------------------------------------------------------------------------
# Punkt integracyjny z osobnym kontenerem detector (src/detection).
# Odpytuje DB tymi samymi filtrami co /positions, dokłada `type_of_mobile`
# (potrzebny detektorowi do wykluczania boi), wysyła do detektora przez httpx
# i zwraca jego odpowiedź (split frame z dodanymi kolumnami anomaly_*).

@router.get("/positions/anomalies")
async def get_positions_with_anomalies(
    mmsi:      Annotated[list[int] | None, Query()] = None,
    ship_type: Annotated[list[str] | None, Query()] = None,
    lat_min:   float | None = None,
    lat_max:   float | None = None,
    lon_min:   float | None = None,
    lon_max:   float | None = None,
    time_from: datetime | None = None,
    time_to:   datetime | None = None,
    limit:     int = Query(default=50_000, ge=1, le=500_000),
):
    conditions: list[str] = []
    params: list = []
    idx = 1

    if mmsi:
        conditions.append(f"p.mmsi = ANY(${idx}::bigint[])")
        params.append(mmsi); idx += 1
    if ship_type:
        conditions.append(f"v.ship_type = ANY(${idx}::text[])")
        params.append(ship_type); idx += 1
    if lat_min is not None:
        conditions.append(f"p.latitude >= ${idx}"); params.append(lat_min); idx += 1
    if lat_max is not None:
        conditions.append(f"p.latitude <= ${idx}"); params.append(lat_max); idx += 1
    if lon_min is not None:
        conditions.append(f"p.longitude >= ${idx}"); params.append(lon_min); idx += 1
    if lon_max is not None:
        conditions.append(f"p.longitude <= ${idx}"); params.append(lon_max); idx += 1
    if time_from is not None:
        conditions.append(f"p.timestamp >= ${idx}"); params.append(time_from); idx += 1
    if time_to is not None:
        conditions.append(f"p.timestamp <= ${idx}"); params.append(time_to); idx += 1

    where = " AND ".join(conditions) if conditions else "TRUE"

    sql = f"""
        SELECT
            p.timestamp, p.mmsi, p.latitude, p.longitude,
            p.speed, p.course, p.heading, p.rot,
            v.ship_type, v.type_of_mobile, v.name
        FROM ais_position p
        LEFT JOIN vessel v ON v.mmsi = p.mmsi
        WHERE {where}
        ORDER BY p.mmsi, p.timestamp ASC
        LIMIT ${idx}
    """
    params.append(limit)

    pool = get_pool()
    rows = await pool.fetch(sql, *params)

    columns = [
        "timestamp", "mmsi", "latitude", "longitude",
        "speed", "course", "heading", "rot",
        "ship_type", "type_of_mobile", "name",
    ]
    data = [
        [
            r["timestamp"].isoformat() if r["timestamp"] else None,
            r["mmsi"], r["latitude"], r["longitude"],
            r["speed"], r["course"], r["heading"], r["rot"],
            r["ship_type"], r["type_of_mobile"], r["name"],
        ]
        for r in rows
    ]

    payload = {"columns": columns, "data": data}

    try:
        import httpx  # lazy import — nie wymagamy httpx dla reszty endpointów
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="Brak biblioteki httpx — zainstaluj requirements-api.txt "
                   "lub przebuduj kontener api.",
        ) from exc

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{DETECTOR_URL}/api/v1/detect", json=payload)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Detektor anomalii niedostępny ({DETECTOR_URL}): {exc}",
        ) from exc

    return resp.json()


# ---------------------------------------------------------------------------
# GET /fleet/anomalies — per-statek podsumowanie anomalii w oknie
# ---------------------------------------------------------------------------
# Pobiera pozycje wszystkich statków w bbox+czasie, przepuszcza przez detektor,
# redukuje do jednego rekordu per mmsi: {mmsi, anomaly_SCA, anomaly_TA, ...}.
# Dash używa tego do filtrowania mapy floty — zostawia tylko statki które
# faktycznie miały anomalię któregoś z wybranych typów.

@router.get("/fleet/anomalies")
async def get_fleet_anomalies(
    time_from: datetime,
    time_to:   datetime,
    lat_min:   float | None = None,
    lat_max:   float | None = None,
    lon_min:   float | None = None,
    lon_max:   float | None = None,
    limit:     int = Query(default=500_000, ge=1, le=2_000_000),
):
    conditions = ["p.timestamp BETWEEN $1 AND $2"]
    params: list = [time_from, time_to]
    idx = 3
    if lat_min is not None:
        conditions.append(f"p.latitude >= ${idx}"); params.append(lat_min); idx += 1
    if lat_max is not None:
        conditions.append(f"p.latitude <= ${idx}"); params.append(lat_max); idx += 1
    if lon_min is not None:
        conditions.append(f"p.longitude >= ${idx}"); params.append(lon_min); idx += 1
    if lon_max is not None:
        conditions.append(f"p.longitude <= ${idx}"); params.append(lon_max); idx += 1

    where = " AND ".join(conditions)

    sql = f"""
        SELECT
            p.timestamp, p.mmsi, p.latitude, p.longitude,
            p.speed, p.course, p.heading, p.rot,
            v.ship_type, v.type_of_mobile, v.name
        FROM ais_position p
        LEFT JOIN vessel v ON v.mmsi = p.mmsi
        WHERE {where}
        ORDER BY p.mmsi, p.timestamp ASC
        LIMIT ${idx}
    """
    params.append(limit)

    pool = get_pool()
    rows = await pool.fetch(sql, *params)

    columns = [
        "timestamp", "mmsi", "latitude", "longitude",
        "speed", "course", "heading", "rot",
        "ship_type", "type_of_mobile", "name",
    ]
    data = [
        [
            r["timestamp"].isoformat() if r["timestamp"] else None,
            r["mmsi"], r["latitude"], r["longitude"],
            r["speed"], r["course"], r["heading"], r["rot"],
            r["ship_type"], r["type_of_mobile"], r["name"],
        ]
        for r in rows
    ]

    if not data:
        return []

    payload = {"columns": columns, "data": data}

    try:
        import httpx
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="Brak biblioteki httpx — zainstaluj requirements-api.txt "
                   "lub przebuduj kontener api.",
        ) from exc

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{DETECTOR_URL}/api/v1/detect", json=payload)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Detektor anomalii niedostępny ({DETECTOR_URL}): {exc}",
        ) from exc

    detected = resp.json()
    out_cols = detected["columns"]
    out_rows = detected["data"]

    # Agregacja per mmsi
    mmsi_idx = out_cols.index("mmsi")
    anomaly_cols = {
        "SCA":  out_cols.index("anomaly_SCA")  if "anomaly_SCA"  in out_cols else None,
        "TA":   out_cols.index("anomaly_TA")   if "anomaly_TA"   in out_cols else None,
        "POS":  out_cols.index("anomaly_POS")  if "anomaly_POS"  in out_cols else None,
        "DAT":  out_cols.index("anomaly_DAT")  if "anomaly_DAT"  in out_cols else None,
        "LAND": out_cols.index("anomaly_LAND") if "anomaly_LAND" in out_cols else None,
    }
    is_buoy_idx = out_cols.index("is_buoy") if "is_buoy" in out_cols else None

    # Agregacja: boje/stacje bazowe nie są odrzucane — dla LAND to ground-truth.
    # Flaga is_buoy trafia do odpowiedzi, żeby klient mógł je oznaczyć osobno.
    summary: dict[int, dict] = {}
    for row in out_rows:
        mmsi = row[mmsi_idx]
        if mmsi is None:
            continue
        is_buoy = bool(row[is_buoy_idx]) if is_buoy_idx is not None else False
        entry = summary.setdefault(mmsi, {
            "mmsi": mmsi,
            "is_buoy": is_buoy,
            "anomaly_SCA":  False, "anomaly_TA":   False,
            "anomaly_POS":  False, "anomaly_DAT":  False,
            "anomaly_LAND": False,
            "anomaly_count": 0,
        })
        # Jeden rekord po MMSI: is_buoy zostaje True jeśli którykolwiek wiersz tak miał
        entry["is_buoy"] = entry["is_buoy"] or is_buoy
        any_this_row = False
        for code, col_idx in anomaly_cols.items():
            if col_idx is not None and bool(row[col_idx]):
                entry[f"anomaly_{code}"] = True
                any_this_row = True
        if any_this_row:
            entry["anomaly_count"] += 1

    # Zwracamy tylko MMSI, które mają przynajmniej jedną anomalię któregokolwiek typu
    return [e for e in summary.values() if e["anomaly_count"] > 0]


@router.get("/ship-types")
async def get_ship_types():
    """Zwraca listę typów statków obecnych w bazie."""
    sql = """
        SELECT ship_type, COUNT(*) AS vessel_count
        FROM vessel
        WHERE ship_type IS NOT NULL
        GROUP BY ship_type
        ORDER BY vessel_count DESC
    """
    pool = get_pool()
    rows = await pool.fetch(sql)
    return [{"ship_type": r["ship_type"], "vessel_count": r["vessel_count"]} for r in rows]
