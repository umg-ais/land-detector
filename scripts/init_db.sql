-- Inicjalizacja bazy danych AIS dla TimescaleDB.
-- Uruchamiane automatycznie przy pierwszym starcie kontenera
-- (podmontowane jako /docker-entrypoint-initdb.d/01_init.sql).

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- ── Dane identyfikacyjne statku (prawie niezmienne) ────────────────────────────
CREATE TABLE IF NOT EXISTS vessel (
    mmsi            BIGINT PRIMARY KEY,
    name            TEXT,
    ship_type       TEXT,
    type_of_mobile  TEXT,
    -- Tożsamość
    imo             BIGINT,
    callsign        TEXT,
    -- Wymiary fizyczne (potrzebne do TA: minimalny promień skrętu = f(długość))
    length          SMALLINT,   -- [m]
    width           SMALLINT,   -- [m]
    -- Offset GPS od dziobu/rufy/burt (kompensacja pozycji przy dużej prędkości)
    size_a          SMALLINT,   -- [m] od GPS do dziobu
    size_b          SMALLINT,   -- [m] od GPS do rufy
    size_c          SMALLINT,   -- [m] od GPS do prawej burty
    size_d          SMALLINT,   -- [m] od GPS do lewej burty
    -- Jakość pozycji
    type_of_position_fixing_device TEXT,
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

-- ── Dane rejsu (Slowly Changing Dimension) ────────────────────────────────────
-- Nowy rekord wstawiany gdy którekolwiek pole zmieni się względem poprzedniego.
-- Stan rejsu w chwili T: SELECT ... WHERE mmsi=$1 AND started_at <= T ORDER BY started_at DESC LIMIT 1
CREATE TABLE IF NOT EXISTS voyage (
    id          BIGSERIAL    PRIMARY KEY,
    mmsi        BIGINT       NOT NULL,
    started_at  TIMESTAMPTZ  NOT NULL,   -- timestamp pierwszej wiadomości w tym stanie
    nav_status  TEXT,                    -- status nawigacyjny (np. "Under way using engine")
    draught     REAL,                    -- zanurzenie [m]
    destination TEXT,                    -- deklarowany cel podróży
    eta         TEXT,                    -- szacowany czas przybycia (format AIS: MMDDHHMM)
    cargo_type  TEXT                     -- typ ładunku
);

CREATE INDEX IF NOT EXISTS idx_voyage_mmsi_time
    ON voyage (mmsi, started_at DESC);

-- ── Główna tabela pozycji AIS (per wiadomość dynamiczna) ─────────────────────
-- mmsi odnosi się do vessel(mmsi), ale bez FK — hypertable nie wspiera FK dobrze
CREATE TABLE IF NOT EXISTS ais_position (
    timestamp   TIMESTAMPTZ  NOT NULL,
    mmsi        BIGINT       NOT NULL,
    latitude    REAL         NOT NULL,
    longitude   REAL         NOT NULL,
    speed       REAL,                    -- SOG [węzły]
    course      REAL,                    -- COG [°]
    heading     REAL,
    rot         REAL,                    -- Rate of Turn [°/min]; ±127 = sentinel (brak danych)
    data_source_id INTEGER   NOT NULL
);

-- Hypertable: partycjonowanie po czasie, 1-dniowe chunki
SELECT create_hypertable('ais_position', 'timestamp',
    chunk_time_interval => INTERVAL '1 day',
    if_not_exists => TRUE
);

-- Indeksy dla typowych zapytań
CREATE INDEX IF NOT EXISTS idx_ais_mmsi_time
    ON ais_position (mmsi, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_ais_time_lat_lon
    ON ais_position (timestamp DESC, latitude, longitude);

-- ── Śledzenie źródeł danych ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS data_source (
    id          SERIAL PRIMARY KEY,
    filename    TEXT NOT NULL,
    uploaded_by TEXT,
    uploaded_at TIMESTAMPTZ DEFAULT NOW(),
    row_count   INTEGER,
    params      JSONB
);
