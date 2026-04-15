# Kontekst projektu dla Claude Code

## Czym jest ten projekt

System wykrywania anomalii w danych AIS (Automatic Identification System) dotyczących ruchu morskiego statków. Projekt badawczo-wdrożeniowy realizowany przez:

- **Uniwersytet Morski w Gdyni** (lider)
- **TASK** — Trójmiejska Akademicka Sieć Komputerowa
- **Politechnika Gdańska**

Docelowo aplikacja ma być wdrożona w chmurze **CASE** (środowisko rozwijane przez TASK), preferowany stos: **Python + Kubernetes**.

## Aktualny etap

Etap eksploracji danych i budowy narzędzia wizualizacyjnego. Algorytmy detekcji anomalii i wdrożenie chmurowe są w fazie projektowania.

## Taksonomia anomalii (z literatury)

| Typ | Skrót | Opis |
|-----|-------|------|
| Speed & Course Anomaly | SCA | Gwałtowna zmiana SOG i COG jednocześnie (> μ±3σ w siatce) |
| Turning Anomaly | TA | Ostry skręt przy v > 2 kn, promień < 1/(2×długość statku) |
| Loitering Anomaly | LA | Kręcenie się bez celu przy v ≤ 2 kn; wzorce: pętla, zygzak, nawroty |
| Positional | — | Odchylenie od wyznaczonych tras (> ±3σ od osi trasy) |
| Spoofing / Complex | — | Fałszywe dane AIS, celowe wyłączenie transpondera |
| Data-related | — | Braki transmisji (luki > 2h lub > 5 km), błędne wartości |

## Docelowa architektura systemu

```
Źródła danych
  DMA (batch CSV/ZIP, ~3 GB/dzień)
  Strumień AIS — Kafka/NATS (przyszłość)
        │
        ▼
  Preprocessing → AIS Data Store (TimescaleDB / S3+Parquet)
                        │
                        ▼
              Feature Engineering Service
              (krzywizna, ROT, przyspieszenie)
                        │
                        ▼
        ┌───────────────┼───────────────┐
      SCA svc        TA svc         LA svc ...
      ▪ cache        ▪ cache        ▪ cache
        └───────────────┼───────────────┘
                        ▼
                 API Gateway / BFF
                        │
                        ▼
                  Frontend (Dash)
```

**Kluczowe decyzje projektowe:**
- **Feature Engineering Service** — wspólna warstwa cech dla wszystkich serwisów anomalii (unika powielania obliczeń)
- **Cache per serwis** — Redis (zewnętrzny, nie in-memory) żeby działał przy wielu replikach K8s
- **API Gateway / BFF** — frontend nie komunikuje się bezpośrednio z N serwisami
- **Kafka/NATS** zaplanowane od początku, ale na razie batch; preprocessing zaprojektowany jako pipeline który można podpiąć pod brokera
- **Storage: TimescaleDB** — zaimplementowane (Docker Compose + init_db.sql); jeśli pojawią się ograniczenia wydajnościowe, rozważyć S3+Parquet jako archiwum (tiered storage)
- **REST API (FastAPI)** — `/api/v1/positions` z łączalnymi filtrami (MMSI, typ statku, bbox, czas); format odpowiedzi orient=split kompatybilny z Dash `dcc.Store`

## Dane

Główne źródło: **DMA** (Danish Maritime Authority) — dane AIS z wód duńskich.
- Format surowy: CSV w ZIP (~3 GB/dzień)
- Format przetworzony: CSV w `data/processed/` (po uruchomieniu `scripts/preprocess_dma.py`)
- Kolumny kluczowe: `timestamp`, `mmsi`, `latitude`, `longitude`, `speed` (SOG), `course` (COG), `ship_type`, `name`

Drugorzędne źródło: **DTU** — zbiór badawczy z oznakowanymi anomaliami w formacie pickle.

Dane z DMA obejmują **wyłącznie wody duńskie** (lon ≈ 8–16°E, lat ≈ 54–58°N). Gdańsk (lon ~18–19°E) leży poza tym zasięgiem.

## Struktura kodu

```
src/data/loader.py        — wczytywanie danych (CSV, pickle, syntetyczne)
src/data/aggregator.py    — agregacja/downsampling przed wizualizacją
src/viz/map.py            — mapa Plotly Mapbox + wykresy Plotly + animacja (snapshot_map)
src/api/main.py           — FastAPI (REST API do TimescaleDB)
src/api/routes.py         — endpointy: /positions, /vessels, /ship-types
src/api/database.py       — pula połączeń asyncpg
src/api/models.py         — schematy Pydantic
app_dash.py               — aplikacja Dash (aktywna)
app_streamlit.py          — aplikacja Streamlit (zarchiwizowana)
scripts/preprocess_dma.py — preprocessing ZIP→CSV
scripts/ingest_csv.py     — batch ingestion CSV→TimescaleDB
scripts/init_db.sql       — schemat bazy danych (hypertable + indeksy)
docker-compose.yml        — TimescaleDB + API (lokalne środowisko)
Dockerfile.api            — kontener API (FastAPI + uvicorn)
```

## Decyzja: Dash zamiast Streamlit

Streamlit wykonuje pełny rerun skryptu przy każdej interakcji użytkownika. Powoduje to:
- restart animacji przy zmianie dowolnego widgeta
- przerenderowanie mapy przy zmianie filtra obok niej
- konieczność hacków z `session_state` i `st.cache_data`

Dash używa modelu callbacków: `Input → Output`. Tylko komponenty zależne od zmienionego
widgeta są aktualizowane. Animacja, mapa i inne wykresy mają niezależne cykle życia.

Streamlit pozostaje jako `app_streamlit.py` do porównań i szybkiego prototypowania.

## Konwencje

- Nazwy kolumn zawsze **małe litery** po normalizacji (`_normalize_columns` w `loader.py`)
- Aliasy: `SOG→speed`, `COG→course`, `LAT→latitude`, `LON→longitude`
- Dane syntetyczne (do testów bez plików) generuje `load_sample()` w `loader.py`
- W Dash dane przechowywane w `dcc.Store` (JSON orient=split); deserializacja przez `_df_from_store()`

## Czego jeszcze nie ma (planowane)

- `src/features/` — inżynieria cech (krzywizna, ROT, przyspieszenie)
- `src/detection/` — algorytmy detekcji anomalii
- Testy jednostkowe w `tests/`
- Integracja Dash z API (nowe źródło danych "Baza danych" obok CSV/pickle/sample)
- Integracja z rzeczywistym strumieniem AIS (Kafka/NATS)
- Manifesty Kubernetes / Helm chart

## Preferencje techniczne

- Unikać nadmiernej abstrakcji — projekt jest na wczesnym etapie
- Nie tworzyć plików konfiguracyjnych (YAML, TOML) jeśli nie są potrzebne
- Frontend: **Dash** (Plotly Dash) + dash-bootstrap-components; nie wprowadzać React/JS
- Komentarze i komunikaty w aplikacji po **polsku**, kod (zmienne, funkcje) po **angielsku**
- Dash do eksploracji anomalii; Grafana rozważana w przyszłości jeśli pojawi się potrzeba operacyjnego monitoringu 24/7
