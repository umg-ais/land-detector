# AIS Anomaly Explorer

System wykrywania anomalii w danych AIS (Automatic Identification System) dotyczących ruchu morskiego statków.

Projekt badawczo-wdrożeniowy realizowany przez:
- **Uniwersytet Morski w Gdyni** (lider)
- **TASK** — Trójmiejska Akademicka Sieć Komputerowa
- **Politechnika Gdańska**

Docelowe środowisko wdrożeniowe: platforma **CAISE** (TASK), stos: **Python + Kubernetes**.

---

## Uruchomienie

### Wymagania

```bash
pip install -r requirements.txt
```

### Baza danych + API (Docker)

```bash
# Uruchom TimescaleDB i API
docker compose up -d

# Załaduj dane do bazy
python scripts/ingest_csv.py data/processed/

# API dostępne pod http://localhost:8000
# Dokumentacja: http://localhost:8000/docs
```

### Aplikacja Dash

```bash
python app_dash.py
# → http://localhost:8050
```

### Preprocessing danych DMA

```bash
# 2 godziny, wody duńskie, tylko Class A
python scripts/preprocess_dma.py \
    --zip aisdk-2025-02-27.zip \
    --hours 2 \
    --area denmark \
    --vessel classA

# Pełny dzień, ograniczony do 100 000 wierszy
python scripts/preprocess_dma.py \
    --zip aisdk-2025-02-27.zip \
    --rows 100000 \
    --area denmark

# Dostępne obszary: gdansk | baltic | denmark | all
# Dostępne typy statków: classA | all
```

Przetworzone pliki CSV trafiają do `data/processed/` — można je wczytać do bazy (`scripts/ingest_csv.py`) lub bezpośrednio w aplikacji Dash (upload CSV).

### Aplikacja Streamlit (zarchiwizowana)

```bash
streamlit run app_streamlit.py
# → http://localhost:8501
```

	---

## Źródła danych

### Dane DMA (Danish Maritime Authority)

Surowe dane AIS z wód duńskich (lon ≈ 8–16°E, lat ≈ 54–58°N):
- Format: CSV w ZIP, ~3 GB/dzień po rozpakowaniu
- Przed użyciem: uruchom `scripts/preprocess_dma.py`
[http://aisdata.ais.dk/]

### Dane DTU (Politechnika Duńska)

Zbiór badawczy z oznakowanymi anomaliami, format Python pickle.
Wczytywany przez opcję „Upload pickle (DTU)" w aplikacji.

### Dane syntetyczne

Wbudowany generator (3 statki, w tym jeden z anomalią) — dostępny od razu bez żadnych plików.

Kolumny kluczowe po normalizacji: `timestamp`, `mmsi`, `latitude`, `longitude`,
`speed` (SOG), `course` (COG), `ship_type`, `name`.

---

## Funkcje aplikacji

| Zakładka | Opis |
|----------|------|
| 🗺 Mapa | Trajektorie statków na mapie Plotly Mapbox; selekcja statków z kolorowymi znacznikami |
| ▶ Animacja | Odtwarzanie ruchu statków w czasie; przycisk Play, suwak timeline, regulacja prędkości i długości śladu |
| 📈 Szeregi czasowe | SOG i COG w czasie dla wybranego statku |
| 📊 Statystyki statków | Tabela metryk per MMSI, eksport CSV |
| 📋 Dane | Podgląd i filtrowanie surowych danych |

Panel boczny zawiera filtry wspólne dla wszystkich zakładek: typ statku, zakres czasu, max liczba statków, downsampling punktów per trajektoria.

---

## Taksonomia anomalii

| Typ | Skrót | Opis |
|-----|-------|------|
| Speed & Course Anomaly | SCA | Gwałtowna zmiana SOG i COG jednocześnie (> μ±3σ w siatce) |
| Turning Anomaly | TA | Ostry skręt przy v > 2 kn, promień < 1/(2×długość statku) |
| Loitering Anomaly | LA | Kręcenie się bez celu przy v ≤ 2 kn; wzorce: pętla, zygzak, nawroty |
| Positional | — | Odchylenie od wyznaczonych tras (> ±3σ od osi trasy) |
| Spoofing / Complex | — | Fałszywe dane AIS, celowe wyłączenie transpondera |
| Data-related | — | Braki transmisji (luki > 2h lub > 5 km), błędne wartości |

---

## Struktura projektu

```
app_dash.py                 — aplikacja Dash (aktywna)
app_streamlit.py            — aplikacja Streamlit (zarchiwizowana)
docker-compose.yml          — TimescaleDB + API (lokalne środowisko)
Dockerfile.api              — kontener API
scripts/
  preprocess_dma.py         — preprocessing ZIP→CSV
  ingest_csv.py             — batch ingestion CSV→TimescaleDB
  init_db.sql               — schemat bazy danych (hypertable + indeksy)
src/
  api/
    main.py                 — FastAPI app
    routes.py               — endpointy: /positions, /vessels, /ship-types
    database.py             — pula połączeń asyncpg
    models.py               — schematy Pydantic
  data/
    loader.py               — wczytywanie CSV, pickle, danych syntetycznych
    aggregator.py           — agregacja i downsampling przed wizualizacją
  viz/
    map.py                  — mapy Plotly Mapbox, wykresy, animacja trajektorii
data/
  processed/                — przetworzone pliki CSV (po preprocessingu)
doc/                        — literatura i linki
```

---

## Architektura docelowa

```
Źródła danych
  DMA (batch CSV/ZIP, ~3 GB/dzień)
  Strumień AIS — Kafka/NATS (przyszłość)
        │
        ▼
  Serwis preprocessingu
        │
        ▼
  Magazyn danych AIS
  (szeregowa baza czasoprzestrzenna, np. TimescaleDB)
        │
        ▼
  Feature Engineering Service
  (ROT, krzywizna, przyspieszenie, odchylenia σ)
        │
   ┌────┼────┐
   ▼    ▼    ▼
 SCA   TA   LA  ...   ← serwisy detekcji anomalii (z cache Redis)
   └────┼────┘
        ▼
  API Gateway / BFF
        │
        ▼
  Frontend (Dash)          Monitoring (Grafana + TimescaleDB)
```

Kluczowe decyzje projektowe:
- **Feature Engineering Service** — wspólna warstwa cech, unika powielania obliczeń między detektorami
- **Cache per serwis** — Redis zewnętrzny, działa przy wielu replikach K8s
- **API Gateway / BFF** — frontend nie odpytuje bezpośrednio N serwisów
- **TimescaleDB** jako magazyn w fazie 1; S3+Parquet rozważany przy ograniczeniach wydajnościowych
- **Kafka/NATS** zaplanowane od początku; preprocessing zaprojektowany jako pipeline gotowy na podpięcie brokera

---

## Decyzja: Dash zamiast Streamlit

Streamlit wykonuje pełny rerun skryptu przy każdej interakcji użytkownika. Skutkuje to restartem animacji, przerenderowaniem mapy przy zmianie pobliskiego filtra i koniecznością obejść z `session_state`.

Dash używa modelu callbacków (`Input → Output`): tylko komponenty bezpośrednio zależne od zmienionego widgeta są aktualizowane. Animacja, mapa i wykresy mają niezależne cykle życia — zmiana suwaka prędkości nie resetuje odtwarzanej animacji.

`app_streamlit.py` pozostaje do porównań i szybkiego prototypowania jednorazowych analiz.

---

## Planowane komponenty

- `src/features/` — inżynieria cech (krzywizna, ROT, przyspieszenie)
- `src/detection/` — algorytmy detekcji anomalii (SCA, TA, LA, …)
- `tests/` — testy jednostkowe
- Integracja z rzeczywistym strumieniem AIS (Kafka/NATS)
- Manifesty Kubernetes / Helm chart
