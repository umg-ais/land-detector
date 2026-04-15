"""
AIS Anomaly Explorer — dashboard Dash (v2)
"""

import io
import json
from collections import defaultdict
from datetime import datetime, timezone, timedelta

import dash
from dash import Patch, dcc, html, Input, Output, State, ctx, no_update
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
import requests

API_BASE = "http://localhost:8000/api/v1"

DEFAULT_LAT_MIN, DEFAULT_LAT_MAX = 54.0, 58.0
DEFAULT_LON_MIN, DEFAULT_LON_MAX = 8.0, 16.0
DEFAULT_DURATION_MIN = 15   # domyślne okno floty w minutach

ANOMALY_OPTIONS = [
    {"label": "SCA — Speed & Course", "value": "SCA"},
    {"label": "TA — Turning",         "value": "TA"},
    {"label": "LA — Loitering",       "value": "LA",  "disabled": True},
    {"label": "POS — Positional",     "value": "POS"},
    {"label": "Spoofing",             "value": "SPF", "disabled": True},
    {"label": "DAT — Data-related",   "value": "DAT"},
    {"label": "LAND — pozycja na lądzie", "value": "LAND"},
]

# Mapowanie kodu anomalii na nazwę kolumny w DataFrame zwracanym przez detektor.
ANOMALY_COL = {
    "SCA":  "anomaly_SCA",
    "TA":   "anomaly_TA",
    "POS":  "anomaly_POS",
    "DAT":  "anomaly_DAT",
    "LAND": "anomaly_LAND",
}
ANOMALY_COLOR = "#FF1744"  # kolor markerów anomalii (mocna czerwień)

DURATION_OPTIONS = [
    {"label": "15 minut",  "value": 15},
    {"label": "30 minut",  "value": 30},
    {"label": "1 godzina", "value": 60},
    {"label": "2 godziny", "value": 120},
]

# ── Kolory wg typu statku ──────────────────────────────────────────────────────

def _hex_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _vessel_color(ship_type: str | None) -> str:
    if not ship_type:
        return "#9E9E9E"
    st = ship_type.strip().lower()
    if "military" in st:
        return "#6B8E23"   # oliwkowa zieleń
    if any(x in st for x in ("pleasure", "sailing", "yacht", "recreation")):
        return "#DAA520"   # złoty
    if any(x in st for x in ("search", "rescue", "sar", "pilot", "law")):
        return "#FF8C00"   # pomarańczowy
    if "fishing" in st:
        return "#8B6914"   # brąz
    if any(x in st for x in ("undefined", "other", "unknown")):
        return "#9E9E9E"   # szary
    # Statki ogólnomorskie — odcienie niebieskiego wg podtypu
    if "passenger" in st or "ferry" in st or "hsc" in st:
        return "#00CED1"   # turkus
    if "tanker" in st:
        return "#1565C0"   # ciemny niebieski
    if "tug" in st or "supply" in st or "tender" in st:
        return "#42A5F5"   # jasny niebieski
    if "cargo" in st:
        return "#1E90FF"   # dodger blue
    return "#4682B4"       # steel blue (domyślny morski)

# ── Prędkość z pozycji GPS ─────────────────────────────────────────────────────

def _haversine_speed(df: pd.DataFrame) -> pd.Series:
    """Prędkość [kn] wyliczona z kolejnych pozycji GPS (haversine)."""
    R_nm = 3440.065  # promień Ziemi w milach morskich
    lat = np.radians(df["latitude"].values)
    lon = np.radians(df["longitude"].values)
    dlat = np.diff(lat)
    dlon = np.diff(lon)
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2)
    dist_nm = 2 * R_nm * np.arcsin(np.sqrt(a.clip(0, 1)))
    dt_h = df["timestamp"].diff().dt.total_seconds().iloc[1:].values / 3600
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt_h > 0, dist_nm / dt_h, np.nan)
    speed[speed > 60] = np.nan  # odfiltruj wartości nierealne (> 60 kn)
    return pd.Series(np.concatenate([[np.nan], speed]), index=df.index)


# ── API ────────────────────────────────────────────────────────────────────────

def _api_get(path: str, params: dict):
    try:
        clean = {k: v for k, v in params.items() if v is not None}
        r = requests.get(f"{API_BASE}{path}", params=clean, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def _time_range(center_epoch: int, duration_min: int) -> tuple[str, str]:
    center = datetime.fromtimestamp(int(center_epoch), tz=timezone.utc)
    half = timedelta(minutes=int(duration_min) / 2)
    return (center - half).isoformat(), (center + half).isoformat()


def _load_fleet(time_from, time_to, lat_min, lat_max, lon_min, lon_max) -> list | None:
    return _api_get("/fleet", dict(
        time_from=time_from, time_to=time_to,
        lat_min=lat_min, lat_max=lat_max,
        lon_min=lon_min, lon_max=lon_max,
    ))


def _load_vessel(
    mmsi: int, time_from: str, time_to: str,
    anomalies: bool = False,
) -> pd.DataFrame | None:
    """
    Pobiera trajektorię statku. Gdy anomalies=True, używa endpointu
    /positions/anomalies (główne API → detector) i wzbogaca DF o kolumny
    anomaly_SCA, anomaly_TA, anomaly_POS, anomaly_DAT, anomaly_any.
    """
    path = "/positions/anomalies" if anomalies else "/positions"
    data = _api_get(path, dict(mmsi=mmsi, time_from=time_from, time_to=time_to, limit=100_000))
    if not data:
        return None
    df = pd.read_json(
        io.StringIO(json.dumps({"columns": data["columns"], "data": data["data"]})),
        orient="split",
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)

# ── Mapy ──────────────────────────────────────────────────────────────────────

def _mapbox_layout(lat, lon, zoom, uirevision):
    return dict(
        mapbox={"style": "open-street-map", "center": {"lat": lat, "lon": lon}, "zoom": zoom},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        uirevision=uirevision,
        showlegend=False,
    )


def _relay_viewport(relay, default_lat=56.0, default_lon=12.0, default_zoom=5):
    if not relay:
        return default_lat, default_lon, default_zoom
    center = relay.get("mapbox.center", {"lat": default_lat, "lon": default_lon})
    zoom = relay.get("mapbox.zoom", default_zoom)
    return center["lat"], center["lon"], zoom


EMPTY_MAP = go.Figure().update_layout(**_mapbox_layout(56, 12, 5, "static"))


def build_fleet_map(
    fleet: list[dict], relay: dict | None,
    ship_type_filter: list | None = None,
) -> go.Figure:
    items = fleet
    if ship_type_filter:
        items = [v for v in items if v.get("ship_type") in ship_type_filter]

    if not items:
        lat, lon, zoom = _relay_viewport(relay)
        return go.Figure().update_layout(**_mapbox_layout(lat, lon, zoom, "fleet"))

    # Grupowanie po kolorze (jeden segment+marker trace na kolor)
    groups: dict[str, dict] = defaultdict(
        lambda: {"seg_lats": [], "seg_lons": [], "mk_lats": [], "mk_lons": [], "cd": []}
    )
    for v in items:
        color = _vessel_color(v.get("ship_type"))
        g = groups[color]
        g["seg_lats"] += [v["first_lat"], v["last_lat"], None]
        g["seg_lons"] += [v["first_lon"], v["last_lon"], None]
        g["mk_lats"].append(v["last_lat"])
        g["mk_lons"].append(v["last_lon"])
        g["cd"].append([v["mmsi"], v.get("name") or "—", v.get("ship_type") or "—", v["point_count"]])

    traces = []
    for color, g in groups.items():
        traces.append(go.Scattermapbox(
            lat=g["seg_lats"], lon=g["seg_lons"], mode="lines",
            line={"width": 1.5, "color": _hex_rgba(color, 0.45)},
            hoverinfo="skip", showlegend=False,
        ))
        traces.append(go.Scattermapbox(
            lat=g["mk_lats"], lon=g["mk_lons"], mode="markers",
            marker={"size": 9, "color": color, "opacity": 0.9},
            customdata=g["cd"],
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "MMSI: %{customdata[0]}<br>"
                "Typ: %{customdata[2]}<br>"
                "Pomiary: %{customdata[3]}"
                "<extra></extra>"
            ),
            showlegend=False,
        ))

    fig = go.Figure(traces)
    lat, lon, zoom = _relay_viewport(relay)
    fig.update_layout(**_mapbox_layout(lat, lon, zoom, "fleet"))
    return fig


def _anomaly_mask(df: pd.DataFrame, anomaly_types: list | None) -> pd.Series:
    """Zwraca maskę wierszy, które są anomalią w którymś z wybranych typów."""
    if not anomaly_types:
        return pd.Series(False, index=df.index)
    mask = pd.Series(False, index=df.index)
    for t in anomaly_types:
        col = ANOMALY_COL.get(t)
        if col and col in df.columns:
            mask = mask | df[col].fillna(False).astype(bool)
    return mask


def _anomaly_hover_labels(df: pd.DataFrame, anomaly_types: list | None) -> list[str]:
    """Dla każdego wiersza zwraca etykietę typów anomalii (np. 'SCA, TA')."""
    labels = []
    for _, row in df.iterrows():
        tags = [t for t in (anomaly_types or [])
                if ANOMALY_COL.get(t) in df.columns and bool(row.get(ANOMALY_COL[t], False))]
        labels.append(", ".join(tags) if tags else "")
    return labels


def build_vessel_map(
    df: pd.DataFrame,
    relay: dict | None,
    anomaly_types: list | None = None,
) -> go.Figure:
    """
    Trajektoria statku. Indeksy trace:
      0 — trajektoria (linie + markery)
      1 — start/koniec
      2 — hover highlight (sync z wykresem)
      3 — markery anomalii (puste jeśli anomaly_types=None)
    """
    n = len(df)
    center_lat = float(df["latitude"].mean())
    center_lon = float(df["longitude"].mean())
    lat, lon, zoom = _relay_viewport(relay, center_lat, center_lon, 7)

    # Markery anomalii
    mask = _anomaly_mask(df, anomaly_types)
    if mask.any():
        a_df = df[mask]
        a_tags = [lbl for lbl, m in zip(_anomaly_hover_labels(df, anomaly_types), mask) if m]
        a_lat = a_df["latitude"].tolist()
        a_lon = a_df["longitude"].tolist()
        a_cd  = list(zip(
            a_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist(),
            a_tags,
        ))
    else:
        a_lat, a_lon, a_cd = [], [], []

    fig = go.Figure([
        # 0: trajektoria
        go.Scattermapbox(
            lat=df["latitude"], lon=df["longitude"],
            mode="lines+markers",
            marker={"size": 6, "color": list(range(n)), "colorscale": "Plasma", "opacity": 0.85},
            line={"width": 2, "color": "#e07b39"},
            customdata=df[["timestamp", "speed", "course"]].values,
            hovertemplate=(
                "%{customdata[0]|%Y-%m-%d %H:%M:%S} UTC<br>"
                "SOG: %{customdata[1]:.1f} kn &nbsp; COG: %{customdata[2]:.1f}°"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        # 1: start (zielony) i koniec (czerwony)
        go.Scattermapbox(
            lat=[df["latitude"].iloc[0], df["latitude"].iloc[-1]],
            lon=[df["longitude"].iloc[0], df["longitude"].iloc[-1]],
            mode="markers",
            marker={"size": 12, "color": ["green", "red"]},
            hoverinfo="skip", showlegend=False,
        ),
        # 2: hover highlight (pusty — wypełniany przez sync_hover_to_map)
        go.Scattermapbox(
            lat=[], lon=[],
            mode="markers",
            marker={"size": 16, "color": "yellow", "opacity": 0.9,
                    "symbol": "circle", "allowoverlap": True},
            hoverinfo="skip", showlegend=False,
        ),
        # 3: markery anomalii
        go.Scattermapbox(
            lat=a_lat, lon=a_lon,
            mode="markers",
            marker={"size": 14, "color": ANOMALY_COLOR, "opacity": 0.9,
                    "symbol": "circle", "allowoverlap": True},
            customdata=a_cd,
            hovertemplate=(
                "<b>Anomalia: %{customdata[1]}</b><br>"
                "%{customdata[0]} UTC"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
    ])
    fig.update_layout(**_mapbox_layout(lat, lon, zoom, "vessel"))
    return fig

# ── Wykresy analityczne ────────────────────────────────────────────────────────

def build_sog_cog_heading(
    df: pd.DataFrame,
    voyage_df: pd.DataFrame | None = None,
    anomaly_types: list | None = None,
) -> go.Figure:
    gaps = df["timestamp"].diff().dt.total_seconds()

    has_rot = "rot" in df.columns and df["rot"].notna().any()

    # Dynamiczna lista rzędów
    row_titles  = ["SOG [kn]", "COG / Heading [°]"]
    row_heights = [0.38,        0.32              ]
    if has_rot:
        row_titles.append("ROT [°/min]"); row_heights.append(0.22)
    row_titles.append("Transmisje"); row_heights.append(0.08)

    total = sum(row_heights)
    row_heights = [h / total for h in row_heights]

    n_rows = len(row_titles)
    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        row_heights=row_heights,
        vertical_spacing=0.03,
        subplot_titles=row_titles,
    )

    cur_row = 1

    # ── Rząd 1: SOG ──────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["speed"],
        name="SOG (AIS)", line={"color": "#2196F3"}, showlegend=True,
    ), row=cur_row, col=1)

    # Nakładka: markery anomalii (na rzędzie SOG — najbardziej wymowne miejsce)
    anomaly_mask = _anomaly_mask(df, anomaly_types)
    if anomaly_mask.any():
        a_df   = df[anomaly_mask]
        a_tags = [lbl for lbl, m in zip(_anomaly_hover_labels(df, anomaly_types), anomaly_mask) if m]
        fig.add_trace(go.Scatter(
            x=a_df["timestamp"], y=a_df["speed"],
            mode="markers",
            name="Anomalia",
            marker={"size": 11, "color": ANOMALY_COLOR, "symbol": "x",
                    "line": {"width": 2, "color": ANOMALY_COLOR}},
            customdata=a_tags,
            hovertemplate="<b>Anomalia: %{customdata}</b><br>SOG: %{y:.1f} kn<extra></extra>",
            showlegend=True,
        ), row=cur_row, col=1)

    fig.update_yaxes(title_text="kn", row=cur_row, rangemode="tozero")
    cur_row += 1

    # ── Rząd 2: COG + Heading ─────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["course"],
        name="COG", line={"color": "#FF9800"}, showlegend=True,
    ), row=cur_row, col=1)
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["heading"],
        name="Heading", line={"color": "#E91E63", "dash": "dash"}, showlegend=True,
    ), row=cur_row, col=1)
    fig.update_yaxes(title_text="°", row=cur_row, range=[0, 360])
    cur_row += 1

    # ── Rząd 3 (opcjonalny): ROT ──────────────────────────────────────────────
    if has_rot:
        rot = df["rot"].copy()
        rot[rot.abs() >= 127] = np.nan  # sentinele AIS: ±127 = "brak danych ilościowych"
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=rot,
            name="ROT", line={"color": "#9C27B0"}, showlegend=True,
        ), row=cur_row, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color="#ccc", row=cur_row, col=1)
        fig.update_yaxes(title_text="°/min", row=cur_row)
        cur_row += 1

    # ── Ostatni rząd: Transmisje ──────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=[1] * len(df),
        mode="markers",
        marker={"symbol": "line-ns-open", "size": 10,
                "line": {"width": 1.5, "color": "#555"}},
        hovertemplate="%{x|%Y-%m-%d %H:%M:%S} UTC<extra></extra>",
        showlegend=False,
    ), row=cur_row, col=1)

    for i in range(1, len(df)):
        gap_s = gaps.iloc[i]
        if pd.notna(gap_s) and gap_s > 300:
            fig.add_vrect(
                x0=df["timestamp"].iloc[i - 1], x1=df["timestamp"].iloc[i],
                fillcolor="red", opacity=0.15, line_width=0,
                row=cur_row, col=1,
            )
    fig.update_yaxes(visible=False, row=cur_row, range=[0.5, 1.5])

    fig.update_layout(
        margin={"l": 50, "r": 20, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.04, "x": 0, "font": {"size": 11}},
    )
    return fig


def build_stats(
    df: pd.DataFrame,
    selected: dict,
    voyage_df: pd.DataFrame | None = None,
) -> dbc.Table:
    gaps = df["timestamp"].diff().dt.total_seconds()
    duration = df["timestamp"].max() - df["timestamp"].min()
    rows = [
        ("MMSI",            str(selected["mmsi"])),
        ("Nazwa",           selected.get("name") or "—"),
        ("Typ statku",      selected.get("ship_type") or "—"),
        ("Pomiary",         f"{len(df):,}"),
        ("Zakres czasu",    (
            f"{df['timestamp'].min().strftime('%Y-%m-%d %H:%M')} — "
            f"{df['timestamp'].max().strftime('%H:%M')} UTC"
        )),
        ("Czas trwania",    str(duration).split(".")[0]),
        ("SOG śr. / max",   f"{df['speed'].mean():.1f} / {df['speed'].max():.1f} kn"),
        ("Największa luka", f"{gaps.max() / 60:.1f} min" if pd.notna(gaps.max()) else "—"),
        ("Luki > 5 min",    str(int((gaps > 300).sum()))),
    ]

    # Dane z ostatniego rekordu voyage (aktualny stan rejsu)
    if voyage_df is not None and not voyage_df.empty:
        last = voyage_df.sort_values("started_at").iloc[-1]
        for label, col in [
            ("Status nawigacyjny", "nav_status"),
            ("Cel podróży",        "destination"),
            ("ETA",                "eta"),
            ("Typ ładunku",        "cargo_type"),
            ("Zanurzenie",         "draught"),
        ]:
            val = last.get(col)
            if val is not None and str(val).strip():
                display = f"{val:.1f} m" if col == "draught" else str(val)
                rows.append((label, display))

    return dbc.Table(
        [html.Tbody([html.Tr([html.Th(k, style={"width": "40%"}), html.Td(v)]) for k, v in rows])],
        bordered=True, striped=True, size="sm", className="mb-0",
    )

# ── Layout ─────────────────────────────────────────────────────────────────────

offcanvas_filters = dbc.Offcanvas([

    html.Label("Okno floty", className="form-label fw-semibold small"),
    dcc.Dropdown(id="dropdown-duration", options=DURATION_OPTIONS,
                 value=DEFAULT_DURATION_MIN, clearable=False, className="mb-3"),

    html.Hr(className="my-2"),

    html.Label("Obszar geograficzny", className="form-label fw-semibold small"),
    html.Small("Bbox aktualizuje się podczas przesuwania mapy.",
               className="text-muted d-block mb-1"),
    dbc.Row([
        dbc.Col(dbc.Input(id="input-lat-min", placeholder="lat min", type="number",
                          size="sm", value=DEFAULT_LAT_MIN), width=6),
        dbc.Col(dbc.Input(id="input-lat-max", placeholder="lat max", type="number",
                          size="sm", value=DEFAULT_LAT_MAX), width=6),
    ], className="g-1 mb-1"),
    dbc.Row([
        dbc.Col(dbc.Input(id="input-lon-min", placeholder="lon min", type="number",
                          size="sm", value=DEFAULT_LON_MIN), width=6),
        dbc.Col(dbc.Input(id="input-lon-max", placeholder="lon max", type="number",
                          size="sm", value=DEFAULT_LON_MAX), width=6),
    ], className="g-1 mb-3"),

    html.Hr(className="my-2"),

    html.Label("Szukaj statku", className="form-label fw-semibold small"),
    dcc.Dropdown(id="dropdown-vessel-search",
                 placeholder="Nazwa lub MMSI…",
                 searchable=True, clearable=True, options=[],
                 className="mb-2"),
    html.Label("Typ statku", className="form-label fw-semibold small"),
    dcc.Dropdown(id="dropdown-ship-type-filter", placeholder="Wszystkie typy",
                 multi=True, options=[], className="mb-3"),

    html.Hr(className="my-2"),

    html.Label("Anomalie", className="form-label fw-semibold small"),
    dbc.Checklist(id="checklist-anomalies", options=ANOMALY_OPTIONS,
                  value=[], className="mb-3 small"),

    html.Hr(className="my-2"),

    dbc.Button("Załaduj dane", id="btn-load", color="primary", className="w-100"),

], id="offcanvas-filters", title="Filtry", is_open=False,
   placement="start", style={"width": "320px"})


app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "AIS Anomaly Explorer"

app.layout = html.Div([

    # ── Pasek nagłówka ────────────────────────────────────────────────────────
    html.Div([
        dbc.Button("☰ Filtry", id="btn-toggle-filters", color="light", size="sm", className="me-3"),
        html.Span("AIS Anomaly Explorer", className="fw-bold fs-5 me-3 text-nowrap"),
        dbc.Button("▶", id="btn-play-pause", color="outline-primary", size="sm",
                   className="me-2", n_clicks=0,
                   style={"minWidth": "36px", "fontFamily": "monospace"}),
        html.Small(id="span-ts-min", className="text-muted me-1",
                   style={"fontSize": "0.65rem", "whiteSpace": "nowrap"}),
        html.Div(
            dcc.Slider(
                id="slider-vessel-center",
                min=0, max=int(2e9), value=int(1.75e9),
                step=60, marks=None,
                updatemode="mouseup",
                tooltip={"placement": "bottom", "always_visible": False},
            ),
            style={"flex": 1, "minWidth": 0},
        ),
        html.Small(id="span-ts-max", className="text-muted ms-1",
                   style={"fontSize": "0.65rem", "whiteSpace": "nowrap"}),
        html.Span(id="span-vessel-center-label",
                  className="text-primary small ms-2 text-nowrap",
                  style={"minWidth": "135px"}),
        dcc.Loading(
            html.Div(id="div-status", className="text-muted small d-inline ms-3"),
            type="circle", color="#1a5fa8",
        ),
    ], className="d-flex align-items-center px-3 py-2 border-bottom bg-white",
       style={"height": "50px", "flexShrink": 0}),

    # ── Baner wybranego statku ────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Span(id="span-vessel-info",
                      className="small fw-semibold me-3 text-nowrap"),
            html.Span("Godziny wstecz:", className="small fw-semibold me-2 text-nowrap"),
            html.Div(
                dcc.Slider(
                    id="slider-vessel-hours",
                    min=1, max=168, value=24, step=1,
                    marks={1: "1h", 6: "6h", 24: "24h",
                           48: "48h", 72: "72h", 168: "7d"},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
                style={"flex": 1, "minWidth": 0},
            ),
            dbc.Button("Wróć do floty", id="btn-back", color="secondary",
                       size="sm", className="ms-3", n_clicks=0),
        ], className="d-flex align-items-center px-3",
           style={"height": "44px", "background": "#e3f2fd"}),
    ], id="div-vessel-banner", style={"display": "none", "flexShrink": 0,
                                       "borderBottom": "1px solid #dee2e6"}),

    # ── Mapa (wypełnia pozostałą przestrzeń) ──────────────────────────────────
    html.Div(
        dcc.Graph(
            id="map",
            figure=EMPTY_MAP,
            style={"height": "100%", "flex": 1},
            config={"scrollZoom": True, "responsive": True,
                    "modeBarButtonsToAdd": ["select2d"]},
        ),
        id="div-map-wrapper",
        style={"flex": 1, "minHeight": 0, "display": "flex", "flexDirection": "column"},
    ),

    # ── Uchwyt do zmiany rozmiaru panelu ─────────────────────────────────────
    html.Div(
        html.Div(style={
            "width": "36px", "height": "3px", "borderRadius": "2px",
            "background": "#adb5bd", "margin": "0 auto",
        }),
        id="resize-handle",
        style={"display": "none", "height": "10px", "flexShrink": 0,
               "cursor": "row-resize", "background": "#f1f3f5",
               "borderTop": "1px solid #dee2e6",
               "alignItems": "center"},
    ),

    # ── Panel detali statku (statyczne ID wykresów) ───────────────────────────
    html.Div([
        dbc.Tabs([
            dbc.Tab(
                dcc.Graph(id="graph-timeseries", style={"height": "48vh"}),
                label="SOG / COG / Heading / Transmisje",
            ),
            dbc.Tab(
                html.Div(id="div-stats-table", className="p-2"),
                label="Statystyki",
            ),
        ]),
    ], id="div-vessel-details",
       style={"display": "none", "flexShrink": 0,
               "height": "33vh", "overflowY": "auto"},
       className="px-3 pt-2 pb-3"),

    # ── Elementy pomocnicze ───────────────────────────────────────────────────
    offcanvas_filters,
    dcc.Store(id="store-fleet"),
    dcc.Store(id="store-vessel"),
    dcc.Store(id="store-voyage"),
    dcc.Store(id="store-selected"),
    dcc.Store(id="store-data-range"),
    dcc.Interval(id="interval-init",      interval=400,  max_intervals=1),
    dcc.Interval(id="interval-autoload",  interval=1200, max_intervals=1),
    dcc.Interval(id="interval-animation", interval=2000, disabled=True),
    html.Button(id="btn-esc-hidden", style={"display": "none"}, n_clicks=0),
    html.Div(id="div-resize-dummy", style={"display": "none"}),

], style={"height": "100vh", "display": "flex", "flexDirection": "column", "overflow": "hidden"})

# ── Callbacks ──────────────────────────────────────────────────────────────────

# 1a. Klawiatura Escape
app.clientside_callback(
    """
    function(n) {
        if (!window._escListenerAdded) {
            window._escListenerAdded = true;
            document.addEventListener('keydown', function(e) {
                if (e.key === 'Escape') {
                    var btn = document.getElementById('btn-esc-hidden');
                    if (btn) btn.click();
                }
                if (e.key === 'Enter' &&
                    !['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)) {
                    var btn = document.getElementById('btn-load');
                    if (btn) btn.click();
                }
            });
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output("interval-init", "disabled"),
    Input("interval-init", "n_intervals"),
)

# 1a2. Uchwyt do zmiany rozmiaru panelu dolnego (drag-to-resize)
app.clientside_callback(
    """
    function(n) {
        if (window._resizeSetup) return window.dash_clientside.no_update;
        window._resizeSetup = true;

        var handle = document.getElementById('resize-handle');
        var panel  = document.getElementById('div-vessel-details');
        if (!handle || !panel) return window.dash_clientside.no_update;

        handle.addEventListener('mousedown', function(e) {
            e.preventDefault();
            var startY = e.clientY;
            var startH = panel.getBoundingClientRect().height;
            document.body.style.cursor    = 'row-resize';
            document.body.style.userSelect = 'none';

            function onMove(e) {
                var dy   = startY - e.clientY;   // w górę = większy panel
                var newH = Math.max(60, Math.min(window.innerHeight * 0.85, startH + dy));
                panel.style.height    = newH + 'px';
                panel.style.maxHeight = newH + 'px';
            }
            function onUp() {
                document.body.style.cursor     = '';
                document.body.style.userSelect = '';
                document.removeEventListener('mousemove', onMove);
                document.removeEventListener('mouseup',   onUp);
            }
            document.addEventListener('mousemove', onMove);
            document.addEventListener('mouseup',   onUp);
        });

        return window.dash_clientside.no_update;
    }
    """,
    Output("div-resize-dummy", "children"),
    Input("interval-init", "n_intervals"),
)


# 1b. Ustaw suwak centrum na max timestamp w bazie + zapisz zakres do store
@app.callback(
    Output("slider-vessel-center", "value"),
    Output("store-data-range", "data"),
    Input("interval-init", "n_intervals"),
    prevent_initial_call=True,
)
def set_default_time(_):
    data = _api_get("/data-range", {})
    if not data or not data.get("max_ts"):
        return no_update, no_update
    max_ts = datetime.fromisoformat(data["max_ts"])
    if max_ts.tzinfo is None:
        max_ts = max_ts.replace(tzinfo=timezone.utc)
    return int(max_ts.timestamp()), data


# 1c. Załaduj typy statków do dropdown
@app.callback(
    Output("dropdown-ship-type-filter", "options"),
    Input("interval-init", "n_intervals"),
    prevent_initial_call=True,
)
def load_ship_type_options(_):
    data = _api_get("/ship-types", {})
    if not data:
        return []
    return [
        {
            "label": html.Span([
                html.Span("●", style={"color": _vessel_color(r["ship_type"]),
                                      "fontSize": "1.1em", "marginRight": "6px"}),
                f"{r['ship_type']} ({r['vessel_count']})",
            ]),
            "value": r["ship_type"],
        }
        for r in data if r.get("ship_type")
    ]


# 2. Otwieranie/zamykanie panelu filtrów
@app.callback(
    Output("offcanvas-filters", "is_open"),
    Input("btn-toggle-filters", "n_clicks"),
    State("offcanvas-filters", "is_open"),
    prevent_initial_call=True,
)
def toggle_filters(_, is_open):
    return not is_open


# 3. Auto-sync bbox z viewport mapy
@app.callback(
    Output("input-lat-min", "value"),
    Output("input-lat-max", "value"),
    Output("input-lon-min", "value"),
    Output("input-lon-max", "value"),
    Input("map", "relayoutData"),
    prevent_initial_call=True,
)
def sync_bbox(relay):
    coords = (relay or {}).get("mapbox._derived", {}).get("coordinates")
    if not coords:
        return no_update, no_update, no_update, no_update
    lats = [c[1] for c in coords]
    lons = [c[0] for c in coords]
    return round(min(lats), 4), round(max(lats), 4), round(min(lons), 4), round(max(lons), 4)


# 4. Ładowanie danych flotowych
@app.callback(
    Output("store-fleet", "data"),
    Output("div-status", "children"),
    Output("offcanvas-filters", "is_open", allow_duplicate=True),
    Input("btn-load", "n_clicks"),
    Input("interval-autoload", "n_intervals"),
    Input("slider-vessel-center", "value"),
    Input("dropdown-duration", "value"),
    Input("checklist-anomalies", "value"),
    State("store-selected", "data"),
    State("input-lat-min", "value"),
    State("input-lat-max", "value"),
    State("input-lon-min", "value"),
    State("input-lon-max", "value"),
    prevent_initial_call=True,
)
def load_fleet(_, _init, center_epoch, duration_min, anomaly_types, selected,
               lat_min, lat_max, lon_min, lon_max):
    # W widoku statku suwak i dropdown sterują trajektorią — nie przeładowuj floty
    if selected and ctx.triggered_id in ("slider-vessel-center", "dropdown-duration"):
        return no_update, no_update, no_update
    # Zmiana checklist-anomalies w widoku statku → obsługuje load_vessel_data, nie flota
    if selected and ctx.triggered_id == "checklist-anomalies":
        return no_update, no_update, no_update
    if center_epoch is None or duration_min is None:
        return no_update, no_update, no_update
    time_from, time_to = _time_range(center_epoch, duration_min)

    fleet = _load_fleet(time_from, time_to, lat_min, lat_max, lon_min, lon_max)
    if fleet is None:
        return no_update, dbc.Alert("Błąd połączenia z API.", color="danger", className="py-1 px-2 mb-0"), no_update
    if not fleet:
        return [], dbc.Alert("Brak danych w wybranym obszarze i czasie.", color="info", className="py-1 px-2 mb-0"), no_update

    close = ctx.triggered_id == "btn-load"

    # ── Filtrowanie po anomaliach ────────────────────────────────────────────
    # Jeśli użytkownik wybrał którykolwiek obsługiwany typ → zostaw tylko
    # statki z anomalią tego typu (wg detektora).
    selected_codes = [t for t in (anomaly_types or []) if t in ANOMALY_COL]
    if selected_codes:
        summary = _api_get("/fleet/anomalies", dict(
            time_from=time_from, time_to=time_to,
            lat_min=lat_min, lat_max=lat_max,
            lon_min=lon_min, lon_max=lon_max,
        ))
        if summary is None:
            return no_update, dbc.Alert(
                "Detektor niedostępny — nie można filtrować po anomaliach.",
                color="warning", className="py-1 px-2 mb-0",
            ), no_update

        keep_mmsi = {
            s["mmsi"] for s in summary
            if any(s.get(ANOMALY_COL[c]) for c in selected_codes)
        }
        filtered = [v for v in fleet if v["mmsi"] in keep_mmsi]
        n_total = len(fleet)
        n_kept  = len(filtered)
        status = f"Anomalie [{', '.join(selected_codes)}]: {n_kept} / {n_total} statków."
        if not filtered:
            status = f"Brak statków z anomalią [{', '.join(selected_codes)}] w tym oknie."
        return filtered, status, close

    return fleet, f"Załadowano {len(fleet)} statków.", close


# 5. Wybór statku (klik na mapie lub wyszukiwarka)
@app.callback(
    Output("store-selected", "data"),
    Input("map", "clickData"),
    Input("dropdown-vessel-search", "value"),
    State("store-fleet", "data"),
    prevent_initial_call=True,
)
def handle_selection(click_data, search_value, fleet):
    if ctx.triggered_id == "dropdown-vessel-search":
        if not search_value:
            return no_update
        if not fleet:
            return no_update
        mmsi = int(search_value)
        vessel = next((v for v in fleet if v["mmsi"] == mmsi), None)
        if not vessel:
            return no_update
        return {"mmsi": mmsi,
                "name": vessel.get("name"),
                "ship_type": vessel.get("ship_type")}

    if ctx.triggered_id == "map" and click_data:
        point = click_data["points"][0]
        if "customdata" not in point:
            return no_update
        cd = point["customdata"]
        mmsi, name, ship_type = int(cd[0]), cd[1], cd[2]
        return {"mmsi": mmsi, "name": name, "ship_type": ship_type}

    return no_update


# 5b. Powrót do floty (ESC / Wróć) — przeładowuje flotę dla aktualnego suwaka
@app.callback(
    Output("store-selected", "data", allow_duplicate=True),
    Output("store-fleet", "data", allow_duplicate=True),
    Output("div-status", "children", allow_duplicate=True),
    Input("btn-back", "n_clicks"),
    Input("btn-esc-hidden", "n_clicks"),
    State("slider-vessel-center", "value"),
    State("dropdown-duration", "value"),
    State("store-selected", "data"),
    State("input-lat-min", "value"),
    State("input-lat-max", "value"),
    State("input-lon-min", "value"),
    State("input-lon-max", "value"),
    State("checklist-anomalies", "value"),
    prevent_initial_call=True,
)
def return_to_fleet(_back, _esc, center_epoch, duration_min, selected,
                    lat_min, lat_max, lon_min, lon_max, anomaly_types):
    if not selected or center_epoch is None or duration_min is None:
        return None, no_update, no_update

    time_from, time_to = _time_range(center_epoch, duration_min)
    fleet = _load_fleet(time_from, time_to, lat_min, lat_max, lon_min, lon_max)

    # Respektuj aktywny filtr anomalii
    selected_codes = [t for t in (anomaly_types or []) if t in ANOMALY_COL]
    if fleet and selected_codes:
        summary = _api_get("/fleet/anomalies", dict(
            time_from=time_from, time_to=time_to,
            lat_min=lat_min, lat_max=lat_max,
            lon_min=lon_min, lon_max=lon_max,
        ))
        if summary is not None:
            keep_mmsi = {
                s["mmsi"] for s in summary
                if any(s.get(ANOMALY_COL[c]) for c in selected_codes)
            }
            fleet = [v for v in fleet if v["mmsi"] in keep_mmsi]

    n = len(fleet) if fleet else 0
    center = datetime.fromtimestamp(int(center_epoch), tz=timezone.utc)
    tag = f" [{', '.join(selected_codes)}]" if selected_codes else ""
    status = (
        f"Flota{tag}: {center.strftime('%Y-%m-%d %H:%M')} UTC"
        f" ±{duration_min//2} min — {n} statków"
    )
    return None, fleet or [], status


# 5b. Uzupełnij dropdown wyszukiwarki po załadowaniu floty
@app.callback(
    Output("dropdown-vessel-search", "options"),
    Input("store-fleet", "data"),
)
def populate_vessel_search(fleet):
    if not fleet:
        return []
    return [
        {
            "label": f"{v.get('name') or '—'}  ({v['mmsi']})",
            "value": str(v["mmsi"]),
        }
        for v in sorted(fleet, key=lambda x: x.get("point_count", 0), reverse=True)
    ]


# 6. Renderuj mapę (fleet lub vessel)
@app.callback(
    Output("map", "figure"),
    Input("store-fleet", "data"),
    Input("store-vessel", "data"),
    Input("store-selected", "data"),
    Input("dropdown-ship-type-filter", "value"),
    State("checklist-anomalies", "value"),
    State("map", "relayoutData"),
)
def render_map(fleet, vessel_json, selected, ship_type_filter, anomaly_types, relay):
    if selected and vessel_json:
        df = pd.read_json(io.StringIO(vessel_json), orient="split")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return build_vessel_map(df, relay, anomaly_types)
    if fleet:
        return build_fleet_map(fleet, relay, ship_type_filter)
    return EMPTY_MAP


# 7a. Baner wybranego statku (show/hide)
@app.callback(
    Output("span-vessel-info", "children"),
    Output("div-vessel-banner", "style"),
    Output("div-vessel-details", "style"),
    Output("resize-handle", "style"),
    Input("store-selected", "data"),
)
def update_vessel_banner(selected):
    # Używamy Patch() — zmieniamy tylko 'display', nie nadpisujemy height
    # ustawionej przez drag po stronie klienta.
    p_banner  = Patch()
    p_details = Patch()
    p_handle  = Patch()
    if not selected:
        p_banner["display"]  = "none"
        p_details["display"] = "none"
        p_handle["display"]  = "none"
        return "", p_banner, p_details, p_handle
    info = [
        html.Strong(f"MMSI {selected['mmsi']}"),
        f" — {selected.get('name') or '—'} — {selected.get('ship_type') or '—'}",
    ]
    p_banner["display"]  = "block"
    p_details["display"] = "block"
    p_handle["display"]  = "flex"
    return info, p_banner, p_details, p_handle


# 7b. Wykresy analityczne dla wybranego statku
@app.callback(
    Output("graph-timeseries", "figure"),
    Output("div-stats-table", "children"),
    Input("store-vessel", "data"),
    Input("store-voyage", "data"),
    State("store-selected", "data"),
    State("checklist-anomalies", "value"),
)
def update_vessel_charts(vessel_json, voyage_json, selected, anomaly_types):
    if not vessel_json or not selected:
        return go.Figure(), None
    df = pd.read_json(io.StringIO(vessel_json), orient="split")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    voyage_df = None
    if voyage_json:
        voyages = json.loads(voyage_json)
        if voyages:
            voyage_df = pd.DataFrame(voyages)
            voyage_df["started_at"] = pd.to_datetime(voyage_df["started_at"], utc=True)

    return (
        build_sog_cog_heading(df, voyage_df, anomaly_types),
        build_stats(df, selected, voyage_df),
    )


# 8. Synchronizacja hover wykresu → pozycja na mapie
@app.callback(
    Output("map", "figure", allow_duplicate=True),
    Input("graph-timeseries", "hoverData"),
    State("store-vessel", "data"),
    State("store-selected", "data"),
    prevent_initial_call=True,
)
def sync_hover_to_map(hover_data, vessel_json, selected):
    if not selected or not vessel_json:
        return no_update

    patched = Patch()

    if not hover_data:
        patched["data"][2]["lat"] = []
        patched["data"][2]["lon"] = []
        return patched

    ts_str = next((pt["x"] for pt in hover_data["points"] if "x" in pt), None)
    if not ts_str:
        return no_update

    ts = pd.Timestamp(ts_str)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")

    df = pd.read_json(io.StringIO(vessel_json), orient="split")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    idx = (df["timestamp"] - ts).abs().argmin()

    patched["data"][2]["lat"] = [float(df["latitude"].iloc[idx])]
    patched["data"][2]["lon"] = [float(df["longitude"].iloc[idx])]
    return patched


# 9. Aktualizuj min/max suwaka centrum na podstawie zakresu danych w bazie
@app.callback(
    Output("slider-vessel-center", "min"),
    Output("slider-vessel-center", "max"),
    Output("span-ts-min", "children"),
    Output("span-ts-max", "children"),
    Input("store-data-range", "data"),
)
def update_slider_bounds(data_range):
    if not data_range:
        return no_update, no_update, "", ""
    min_str = data_range.get("min_ts")
    max_str = data_range.get("max_ts")
    if not min_str or not max_str:
        return no_update, no_update, "", ""
    min_ts = datetime.fromisoformat(min_str)
    max_ts = datetime.fromisoformat(max_str)
    if min_ts.tzinfo is None:
        min_ts = min_ts.replace(tzinfo=timezone.utc)
    if max_ts.tzinfo is None:
        max_ts = max_ts.replace(tzinfo=timezone.utc)
    return (
        int(min_ts.timestamp()),
        int(max_ts.timestamp()),
        min_ts.strftime("%Y-%m-%d %H:%M"),
        max_ts.strftime("%Y-%m-%d %H:%M"),
    )


# 10. Etykieta wartości suwaka centrum
@app.callback(
    Output("span-vessel-center-label", "children"),
    Input("slider-vessel-center", "value"),
)
def update_center_label(epoch):
    if epoch is None:
        return ""
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


# 12. Załaduj dane statku + voyage na podstawie suwaków (centrum + godziny wstecz)
@app.callback(
    Output("store-vessel", "data"),
    Output("store-voyage", "data"),
    Input("slider-vessel-center", "value"),
    Input("slider-vessel-hours", "value"),
    Input("store-selected", "data"),
    Input("checklist-anomalies", "value"),
    prevent_initial_call=True,
)
def load_vessel_data(center_epoch, hours, selected, anomaly_types):
    if not selected:
        return None, None  # odwybór statku — wyczyść
    if center_epoch is None or hours is None:
        return no_update, no_update
    center = datetime.fromtimestamp(int(center_epoch), tz=timezone.utc)
    time_from = (center - timedelta(hours=int(hours))).isoformat()
    time_to = center.isoformat()

    # Jeśli użytkownik zaznaczył którąkolwiek obsługiwaną anomalię
    # → idziemy przez detector (endpoint /positions/anomalies).
    use_detector = bool(anomaly_types) and any(t in ANOMALY_COL for t in anomaly_types)

    df = _load_vessel(selected["mmsi"], time_from, time_to, anomalies=use_detector)
    if df is None or df.empty:
        return no_update, no_update

    voyages = _api_get("/voyages", dict(
        mmsi=selected["mmsi"], time_from=time_from, time_to=time_to,
    ))

    voyage_json = json.dumps(voyages) if voyages else None
    return df.to_json(orient="split", date_format="iso"), voyage_json


# Box select na mapie → aktualizuj bbox (Enter = przeładuj flotę)
@app.callback(
    Output("input-lat-min", "value", allow_duplicate=True),
    Output("input-lat-max", "value", allow_duplicate=True),
    Output("input-lon-min", "value", allow_duplicate=True),
    Output("input-lon-max", "value", allow_duplicate=True),
    Input("map", "selectedData"),
    prevent_initial_call=True,
)
def bbox_from_selection(selected_data):
    if not selected_data or not selected_data.get("points"):
        return no_update, no_update, no_update, no_update
    pts = selected_data["points"]
    lats = [p["lat"] for p in pts if "lat" in p]
    lons = [p["lon"] for p in pts if "lon" in p]
    if not lats or not lons:
        return no_update, no_update, no_update, no_update
    margin = 0.02
    return (
        round(min(lats) - margin, 4),
        round(max(lats) + margin, 4),
        round(min(lons) - margin, 4),
        round(max(lons) + margin, 4),
    )


# A. Play/pause — włącz/wyłącz animację
@app.callback(
    Output("interval-animation", "disabled"),
    Output("btn-play-pause", "children"),
    Input("btn-play-pause", "n_clicks"),
    State("interval-animation", "disabled"),
    State("store-selected", "data"),
    prevent_initial_call=True,
)
def toggle_animation(_, is_disabled, selected):
    if selected:  # w widoku statku animacja niedostępna
        return True, "▶"
    new_disabled = not is_disabled
    return new_disabled, "▶" if new_disabled else "⏸"


# B. Zatrzymaj animację po wejściu w widok statku
@app.callback(
    Output("interval-animation", "disabled", allow_duplicate=True),
    Output("btn-play-pause", "children", allow_duplicate=True),
    Input("store-selected", "data"),
    prevent_initial_call=True,
)
def stop_animation_on_vessel(selected):
    if selected:
        return True, "▶"
    return no_update, no_update


# C. Przesuń suwak o jedno okno przy każdym takcie animacji
@app.callback(
    Output("slider-vessel-center", "value", allow_duplicate=True),
    Output("interval-animation", "disabled", allow_duplicate=True),
    Output("btn-play-pause", "children", allow_duplicate=True),
    Input("interval-animation", "n_intervals"),
    State("slider-vessel-center", "value"),
    State("slider-vessel-center", "max"),
    State("dropdown-duration", "value"),
    prevent_initial_call=True,
)
def advance_animation(_, center_epoch, max_epoch, duration_min):
    if center_epoch is None or max_epoch is None or duration_min is None:
        return no_update, True, "▶"
    new_epoch = int(center_epoch) + int(duration_min) * 60
    if new_epoch >= int(max_epoch):
        return int(max_epoch), True, "▶"  # koniec zakresu — zatrzymaj
    return new_epoch, no_update, no_update


if __name__ == "__main__":
    app.run(debug=True, port=8050)
