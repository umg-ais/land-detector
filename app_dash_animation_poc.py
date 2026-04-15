"""
AIS Anomaly Explorer — Dash.
Uruchomienie: python app_dash.py   →   http://localhost:8050
"""
import sys, base64, io, tempfile, os, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, no_update, ctx, dash_table
import dash_bootstrap_components as dbc

from src.data.loader import load_csv, load_pickle, load_sample
from src.data.aggregator import aggregate_trajectories, vessel_summary
from src.viz.map import speed_course_plot, assign_colors, static_map_plotly, snapshot_map

_COLOR_EMOJI = ["🟦", "🟩", "🟧", "🟪", "🔵", "🟢", "🟠", "⬛"]

# ---------------------------------------------------------------------------
# Cache po stronie serwera — unikamy powtórnego parsowania JSON i przetwarzania
# DataFrame na każdej klatce animacji
# ---------------------------------------------------------------------------

_DF_CACHE:      dict = {}    # json_key → pd.DataFrame
_PRECOMP_CACHE: dict = {}    # df_key   → precomputed vessel arrays
_LAST_RENDER_S: float = 0.0  # czas ostatniego renderowania klatki [s]


def _df_from_store(json_str: str) -> pd.DataFrame | None:
    """Deserializuje store do DataFrame; wynik cachowany po stronie serwera."""
    if not json_str:
        return None
    key = json_str[:120]
    if key not in _DF_CACHE:
        df = pd.read_json(io.StringIO(json_str), orient="split")
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        _DF_CACHE[key] = df
        if len(_DF_CACHE) > 4:
            _DF_CACHE.pop(next(iter(_DF_CACHE)))
    return _DF_CACHE[key]


def _precompute_vessels(df: pd.DataFrame) -> dict:
    """
    Przetwarza df na numpy arrays per statek — wykonywane raz, wynik cachowany.
    Dzięki temu render_frame na każdej klatce robi tylko searchsorted, nie pandas ops.
    """
    key = (len(df), tuple(sorted(df["mmsi"].unique())),
           str(df["timestamp"].iloc[0]) if "timestamp" in df.columns and len(df) else "")
    if key in _PRECOMP_CACHE:
        return _PRECOMP_CACHE[key]

    vessels = sorted(df["mmsi"].unique())
    has_speed  = "speed"  in df.columns
    has_course = "course" in df.columns
    data = {}
    intervals = []
    for mmsi in vessels:
        vdf = df[df["mmsi"] == mmsi].sort_values("timestamp").reset_index(drop=True)
        ts_ns = vdf["timestamp"].values.astype("datetime64[ns]").astype(np.int64)
        data[mmsi] = {
            "ts_ns":  ts_ns,
            "lat":    vdf["latitude"].values,
            "lon":    vdf["longitude"].values,
            "speed":  vdf["speed"].values  if has_speed  else None,
            "course": vdf["course"].values if has_course else None,
        }
        if len(ts_ns) > 1:
            intervals.append(float(np.median(np.diff(ts_ns) / 1e9)))

    # Próg wyblakłości: 10× mediana interwału pomiarowego (min. 60s)
    median_interval = float(np.median(intervals)) if intervals else 60.0
    fade_seconds = max(60.0, median_interval * 10)

    result = {
        "vessels":      vessels,
        "data":         data,
        "center_lat":   float(df["latitude"].mean()),
        "center_lon":   float(df["longitude"].mean()),
        "fade_seconds": fade_seconds,
    }
    _PRECOMP_CACHE[key] = result
    if len(_PRECOMP_CACHE) > 4:
        _PRECOMP_CACHE.pop(next(iter(_PRECOMP_CACHE)))
    return result


# ---------------------------------------------------------------------------
# Wspólna logika renderowania klatki animacji
# ---------------------------------------------------------------------------

def _do_render(step, timestamps, agg_json, tail_len, sel_mmsi):
    """Renderuje klatkę animacji dla danego kroku. Zwraca (figure, time_label)."""
    if not agg_json or not timestamps:
        return _empty_map_hint("Wczytaj dane aby wyświetlić animację"), "–"

    if step is None:
        step = 0

    df = _df_from_store(agg_json)

    # Filtruj po zaznaczonych statkach; jeśli wynik pusty — pokaż wszystkie
    if sel_mmsi:
        filtered = df[df["mmsi"].isin(sel_mmsi)]
        if not filtered.empty:
            df = filtered

    if df.empty:
        return _empty_map_hint("Brak danych po filtracji"), "–"

    step         = min(int(step), len(timestamps) - 1)
    current_time = timestamps[step]
    current_time_ns = pd.Timestamp(current_time).value

    precomp   = _precompute_vessels(df)
    color_map = assign_colors(precomp["vessels"])

    fig = snapshot_map(
        vessels          = precomp["vessels"],
        vessel_data      = precomp["data"],
        current_time_ns  = current_time_ns,
        color_map        = color_map,
        tail_length      = tail_len or 15,
        center_lat       = precomp["center_lat"],
        center_lon       = precomp["center_lon"],
        fade_threshold_s = precomp["fade_seconds"],
    )
    time_label = pd.Timestamp(current_time).strftime("%H:%M:%S")
    return fig, time_label


# ---------------------------------------------------------------------------
# Funkcje pomocnicze
# ---------------------------------------------------------------------------

def _mmsi_label(df: pd.DataFrame, mmsi) -> str:
    row = df[df["mmsi"] == mmsi]
    if row.empty:
        return str(mmsi)
    r = row.iloc[0]
    parts = [str(mmsi)]
    if "name" in df.columns and pd.notna(r.get("name", "")):
        name = str(r["name"]).strip()
        if name:
            parts.append(name)
    if "ship_type" in df.columns and pd.notna(r.get("ship_type", "")):
        parts.append(f"[{r['ship_type']}]")
    return " · ".join(parts)


def _empty_map_hint(text: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False,
                       font=dict(size=15, color="gray"),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0),
                      paper_bgcolor="#f8f9fa", plot_bgcolor="#f8f9fa")
    return fig


# ---------------------------------------------------------------------------
# Aplikacja
# ---------------------------------------------------------------------------

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
           suppress_callback_exceptions=True)
app.title = "AIS Anomaly Explorer"

SIDEBAR = {
    "padding": "14px 12px",
    "background": "#f8f9fa",
    "height": "100vh",
    "overflowY": "auto",
    "borderRight": "1px solid #dee2e6",
    "fontSize": "13px",
}

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

app.layout = dbc.Container([
    # Globalne store'y
    dcc.Store(id="store-raw"),
    dcc.Store(id="store-agg"),
    # Stan animacji
    dcc.Store(id="anim-playing",    data=False),
    dcc.Store(id="anim-timestamps", data=[]),
    dcc.Interval(id="anim-interval", interval=1000, disabled=True, n_intervals=0),

    dbc.Row([
        # ── Panel boczny ────────────────────────────────────────────────
        dbc.Col([
            html.H6("🚢 AIS Anomaly Explorer",
                    className="text-primary fw-bold mb-3"),

            html.Label("Źródło danych", className="fw-semibold"),
            dcc.RadioItems(
                id="source-radio",
                options=[
                    {"label": " Dane przykładowe", "value": "sample"},
                    {"label": " Upload CSV",        "value": "csv"},
                    {"label": " Upload pickle (DTU)", "value": "pickle"},
                ],
                value="sample",
                labelStyle={"display": "block", "marginBottom": "3px"},
                className="mb-2",
            ),
            dcc.Upload(
                id="upload-csv",
                children=dbc.Button("📂 Wybierz plik CSV", id="upload-csv-btn",
                                    size="sm", color="primary", className="w-100"),
                accept=".csv",
                style={"display": "none"},
            ),
            dcc.Upload(
                id="upload-pickle",
                children=dbc.Button("📂 Wybierz plik pickle", id="upload-pickle-btn",
                                    size="sm", color="primary", className="w-100"),
                accept=".pkl,.pickle",
                style={"display": "none"},
            ),
            dcc.Loading(
                id="load-loading",
                type="dot",
                children=html.Div(id="load-status", className="mt-2 mb-1"),
            ),

            html.Hr(className="my-2"),

            html.Label("Typ statku", className="fw-semibold"),
            dcc.Dropdown(id="filter-types", multi=True,
                         placeholder="Wszystkie typy",
                         className="mb-2", style={"fontSize": "12px"}),

            html.Label("Max statków na mapie", className="fw-semibold"),
            dcc.Slider(id="filter-vessels", min=10, max=500, step=10, value=150,
                       marks={10: "10", 250: "250", 500: "500"},
                       tooltip={"placement": "bottom", "always_visible": False},
                       className="mb-1"),

            html.Label("Max punktów / trajektoria", className="fw-semibold"),
            dcc.Slider(id="filter-pts", min=20, max=500, step=10, value=150,
                       marks={20: "20", 250: "250", 500: "500"},
                       tooltip={"placement": "bottom", "always_visible": False},
                       className="mb-1"),

            html.Label("Zakres czasu", className="fw-semibold"),
            dcc.RangeSlider(id="filter-time", min=0, max=1, value=[0, 1],
                            marks={0: "–", 1: "–"}, step=1,
                            tooltip={"placement": "bottom", "always_visible": False}),
        ], width=2, style=SIDEBAR),

        # ── Główna zawartość ────────────────────────────────────────────
        dbc.Col([
            html.Div(id="metrics-row", className="mb-2 mt-1"),

            dcc.Tabs(value="map", children=[

                # --- Mapa statyczna ---
                dcc.Tab(label="🗺 Mapa", value="map", children=[
                    dbc.Row([
                        dbc.Col([
                            dbc.Button("Zaznacz wszystkie", id="vessel-all-btn",
                                       size="sm", outline=True, color="secondary",
                                       className="w-100 mt-2 mb-1"),
                            html.Div(
                                dcc.Checklist(
                                    id="vessel-checklist",
                                    options=[], value=[],
                                    labelStyle={"display": "block",
                                                "fontSize": "12px",
                                                "marginBottom": "2px"},
                                ),
                                style={"overflowY": "auto", "maxHeight": "500px"},
                            ),
                        ], width=2),
                        dbc.Col([
                            dcc.Graph(id="map-graph",
                                      figure=_empty_map_hint("Wczytaj dane aby wyświetlić mapę"),
                                      style={"height": "560px"},
                                      config={"scrollZoom": True}),
                        ], width=10),
                    ]),
                ]),

                # --- Animacja callback-driven ---
                dcc.Tab(label="▶ Animacja", value="anim", children=[
                    dbc.Row([
                        dbc.Col([
                            dbc.Button("▶ Play", id="play-btn",
                                       color="success", size="sm",
                                       className="w-100 mt-4"),
                        ], width=1),
                        dbc.Col([
                            html.Label("Prędkość", className="small fw-semibold"),
                            dcc.Slider(id="anim-speed", min=1, max=10, step=1, value=1,
                                       marks={1: "1×", 2: "2×", 5: "5×", 10: "10×"},
                                       tooltip={"always_visible": False}),
                        ], width=3),
                        dbc.Col([
                            html.Label("Długość śladu [pomiary]", className="small fw-semibold"),
                            dcc.Slider(id="anim-tail", min=3, max=30, step=1, value=15,
                                       marks={3: "3", 15: "15", 30: "30"},
                                       tooltip={"always_visible": False}),
                        ], width=3),
                        dbc.Col([
                            html.Div(id="anim-time-display",
                                     className="mt-4 text-center fw-bold fs-6"),
                        ], width=2),
                        dbc.Col([
                            html.Div(id="anim-info",
                                     className="small text-muted mt-4"),
                        ], width=3),
                    ], className="mt-2 mb-1 align-items-end"),
                    dcc.Slider(id="anim-slider", min=0, max=0, value=0, step=1,
                               marks={},
                               tooltip={"always_visible": False},
                               className="mb-1"),
                    dcc.Graph(
                        id="anim-graph",
                        figure=_empty_map_hint("Wczytaj dane aby wyświetlić animację"),
                        style={"height": "560px"},
                        config={"scrollZoom": True},
                    ),
                ]),

                # --- Szeregi czasowe ---
                dcc.Tab(label="📈 Szeregi czasowe", value="ts", children=[
                    dbc.Row([
                        dbc.Col([
                            dcc.Dropdown(id="ts-mmsi",
                                         placeholder="Wybierz statek…",
                                         style={"fontSize": "13px"}),
                        ], width=5),
                        dbc.Col([html.Div(id="ts-metrics")], width=7),
                    ], className="mt-2 mb-1 align-items-center"),
                    dcc.Graph(id="ts-graph"),
                ]),

                # --- Statystyki ---
                dcc.Tab(label="📊 Statystyki statków", value="stats", children=[
                    html.Div(id="stats-content", className="mt-2"),
                ]),

                # --- Dane surowe ---
                dcc.Tab(label="📋 Dane", value="data", children=[
                    html.Div(id="data-content", className="mt-2"),
                ]),
            ]),
        ], width=10, style={"padding": "12px"}),
    ]),
], fluid=True)


# ---------------------------------------------------------------------------
# Callbacks — dane i filtry
# ---------------------------------------------------------------------------

@app.callback(
    Output("upload-csv",    "style"),
    Output("upload-pickle", "style"),
    Input("source-radio", "value"),
)
def toggle_upload_widgets(source):
    show, hide = {"display": "block"}, {"display": "none"}
    if source == "csv":     return show, hide
    if source == "pickle":  return hide, show
    return hide, hide


@app.callback(
    Output("store-raw",   "data"),
    Output("load-status", "children"),
    Input("source-radio",    "value"),
    Input("upload-csv",      "contents"),
    Input("upload-pickle",   "contents"),
    State("upload-csv",      "filename"),
    State("upload-pickle",   "filename"),
    prevent_initial_call=False,
)
def load_data(source, csv_c, csv_f, pkl_c, pkl_f):
    triggered = ctx.triggered_id

    if source == "sample":
        if triggered in (None, "source-radio"):
            df = load_sample()
            return (
                df.to_json(orient="split", date_format="iso"),
                dbc.Alert("Wczytano dane przykładowe (3 statki, 1 z anomalią)",
                          color="success", className="py-1 small mb-0"),
            )
        return no_update, no_update

    if triggered == "source-radio":
        label = "CSV" if source == "csv" else "pickle"
        return no_update, dbc.Alert(
            f"Kliknij przycisk powyżej, aby wybrać plik {label}.",
            color="info", className="py-1 small mb-0",
        )

    if triggered == "upload-csv" and source == "csv":
        if not csv_c:
            return no_update, no_update
        try:
            _, b64 = csv_c.split(",", 1)
            df = load_csv(io.StringIO(base64.b64decode(b64).decode("utf-8")))
            size_kb = len(base64.b64decode(b64)) // 1024
            return (
                df.to_json(orient="split", date_format="iso"),
                dbc.Alert(
                    f"Wczytano {len(df):,} rekordów · {csv_f} ({size_kb:,} KB) · "
                    f"{df['mmsi'].nunique()} statków",
                    color="success", className="py-1 small mb-0",
                ),
            )
        except Exception as e:
            return no_update, dbc.Alert(f"Błąd wczytywania: {e}",
                                        color="danger", className="py-1 small mb-0")

    if triggered == "upload-pickle" and source == "pickle":
        if not pkl_c:
            return no_update, no_update
        try:
            _, b64 = pkl_c.split(",", 1)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as f:
                f.write(base64.b64decode(b64))
                tmp = f.name
            df = load_pickle(tmp)
            os.unlink(tmp)
            return (
                df.to_json(orient="split", date_format="iso"),
                dbc.Alert(
                    f"Wczytano {len(df):,} rekordów · {pkl_f} · "
                    f"{df['mmsi'].nunique()} statków",
                    color="success", className="py-1 small mb-0",
                ),
            )
        except Exception as e:
            return no_update, dbc.Alert(f"Błąd wczytywania: {e}",
                                        color="danger", className="py-1 small mb-0")

    return no_update, no_update


@app.callback(
    Output("filter-types", "options"),
    Output("filter-types", "value"),
    Output("filter-time",  "min"),
    Output("filter-time",  "max"),
    Output("filter-time",  "value"),
    Output("filter-time",  "marks"),
    Input("store-raw", "data"),
)
def populate_filters(raw_json):
    empty = ([], [], 0, 1, [0, 1], {0: "–", 1: "–"})
    if not raw_json:
        return empty
    df = _df_from_store(raw_json)

    if "ship_type" in df.columns:
        all_t     = sorted(df["ship_type"].dropna().unique())
        default_t = [t for t in all_t if str(t).lower() not in ("undefined", "nan", "")]
        type_opts = [{"label": t, "value": t} for t in all_t]
        type_val  = default_t or all_t
    else:
        type_opts, type_val = [], []

    if "timestamp" in df.columns:
        t0   = int(df["timestamp"].min().timestamp())
        t1   = int(df["timestamp"].max().timestamp())
        step = max(1, (t1 - t0) // 4)
        marks = {t0 + i * step: pd.Timestamp(t0 + i * step, unit="s").strftime("%H:%M")
                 for i in range(5)}
        marks[t1] = pd.Timestamp(t1, unit="s").strftime("%H:%M")
    else:
        t0, t1, marks = 0, 1, {0: "–", 1: "–"}

    return type_opts, type_val, t0, t1, [t0, t1], marks


@app.callback(
    Output("store-agg", "data"),
    Input("store-raw",      "data"),
    Input("filter-types",   "value"),
    Input("filter-vessels", "value"),
    Input("filter-pts",     "value"),
    Input("filter-time",    "value"),
)
def aggregate_data(raw_json, sel_types, max_vessels, max_pts, time_range):
    if not raw_json:
        return None
    df = _df_from_store(raw_json)

    if sel_types and "ship_type" in df.columns:
        df = df[df["ship_type"].isin(sel_types)]
    if time_range and "timestamp" in df.columns:
        df = df[df["timestamp"].between(
            pd.Timestamp(time_range[0], unit="s"),
            pd.Timestamp(time_range[1], unit="s"),
        )]
    if df.empty:
        return None

    df_agg = aggregate_trajectories(df,
                                    max_vessels=max_vessels or 150,
                                    max_points_per_vessel=max_pts or 150)
    return df_agg.to_json(orient="split", date_format="iso")


@app.callback(
    Output("metrics-row", "children"),
    Input("store-agg", "data"),
    State("store-raw", "data"),
)
def update_metrics(agg_json, raw_json):
    if not agg_json:
        return html.P("Wczytaj dane w panelu po lewej stronie.",
                      className="text-muted mt-1 mb-0")
    df_agg = _df_from_store(agg_json)
    df_raw = _df_from_store(raw_json) if raw_json else df_agg

    def _card(value, label, color="text-primary"):
        return dbc.Col(dbc.Card(dbc.CardBody([
            html.H6(value, className=f"card-title mb-0 {color}"),
            html.Small(label, className="text-muted"),
        ], className="py-1 px-2")), width="auto")

    cards = [
        _card(f"{len(df_raw):,}",            "Rekordów (raw)"),
        _card(f"{df_agg['mmsi'].nunique()}", "Statków"),
        _card(f"{len(df_agg):,}",            "Punktów (zagregowane)"),
    ]
    if "label" in df_agg.columns:
        cards.append(_card(f"{int((df_agg['label']=='anomaly').sum())}",
                           "Pkt anomalne", "text-danger"))
    return dbc.Row(cards, className="g-2")


# ---------------------------------------------------------------------------
# Callbacks — mapa statyczna
# ---------------------------------------------------------------------------

@app.callback(
    Output("vessel-checklist", "options"),
    Output("vessel-checklist", "value"),
    Output("vessel-all-btn",   "children"),
    Input("store-agg",      "data"),
    Input("vessel-all-btn", "n_clicks"),
    State("vessel-checklist", "options"),
    State("vessel-checklist", "value"),
)
def update_vessel_list(agg_json, _n, cur_opts, cur_val):
    if ctx.triggered_id == "vessel-all-btn" and cur_opts:
        all_vals = [o["value"] for o in cur_opts]
        new_val  = [] if len(cur_val) == len(all_vals) else all_vals
        return cur_opts, new_val, ("Odznacz wszystkie" if new_val else "Zaznacz wszystkie")

    if not agg_json:
        return [], [], "Zaznacz wszystkie"
    df       = _df_from_store(agg_json)
    all_mmsi = sorted(df["mmsi"].unique().tolist())
    opts = [
        {"label": f"{_COLOR_EMOJI[i % len(_COLOR_EMOJI)]} {_mmsi_label(df, m)}",
         "value": m}
        for i, m in enumerate(all_mmsi)
    ]
    return opts, all_mmsi, "Odznacz wszystkie"


@app.callback(
    Output("map-graph", "figure"),
    Input("vessel-checklist", "value"),
    State("store-agg", "data"),
)
def render_map(sel_mmsi, agg_json):
    if not agg_json or not sel_mmsi:
        return _empty_map_hint("Brak statków do wyświetlenia")
    df        = _df_from_store(agg_json)
    all_mmsi  = sorted(df["mmsi"].unique().tolist())
    color_map = assign_colors(all_mmsi)
    return static_map_plotly(df[df["mmsi"].isin(sel_mmsi)], color_map=color_map)


# ---------------------------------------------------------------------------
# Callbacks — animacja callback-driven
# ---------------------------------------------------------------------------

@app.callback(
    Output("anim-timestamps", "data"),
    Output("anim-slider",     "min"),
    Output("anim-slider",     "max"),
    Output("anim-slider",     "value"),
    Output("anim-slider",     "marks"),
    Output("anim-info",       "children"),
    Input("store-agg", "data"),
)
def init_anim_state(agg_json):
    empty = ([], 0, 0, 0, {}, "")
    if not agg_json:
        return empty
    df = _df_from_store(agg_json)
    if "timestamp" not in df.columns or df.empty:
        return empty

    all_times = sorted(df["timestamp"].unique())
    max_steps = 600
    if len(all_times) > max_steps:
        idx       = [int(i * (len(all_times) - 1) / (max_steps - 1)) for i in range(max_steps)]
        all_times = [all_times[i] for i in idx]

    timestamps = [str(t) for t in all_times]
    n          = len(timestamps)
    n_marks    = min(5, n)
    mark_idx   = [int(i * (n - 1) / max(n_marks - 1, 1)) for i in range(n_marks)]
    marks      = {i: pd.Timestamp(timestamps[i]).strftime("%H:%M") for i in mark_idx}

    span_min = (df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 60
    info     = f"{n} kroków · {span_min:.0f} min danych · {df['mmsi'].nunique()} statków"

    return timestamps, 0, n - 1, 0, marks, info


@app.callback(
    Output("anim-playing",  "data"),
    Output("anim-interval", "disabled"),
    Output("play-btn",      "children"),
    Output("play-btn",      "color"),
    Input("play-btn", "n_clicks"),
    State("anim-playing", "data"),
    prevent_initial_call=True,
)
def toggle_play(_, playing):
    new_playing = not (playing or False)
    if new_playing:
        return new_playing, False, "⏸ Pauza", "warning"
    return new_playing, True, "▶ Play", "success"


@app.callback(
    Output("anim-interval", "interval"),
    Input("anim-speed", "value"),
)
def update_interval_speed(speed_mult):
    return int(1000 / (speed_mult or 1))


@app.callback(
    Output("anim-playing",  "data",     allow_duplicate=True),
    Output("anim-interval", "disabled", allow_duplicate=True),
    Output("play-btn",      "children", allow_duplicate=True),
    Output("play-btn",      "color",    allow_duplicate=True),
    Input("store-agg", "data"),
    prevent_initial_call=True,
)
def reset_play_on_data_change(_):
    """Zatrzymuje odtwarzanie przy każdej zmianie danych/filtrów."""
    return False, True, "▶ Play", "success"


# ── Playback tick ──────────────────────────────────────────────────────────
# JEDEN callback per tick: advance krok + render klatki + aktualizacja suwaka.
# Eliminuje pośrednika (clientside → slider → render = 2 round-tripy).
# Przy 10× (interval=100ms) serwer ma jedno żądanie do obsłużenia, nie dwa.
@app.callback(
    Output("anim-graph",        "figure",   allow_duplicate=True),
    Output("anim-time-display", "children", allow_duplicate=True),
    Output("anim-slider",       "value",    allow_duplicate=True),
    Output("anim-playing",      "data",     allow_duplicate=True),
    Output("anim-interval",     "disabled", allow_duplicate=True),
    Output("play-btn",          "children", allow_duplicate=True),
    Output("play-btn",          "color",    allow_duplicate=True),
    Input("anim-interval", "n_intervals"),
    State("anim-slider",     "value"),
    State("anim-slider",     "max"),
    State("anim-playing",    "data"),
    State("anim-timestamps", "data"),
    State("store-agg",       "data"),
    State("anim-tail",       "value"),
    State("vessel-checklist","value"),
    State("anim-interval",   "interval"),
    prevent_initial_call=True,
)
def playback_tick(n, step, max_step, playing, timestamps, agg_json,
                  tail_len, sel_mmsi, interval_ms):
    """
    Tick animacji: advance + render + slider display + end check w jednym.

    Adaptacyjne pomijanie klatek: jeśli poprzedni render zajął dłużej niż
    ustawiony interwał, przeskakujemy proporcjonalnie więcej kroków.
    Animacja utrzymuje poprawną prędkość danych kosztem mniejszej płynności
    (jak drop-frame w odtwarzaczach wideo).
    """
    global _LAST_RENDER_S
    _NUP = no_update
    if not playing:
        return _NUP, _NUP, _NUP, _NUP, _NUP, _NUP, _NUP

    # Ile kroków przeskoczyć? Jeśli render trwa dłużej niż interval → skip frames
    interval_s = (interval_ms or 1000) / 1000
    if _LAST_RENDER_S > interval_s:
        steps = max(1, round(_LAST_RENDER_S / interval_s))
    else:
        steps = 1

    next_step = min((step or 0) + steps, max_step or 0)

    t0 = time.perf_counter()
    fig, label = _do_render(next_step, timestamps, agg_json, tail_len, sel_mmsi)
    _LAST_RENDER_S = time.perf_counter() - t0

    if next_step >= (max_step or 0):
        return fig, label, next_step, False, True, "▶ Play", "success"
    return fig, label, next_step, _NUP, _NUP, _NUP, _NUP


# ── Ręczne przeciągnięcie suwaka (seek) ────────────────────────────────────
# Renderuje klatkę tylko gdy animacja NIE gra — inaczej playback_tick już to robi
# i aktualizuje slider.value, co spowodowałoby podwójny render.
@app.callback(
    Output("anim-graph",        "figure"),
    Output("anim-time-display", "children"),
    Input("anim-slider", "value"),
    State("anim-timestamps", "data"),
    State("store-agg",       "data"),
    State("anim-tail",       "value"),
    State("vessel-checklist","value"),
    State("anim-playing",    "data"),
)
def render_frame(step, timestamps, agg_json, tail_len, sel_mmsi, playing):
    """Renderuje klatkę przy ręcznym przeciągnięciu suwaka (pomija gdy gra)."""
    if playing:
        return no_update, no_update
    return _do_render(step, timestamps, agg_json, tail_len, sel_mmsi)


# ── Wstępny render kroku 0 po załadowaniu danych ──────────────────────────
# init_anim_state ustawia slider.value=0; jeśli slider już był na 0,
# render_frame się nie odpali — ten callback zapewnia widoczność mapy od razu.
@app.callback(
    Output("anim-graph",        "figure",   allow_duplicate=True),
    Output("anim-time-display", "children", allow_duplicate=True),
    Input("anim-timestamps", "data"),
    State("store-agg",       "data"),
    State("anim-tail",       "value"),
    State("vessel-checklist","value"),
    prevent_initial_call=True,
)
def render_initial_frame(timestamps, agg_json, tail_len, sel_mmsi):
    """Renderuje krok 0 zaraz po zmianie danych."""
    return _do_render(0, timestamps, agg_json, tail_len, sel_mmsi)


# ---------------------------------------------------------------------------
# Callbacks — szeregi czasowe, statystyki, dane
# ---------------------------------------------------------------------------

@app.callback(
    Output("ts-mmsi", "options"),
    Output("ts-mmsi", "value"),
    Input("store-agg", "data"),
)
def update_ts_options(agg_json):
    if not agg_json:
        return [], None
    df        = _df_from_store(agg_json)
    mmsi_list = sorted(df["mmsi"].unique())
    opts      = [{"label": _mmsi_label(df, m), "value": m} for m in mmsi_list]
    return opts, (mmsi_list[0] if mmsi_list else None)


@app.callback(
    Output("ts-graph",   "figure"),
    Output("ts-metrics", "children"),
    Input("ts-mmsi",   "value"),
    State("store-agg", "data"),
)
def render_ts(mmsi, agg_json):
    if not agg_json or mmsi is None:
        return go.Figure(), ""
    df  = _df_from_store(agg_json)
    fig = speed_course_plot(df, mmsi=mmsi)
    vdf = df[df["mmsi"] == mmsi]

    def _m(val, label):
        return dbc.Col(dbc.Card(dbc.CardBody([
            html.H6(val, className="card-title mb-0 text-primary"),
            html.Small(label, className="text-muted"),
        ], className="py-1 px-2")), width="auto")

    metrics = dbc.Row([
        _m(f"{vdf['speed'].mean():.1f}", "Śr. SOG [kn]"),
        _m(f"{vdf['speed'].max():.1f}",  "Max SOG [kn]"),
        _m(str(len(vdf)),                "Punkty AIS"),
    ] + ([_m(str(vdf["ship_type"].iloc[0]), "Typ")]
         if "ship_type" in vdf.columns else []),
    className="g-2")

    return fig, metrics


@app.callback(
    Output("stats-content", "children"),
    Input("store-agg", "data"),
)
def render_stats(agg_json):
    if not agg_json:
        return html.P("Brak danych.", className="text-muted")
    df      = _df_from_store(agg_json)
    summary = vessel_summary(df).sort_values("n_points", ascending=False)
    return [
        dash_table.DataTable(
            data=summary.to_dict("records"),
            columns=[{"name": c, "id": c} for c in summary.columns],
            sort_action="native", page_size=25,
            style_table={"overflowX": "auto"},
            style_cell={"fontSize": "13px", "padding": "4px 8px"},
            style_header={"fontWeight": "bold", "background": "#f0f0f0"},
        ),
        html.Div(className="mt-2"),
        dbc.Button("⬇ Pobierz CSV", id="stats-dl-btn", size="sm",
                   outline=True, color="secondary"),
        dcc.Download(id="stats-download"),
    ]


@app.callback(
    Output("stats-download", "data"),
    Input("stats-dl-btn", "n_clicks"),
    State("store-agg", "data"),
    prevent_initial_call=True,
)
def download_stats(_, agg_json):
    if not agg_json:
        return no_update
    return dcc.send_data_frame(vessel_summary(_df_from_store(agg_json)).to_csv,
                               "vessel_summary.csv", index=False)


@app.callback(
    Output("data-content", "children"),
    Input("store-agg", "data"),
)
def render_data(agg_json):
    if not agg_json:
        return html.P("Brak danych.", className="text-muted")
    df = _df_from_store(agg_json)
    return [
        html.P(f"Wyświetlono max 50 000 z {len(df):,} wierszy.",
               className="small text-muted mb-1"),
        dash_table.DataTable(
            data=df.head(50_000).astype(str).to_dict("records"),
            columns=[{"name": c, "id": c} for c in df.columns],
            sort_action="native", filter_action="native",
            page_size=50, virtualization=True,
            fixed_rows={"headers": True},
            style_table={"overflowX": "auto", "maxHeight": "500px"},
            style_cell={"fontSize": "12px", "padding": "3px 6px",
                        "minWidth": "80px", "maxWidth": "200px",
                        "overflow": "hidden", "textOverflow": "ellipsis"},
            style_header={"fontWeight": "bold", "background": "#f0f0f0"},
        ),
    ]


# ---------------------------------------------------------------------------
# Uruchomienie
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, port=8050)
