"""
Wizualizacja trajektorii AIS na mapie (folium) i wykresach (plotly).
"""

import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


COLORS_NORMAL = [
    "#2196F3", "#4CAF50", "#FF9800", "#9C27B0",
    "#00BCD4", "#8BC34A", "#FF5722", "#607D8B",
]
COLOR_ANOMALY = "#F44336"


def assign_colors(mmsi_list: list) -> dict:
    """Przypisuje stabilne kolory do listy MMSI (cyklicznie z palety)."""
    return {mmsi: COLORS_NORMAL[i % len(COLORS_NORMAL)] for i, mmsi in enumerate(mmsi_list)}


def trajectory_map(
    df: pd.DataFrame,
    center: tuple[float, float] | None = None,
    color_map: dict | None = None,
) -> folium.Map:
    """
    Rysuje trajektorie statków na mapie folium.

    Parametry
    ---------
    df        : DataFrame z kolumnami latitude, longitude, mmsi oraz opcjonalnie label i timestamp.
    center    : (lat, lon) środek mapy; jeśli None — obliczany automatycznie.
    color_map : mmsi → kolor hex; jeśli None — kolory przypisywane według kolejności w df.
    """
    if center is None:
        center = (df["latitude"].mean(), df["longitude"].mean())

    m = folium.Map(location=center, zoom_start=9, tiles="CartoDB positron")

    vessels = df["mmsi"].unique()

    for i, mmsi in enumerate(vessels):
        vdf = df[df["mmsi"] == mmsi].sort_values("timestamp") if "timestamp" in df.columns \
              else df[df["mmsi"] == mmsi]

        is_anomaly = ("label" in vdf.columns) and (vdf["label"] == "anomaly").any()
        if is_anomaly:
            color = COLOR_ANOMALY
        elif color_map and mmsi in color_map:
            color = color_map[mmsi]
        else:
            color = COLORS_NORMAL[i % len(COLORS_NORMAL)]

        coords = list(zip(vdf["latitude"], vdf["longitude"]))
        if len(coords) < 2:
            continue

        folium.PolyLine(
            coords,
            color=color,
            weight=3,
            opacity=0.8,
            tooltip=f"MMSI: {mmsi} {'⚠ anomalia' if is_anomaly else ''}",
        ).add_to(m)

        folium.CircleMarker(
            coords[0],
            radius=4,
            color=color,
            fill=True,
            fill_opacity=1.0,
            tooltip=f"Start — MMSI {mmsi}",
        ).add_to(m)

    return m


def speed_course_plot(df: pd.DataFrame, mmsi: int | None = None) -> go.Figure:
    """Wykres SOG i COG w czasie dla wybranego statku."""
    if mmsi is not None:
        df = df[df["mmsi"] == mmsi]

    if "timestamp" not in df.columns or df.empty:
        return go.Figure()

    df = df.sort_values("timestamp")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["speed"],
        name="SOG [węzły]", line=dict(color="#2196F3"),
        yaxis="y1",
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["course"],
        name="COG [°]", line=dict(color="#FF9800", dash="dot"),
        yaxis="y2",
    ))

    fig.update_layout(
        title=f"SOG i COG — MMSI {mmsi}" if mmsi else "SOG i COG",
        xaxis_title="Czas",
        yaxis=dict(title=dict(text="SOG [węzły]", font=dict(color="#2196F3"))),
        yaxis2=dict(title=dict(text="COG [°]", font=dict(color="#FF9800")),
                    overlaying="y", side="right", range=[0, 360]),
        legend=dict(orientation="h", y=1.1),
        hovermode="x unified",
        height=350,
    )
    return fig


def _vessel_opacity(age_s: float, fade_threshold_s: float) -> float:
    """Zwraca opacity (0.15–1.0) na podstawie czasu od ostatniego pomiaru."""
    if fade_threshold_s <= 0 or age_s <= 0:
        return 1.0
    return max(0.15, 1.0 - age_s / fade_threshold_s)


def _opacity_bucket(opacity: float) -> float:
    """Zaokrągla opacity do jednego z 4 kubełków — ogranicza liczbę trace'ów."""
    if opacity >= 0.8:
        return 1.0
    if opacity >= 0.5:
        return 0.6
    if opacity >= 0.3:
        return 0.3
    return 0.15


def snapshot_map(
    vessels: list,
    vessel_data: dict,
    current_time_ns: int,
    color_map: dict,
    tail_length: int = 15,
    center_lat: float = 56.0,
    center_lon: float = 12.0,
    fade_threshold_s: float = 0,
) -> go.Figure:
    """
    Renderuje jeden kadr animacji callback-driven: pozycje statków w chwili current_time_ns.

    Przyjmuje pre-przetworzone tablice numpy (vessel_data) zamiast surowego DataFrame,
    żeby uniknąć kosztownego filtrowania na każdej klatce.

    Parametry
    ---------
    vessels          : posortowana lista MMSI
    vessel_data      : dict mmsi → {"ts_ns", "lat", "lon", "speed", "course"}
    current_time_ns  : bieżący czas jako int64 nanoseconds (pd.Timestamp.value)
    color_map        : mmsi → kolor hex
    tail_length      : ile ostatnich pomiarów tworzy ślad
    fade_threshold_s : po ilu sekundach ciszy statek staje się w pełni wyblakły;
                       0 = wyłączone (pełna widoczność zawsze)
    """
    import numpy as np
    from collections import defaultdict

    # Oblicz pozycję i opacity każdego statku
    vessel_pos: dict = {}       # mmsi → (pos, opacity)
    for mmsi in vessels:
        d = vessel_data[mmsi]
        pos = int(np.searchsorted(d["ts_ns"], current_time_ns, side="right")) - 1
        if pos < 0:
            continue
        age_s = (current_time_ns - int(d["ts_ns"][pos])) / 1e9
        opacity = _vessel_opacity(age_s, fade_threshold_s)
        vessel_pos[mmsi] = (pos, opacity)

    # --- Ślady: grupowane po (kolor, kubełek opacity) ---
    trail_groups: dict = defaultdict(lambda: {"lats": [], "lons": []})
    for mmsi, (pos, opacity) in vessel_pos.items():
        d = vessel_data[mmsi]
        start = max(0, pos - tail_length + 1)
        color = color_map.get(mmsi, COLORS_NORMAL[0])
        bucket = _opacity_bucket(opacity)
        g = trail_groups[(color, bucket)]
        g["lats"].extend(d["lat"][start : pos + 1].tolist())
        g["lons"].extend(d["lon"][start : pos + 1].tolist())
        g["lats"].append(None)
        g["lons"].append(None)

    trail_traces = []
    for (color, bucket), g in trail_groups.items():
        if g["lats"]:
            trail_traces.append(go.Scattermapbox(
                lat=g["lats"], lon=g["lons"],
                mode="lines",
                line=dict(color=color, width=2),
                opacity=bucket * 0.5,   # bazowa opacity śladu = 0.5
                showlegend=False,
                hoverinfo="skip",
            ))

    # --- Markery: jeden trace z per-punkt opacity ---
    m_lats, m_lons, m_colors, m_texts, m_opacities = [], [], [], [], []
    for mmsi in vessels:
        if mmsi not in vessel_pos:
            continue
        pos, opacity = vessel_pos[mmsi]
        d = vessel_data[mmsi]
        m_lats.append(float(d["lat"][pos]))
        m_lons.append(float(d["lon"][pos]))
        m_colors.append(color_map.get(mmsi, COLORS_NORMAL[0]))
        m_opacities.append(round(opacity, 2))
        age_s = (current_time_ns - int(d["ts_ns"][pos])) / 1e9
        txt = f"MMSI: {mmsi}"
        if d.get("speed") is not None:
            txt += f"<br>SOG: {d['speed'][pos]:.1f} kn"
        if d.get("course") is not None:
            txt += f"<br>COG: {d['course'][pos]:.0f}°"
        if age_s > 0 and fade_threshold_s > 0:
            txt += f"<br>Ostatni pomiar: {age_s:.0f}s temu"
        m_texts.append(txt)

    if m_lats:
        trail_traces.append(go.Scattermapbox(
            lat=m_lats, lon=m_lons,
            mode="markers",
            marker=dict(size=10, color=m_colors, opacity=m_opacities),
            hovertext=m_texts,
            hoverinfo="text",
            showlegend=False,
        ))

    fig = go.Figure(data=trail_traces)
    fig.update_layout(
        mapbox=dict(
            style="carto-positron",
            zoom=7,
            center=dict(lat=center_lat, lon=center_lon),
        ),
        height=560,
        margin=dict(l=0, r=0, t=0, b=0),
        uirevision="snapshot",  # zachowuje zoom/pan użytkownika między klatkami
    )
    return fig


def static_map_plotly(
    df: pd.DataFrame,
    color_map: dict | None = None,
) -> go.Figure:
    """
    Statyczna mapa trajektorii (Plotly Mapbox).
    Używa tej samej palety co animation_map; ślady grupowane po kolorze (jeden trace na kolor).
    """
    from collections import defaultdict

    if df.empty:
        return go.Figure()

    vessels = sorted(df["mmsi"].unique())
    colors = [
        (color_map[m] if color_map and m in color_map else COLORS_NORMAL[i % len(COLORS_NORMAL)])
        for i, m in enumerate(vessels)
    ]

    color_to_vidx: dict = defaultdict(list)
    for v_idx, color in enumerate(colors):
        color_to_vidx[color].append(v_idx)

    traces = []

    # Ślady: jeden trace na kolor, segmenty sklejone przez None-separator
    for color, v_indices in color_to_vidx.items():
        lats, lons = [], []
        for v_idx in v_indices:
            mmsi = vessels[v_idx]
            vdf = df[df["mmsi"] == mmsi]
            if "timestamp" in df.columns:
                vdf = vdf.sort_values("timestamp")
            if len(vdf) < 2:
                continue
            lats.extend(vdf["latitude"].tolist())
            lons.extend(vdf["longitude"].tolist())
            lats.append(None)
            lons.append(None)
        if lats:
            traces.append(go.Scattermapbox(
                lat=lats, lon=lons,
                mode="lines",
                line=dict(color=color, width=2),
                opacity=0.8,
                showlegend=False,
                hoverinfo="skip",
            ))

    # Markery startowe
    s_lats, s_lons, s_colors, s_texts = [], [], [], []
    for v_idx, mmsi in enumerate(vessels):
        vdf = df[df["mmsi"] == mmsi]
        if "timestamp" in df.columns:
            vdf = vdf.sort_values("timestamp")
        if vdf.empty:
            continue
        first = vdf.iloc[0]
        s_lats.append(float(first["latitude"]))
        s_lons.append(float(first["longitude"]))
        s_colors.append(colors[v_idx])
        is_anomaly = ("label" in vdf.columns) and (vdf["label"] == "anomaly").any()
        s_texts.append(f"MMSI: {mmsi} {'⚠ anomalia' if is_anomaly else '(start)'}")

    if s_lats:
        traces.append(go.Scattermapbox(
            lat=s_lats, lon=s_lons,
            mode="markers",
            marker=dict(size=7, color=s_colors),
            hovertext=s_texts,
            hoverinfo="text",
            showlegend=False,
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        mapbox=dict(
            style="carto-positron",
            zoom=7,
            center=dict(lat=float(df["latitude"].mean()), lon=float(df["longitude"].mean())),
        ),
        height=560,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    return fig


def animation_map(
    df: pd.DataFrame,
    color_map: dict | None = None,
    tail_length: int = 15,
    frame_duration_ms: int = 1000,
    max_steps: int = 300,
) -> go.Figure:
    """
    Animacja ruchu statków z przyciskiem Play i suwakiem timeline.

    Optymalizacja wydajności: zamiast jednego trace na statek na klatkę,
    używa len(COLORS_NORMAL) trace dla śladów (sklejone przez None-separator)
    + jednego trace dla markerów z tablicą kolorów.
    Redukuje liczbę obiektów Plotly ~20× przy 150 statkach.

    Parametry
    ---------
    tail_length       : liczba ostatnich pomiarów tworzących ślad statku
    frame_duration_ms : czas trwania jednej klatki [ms]; 1000 = 1 klatka/sekundę
    max_steps         : maksymalna liczba klatek (dane próbkowane jeśli więcej)
    """
    import numpy as np
    from collections import defaultdict

    if "timestamp" not in df.columns or df.empty:
        return go.Figure()

    df = df.sort_values(["mmsi", "timestamp"])
    vessels = sorted(df["mmsi"].unique())
    n_vessels = len(vessels)

    # Kolor każdego statku
    colors = [
        (color_map[mmsi] if color_map and mmsi in color_map else COLORS_NORMAL[i % len(COLORS_NORMAL)])
        for i, mmsi in enumerate(vessels)
    ]

    # Grupy indeksów statków według koloru (dla śladów)
    color_to_vidx: dict = defaultdict(list)
    for v_idx, color in enumerate(colors):
        color_to_vidx[color].append(v_idx)
    unique_colors = list(color_to_vidx.keys())

    # Wybór kroków czasowych
    all_times = sorted(df["timestamp"].unique())
    if len(all_times) > max_steps:
        indices = [int(i * (len(all_times) - 1) / (max_steps - 1)) for i in range(max_steps)]
        all_times = [all_times[i] for i in indices]
    n_steps = len(all_times)

    # Precompute per-vessel numpy arrays (szybkie searchsorted)
    v_ts_ns: list = []   # timestamp jako int64 ns
    v_lats: list = []
    v_lons: list = []
    has_speed = "speed" in df.columns
    has_course = "course" in df.columns
    has_name = "name" in df.columns
    v_speed: list = []
    v_course: list = []
    v_name: list = []

    for mmsi in vessels:
        vdf = df[df["mmsi"] == mmsi].sort_values("timestamp").reset_index(drop=True)
        v_ts_ns.append(vdf["timestamp"].values.astype("datetime64[ns]").astype(np.int64))
        v_lats.append(vdf["latitude"].values)
        v_lons.append(vdf["longitude"].values)
        v_speed.append(vdf["speed"].values if has_speed else None)
        v_course.append(vdf["course"].values if has_course else None)
        v_name.append(vdf["name"].values if has_name else None)

    # Wektorowe obliczenie pozycji każdego statku dla wszystkich kroków
    # positions[t_idx, v_idx] = indeks ostatniego pomiaru ≤ t, lub -1
    t_ns = np.array(all_times, dtype="datetime64[ns]").astype(np.int64)
    positions = np.full((n_steps, n_vessels), -1, dtype=np.int32)
    for v_idx in range(n_vessels):
        ts = v_ts_ns[v_idx]
        if len(ts) == 0:
            continue
        pos = np.searchsorted(ts, t_ns, side="right") - 1
        positions[:, v_idx] = pos

    def make_frame_traces(t_idx: int) -> list:
        pos_row = positions[t_idx]

        # --- Ślady: jeden trace na kolor, segmenty sklejone przez None ---
        trail_traces = []
        for color in unique_colors:
            lats: list = []
            lons: list = []
            for v_idx in color_to_vidx[color]:
                pos = pos_row[v_idx]
                if pos < 0:
                    continue
                start = max(0, pos - tail_length + 1)
                lats.extend(v_lats[v_idx][start : pos + 1].tolist())
                lons.extend(v_lons[v_idx][start : pos + 1].tolist())
                lats.append(None)   # separator między statkami
                lons.append(None)
            trail_traces.append(go.Scattermapbox(
                lat=lats, lon=lons,
                mode="lines",
                line=dict(color=color, width=2),
                opacity=0.45,
                showlegend=False,
                hoverinfo="skip",
            ))

        # --- Markery: jeden trace, tablice kolorów i hover ---
        m_lats, m_lons, m_colors, m_texts = [], [], [], []
        for v_idx, mmsi in enumerate(vessels):
            pos = pos_row[v_idx]
            if pos < 0:
                continue
            m_lats.append(float(v_lats[v_idx][pos]))
            m_lons.append(float(v_lons[v_idx][pos]))
            m_colors.append(colors[v_idx])
            txt = f"MMSI: {mmsi}"
            if has_name and pd.notna(v_name[v_idx][pos]):
                txt = f"{v_name[v_idx][pos]}<br>" + txt
            if has_speed:
                txt += f"<br>SOG: {v_speed[v_idx][pos]:.1f} kn"
            if has_course:
                txt += f"<br>COG: {v_course[v_idx][pos]:.0f}°"
            m_texts.append(txt)

        marker_trace = go.Scattermapbox(
            lat=m_lats, lon=m_lons,
            mode="markers",
            marker=dict(size=10, color=m_colors),
            hovertext=m_texts,
            hoverinfo="text",
            showlegend=False,
        )

        return trail_traces + [marker_trace]

    fig = go.Figure(data=make_frame_traces(0))
    fig.frames = [
        go.Frame(data=make_frame_traces(t_idx), name=str(all_times[t_idx]))
        for t_idx in range(n_steps)
    ]

    # Slider steps: duration=0 — przeskok natychmiastowy przy przeciąganiu.
    # Prędkość odtwarzania (Play) kontrolowana jest osobno przez frame_duration_ms w buttonie.
    slider_steps = [
        dict(
            args=[[str(all_times[t_idx])],
                  {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
            label=pd.Timestamp(all_times[t_idx]).strftime("%H:%M"),
            method="animate",
        )
        for t_idx in range(n_steps)
    ]

    fig.update_layout(
        mapbox=dict(
            style="carto-positron",
            zoom=7,
            center=dict(lat=float(df["latitude"].mean()), lon=float(df["longitude"].mean())),
        ),
        height=580,
        margin=dict(l=0, r=0, t=10, b=0),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            y=0.02, x=0.01,
            xanchor="left", yanchor="bottom",
            pad=dict(t=0, b=0),
            buttons=[
                dict(
                    label="▶ Play",
                    method="animate",
                    args=[None, {
                        "frame": {"duration": frame_duration_ms, "redraw": True},
                        "fromcurrent": True,
                        "mode": "immediate",
                    }],
                ),
                dict(
                    label="⏸ Pauza",
                    method="animate",
                    args=[[None], {"frame": {"duration": 0}, "mode": "immediate"}],
                ),
            ],
        )],
        sliders=[dict(
            steps=slider_steps,
            active=0,
            currentvalue=dict(prefix="Czas: ", font=dict(size=14), xanchor="center"),
            pad=dict(t=55, b=5),
            len=0.88,
            x=0.06,
        )],
    )

    return fig


def trajectory_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter mapbox z trajektoriami — alternatywa dla folium."""
    color_col = "label" if "label" in df.columns else "mmsi"
    fig = px.line_mapbox(
        df.sort_values(["mmsi", "timestamp"] if "timestamp" in df.columns else "mmsi"),
        lat="latitude", lon="longitude",
        color=color_col,
        hover_data=["mmsi", "speed", "course"],
        mapbox_style="carto-positron",
        zoom=8,
        height=500,
        color_discrete_map={"anomaly": COLOR_ANOMALY, "normal": "#2196F3"},
    )
    return fig
