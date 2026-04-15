"""
AIS Anomaly Explorer — aplikacja Streamlit do wizualizacji trajektorii AIS.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import pandas as pd
from streamlit_folium import st_folium

from src.data.loader import load_csv, load_pickle, load_sample
from src.data.aggregator import aggregate_trajectories, vessel_summary
from src.viz.map import trajectory_map, speed_course_plot, trajectory_scatter, assign_colors, animation_map

# Emoji dopasowane kolejnością do COLORS_NORMAL w map.py
_COLOR_EMOJI = ["🟦", "🟩", "🟧", "🟪", "🔵", "🟢", "🟠", "⬛"]


# ---------------------------------------------------------------------------
# Funkcje pomocnicze (muszą być przed użyciem w widgetach Streamlit)
# ---------------------------------------------------------------------------
def _mmsi_label(data: pd.DataFrame, mmsi: int) -> str:
    rows = data[data["mmsi"] == mmsi]
    if rows.empty:
        return str(mmsi)
    row = rows.iloc[0]
    parts = [str(mmsi)]
    if "name" in data.columns and pd.notna(row.get("name", "")):
        name = str(row["name"]).strip()
        if name:
            parts.append(name)
    if "ship_type" in data.columns and pd.notna(row.get("ship_type", "")):
        parts.append(f"[{row['ship_type']}]")
    return " · ".join(parts)

# ---------------------------------------------------------------------------
# Konfiguracja strony
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AIS Anomaly Explorer",
    page_icon="🚢",
    layout="wide",
)

st.title("🚢 AIS Anomaly Explorer")
st.caption("Wizualizacja trajektorii statków z danych AIS — projekt Uniwersytetu Morskiego / TASK / PG")

# ---------------------------------------------------------------------------
# Pasek boczny — źródło danych
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Źródło danych")
    source = st.radio(
        "Wybierz źródło:",
        ["Dane przykładowe (syntetyczne)", "Plik lokalny (data/processed/)",
         "Plik CSV (upload)", "Plik pickle (DTU, upload)"],
    )

    df_raw: pd.DataFrame | None = None

    if source == "Dane przykładowe (syntetyczne)":
        df_raw = load_sample()
        st.success("Wczytano dane przykładowe (3 statki, jeden z anomalią)")

    elif source == "Plik lokalny (data/processed/)":
        processed_dir = Path(__file__).parent / "data" / "processed"
        local_files = sorted(processed_dir.glob("*.csv"))
        if not local_files:
            st.warning("Brak plików w data/processed/")
            st.code("python3 scripts/preprocess_dma.py --zip aisdk-2025-02-27.zip --hours 2 --area denmark")
        else:
            chosen = st.selectbox("Plik:", [f.name for f in local_files])
            fpath = processed_dir / chosen
            size_mb = fpath.stat().st_size / 1e6
            st.caption(f"Rozmiar: {size_mb:.1f} MB")
            if st.button("Wczytaj"):
                with st.spinner("Wczytuję..."):
                    df_raw = load_csv(fpath)
                st.success(f"Wczytano {len(df_raw):,} rekordów")

    elif source == "Plik CSV (upload)":
        uploaded = st.file_uploader("Wgraj plik CSV", type=["csv"])
        if uploaded:
            with st.spinner("Wczytuję..."):
                df_raw = load_csv(uploaded)
            st.success(f"Wczytano {len(df_raw):,} rekordów")

    elif source == "Plik pickle (DTU, upload)":
        uploaded = st.file_uploader("Wgraj plik pickle", type=["pkl", "pickle", ""])
        if uploaded:
            import tempfile, os
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            df_raw = load_pickle(tmp_path)
            os.unlink(tmp_path)
            st.success(f"Wczytano {len(df_raw):,} rekordów")

    # Przechowuj dane w session_state żeby nie ginęły po każdej interakcji
    if df_raw is not None:
        st.session_state["df_raw"] = df_raw

df_raw: pd.DataFrame | None = st.session_state.get("df_raw")

# ---------------------------------------------------------------------------
# Główna zawartość
# ---------------------------------------------------------------------------
if df_raw is None:
    st.info("Wybierz źródło danych w panelu po lewej stronie.")
    st.stop()

# ---------------------------------------------------------------------------
# Panel filtrów — wspólny dla wszystkich zakładek
# ---------------------------------------------------------------------------
with st.expander("🔧 Filtry i agregacja", expanded=True):
    col_type, col_vessels, col_pts, col_time = st.columns(4)

    # --- Filtr: typ statku ---
    with col_type:
        if "ship_type" in df_raw.columns:
            all_types = sorted(df_raw["ship_type"].dropna().unique())
            # Domyślnie ukryj "Undefined" i puste
            default_types = [t for t in all_types if str(t).lower() not in ("undefined", "nan", "")]
            selected_types = st.multiselect(
                "Typ statku",
                options=all_types,
                default=default_types if default_types else all_types,
            )
        else:
            selected_types = None
            st.caption("Brak kolumny ship_type")

    # --- Filtr: liczba statków na mapie ---
    with col_vessels:
        max_vessels = st.slider(
            "Max statków na mapie",
            min_value=10, max_value=500, value=150, step=10,
        )

    # --- Downsampling: punkty per trajektoria ---
    with col_pts:
        max_pts = st.slider(
            "Max punktów / trajektoria",
            min_value=20, max_value=500, value=150, step=10,
        )

    # --- Filtr: zakres czasu ---
    with col_time:
        if "timestamp" in df_raw.columns:
            t_min = df_raw["timestamp"].min()
            t_max = df_raw["timestamp"].max()
            if pd.notna(t_min) and pd.notna(t_max) and t_min < t_max:
                t_range = st.slider(
                    "Zakres czasu",
                    min_value=t_min.to_pydatetime(),
                    max_value=t_max.to_pydatetime(),
                    value=(t_min.to_pydatetime(), t_max.to_pydatetime()),
                    format="HH:mm",
                )
            else:
                t_range = None
        else:
            t_range = None
            st.caption("Brak kolumny timestamp")

# ---------------------------------------------------------------------------
# Zastosowanie filtrów
# ---------------------------------------------------------------------------
df = df_raw.copy()

if selected_types is not None and "ship_type" in df.columns:
    df = df[df["ship_type"].isin(selected_types)]

if t_range is not None and "timestamp" in df.columns:
    df = df[df["timestamp"].between(pd.Timestamp(t_range[0]), pd.Timestamp(t_range[1]))]

# Metryki po filtracji
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rekordów po filtrach", f"{len(df):,}")
m2.metric("Unikalnych statków", df["mmsi"].nunique())
if "ship_type" in df.columns:
    m3.metric("Typów statków", df["ship_type"].nunique())
if "label" in df.columns:
    m4.metric("Pkt anomalne", int((df["label"] == "anomaly").sum()))

st.divider()

# ---------------------------------------------------------------------------
# Agregacja do wizualizacji
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Agregacja trajektorii...")
def get_aggregated(df_hash_key: int, max_v: int, max_p: int) -> pd.DataFrame:
    # df_hash_key to hash df — używamy go tylko jako klucz cache'a
    return aggregate_trajectories(df, max_vessels=max_v, max_points_per_vessel=max_p)

# Prosta suma kontrolna jako klucz cache
_cache_key = hash((len(df), tuple(df.columns.tolist()), max_vessels, max_pts))
df_agg = aggregate_trajectories(df, max_vessels=max_vessels, max_points_per_vessel=max_pts)

st.caption(
    f"Wizualizacja: **{df_agg['mmsi'].nunique()}** statków · "
    f"**{len(df_agg):,}** punktów "
    f"(z {df['mmsi'].nunique()} statków / {len(df):,} pkt po filtrach)"
)

# ---------------------------------------------------------------------------
# Stabilne kolory — wspólne dla mapy i animacji
# ---------------------------------------------------------------------------
all_mmsi = sorted(df_agg["mmsi"].unique().tolist())
mmsi_colors = assign_colors(all_mmsi)

# ---------------------------------------------------------------------------
# Zakładki
# ---------------------------------------------------------------------------
tab_map, tab_anim, tab_ts, tab_summary, tab_data = st.tabs(
    ["🗺 Mapa trajektorii", "▶ Animacja", "📈 Szeregi czasowe", "📊 Statystyki statków", "📋 Dane"]
)

# --- Mapa ---
with tab_map:
    map_col, ctrl_col = st.columns([4, 1])

    with ctrl_col:
        map_type = st.radio("Silnik mapy", ["Folium", "Plotly Mapbox"])
        if df_agg["mmsi"].nunique() > 100:
            st.warning(f"Dużo statków ({df_agg['mmsi'].nunique()}) — mapa może być wolna.")

        st.divider()
        st.caption("Widoczne statki")

        _sel_key = "map_sel_mmsi"
        if _sel_key not in st.session_state or not all(
            m in all_mmsi for m in st.session_state[_sel_key]
        ):
            st.session_state[_sel_key] = all_mmsi

        all_checked = len(st.session_state[_sel_key]) == len(all_mmsi)
        if st.button(
            "Odznacz wszystkie" if all_checked else "Zaznacz wszystkie",
            use_container_width=True,
        ):
            st.session_state[_sel_key] = [] if all_checked else all_mmsi

        _mmsi_idx = {m: i for i, m in enumerate(all_mmsi)}
        sel_mmsi = st.multiselect(
            "Widoczne statki",
            options=all_mmsi,
            key=_sel_key,
            format_func=lambda x: (
                _COLOR_EMOJI[_mmsi_idx[x] % len(_COLOR_EMOJI)]
                + " " + _mmsi_label(df_agg, x)
            ),
            label_visibility="collapsed",
        )

        df_map = df_agg[df_agg["mmsi"].isin(sel_mmsi)] if sel_mmsi else df_agg

    with map_col:
        if map_type == "Folium":
            with st.spinner("Renderuję mapę..."):
                fmap = trajectory_map(df_map, color_map=mmsi_colors)
            st_folium(fmap, width=None, height=560, returned_objects=[])
        else:
            if "timestamp" not in df_map.columns:
                st.warning("Brak kolumny timestamp.")
            fig = trajectory_scatter(df_map)
            st.plotly_chart(fig, use_container_width=True)

# --- Animacja ---
with tab_anim:
    if "timestamp" not in df_agg.columns:
        st.warning("Brak kolumny timestamp — animacja niedostępna.")
    else:
        # Statki z zaznaczenia na mapie (lub wszystkie)
        anim_mmsi = st.session_state.get("map_sel_mmsi") or all_mmsi
        df_anim = df_agg[df_agg["mmsi"].isin(anim_mmsi)]
        n_vessels_anim = df_anim["mmsi"].nunique()
        n_times_anim = df_anim["timestamp"].nunique()

        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 2, 2, 1])

        with ctrl1:
            speed_mult = st.select_slider(
                "Prędkość odtwarzania",
                options=[0.25, 0.5, 1, 2, 5, 10],
                value=st.session_state.get("anim_speed_mult", 1),
                format_func=lambda x: f"{x}×",
                key="anim_speed_mult",
            )
            frame_ms = int(1000 / speed_mult)

        with ctrl2:
            tail_len = st.slider(
                "Długość śladu [pomiary]",
                min_value=3, max_value=30,
                value=st.session_state.get("anim_tail_len", 15),
                key="anim_tail_len",
            )

        with ctrl3:
            t_min_a = df_anim["timestamp"].min()
            t_max_a = df_anim["timestamp"].max()
            span_min = (t_max_a - t_min_a).total_seconds() / 60
            n_steps_shown = min(n_times_anim, 300)
            playback_sec = n_steps_shown * frame_ms / 1000
            compression = int((span_min * 60) / playback_sec) if playback_sec > 0 else 1
            st.metric(
                "Kompresja czasu",
                f"{compression}×",
                help=f"{span_min:.0f} min danych → {playback_sec/60:.1f} min odtwarzania",
            )
            st.caption(
                f"Statki: **{n_vessels_anim}** · Kroki: **{n_steps_shown}**"
            )

        with ctrl4:
            st.write("")  # wyrównanie pionowe
            st.write("")
            build_clicked = st.button("Generuj", type="primary", use_container_width=True)

        # Klucz identyfikujący bieżące parametry animacji
        anim_key = (
            tuple(sorted(anim_mmsi)),
            tuple(sorted(mmsi_colors.items())),
            tail_len,
            frame_ms,
        )

        # Przebuduj tylko gdy kliknięto przycisk lub nie ma jeszcze figury
        if build_clicked or "anim_fig" not in st.session_state:
            if n_vessels_anim > 40:
                st.warning(
                    f"Generowanie animacji dla {n_vessels_anim} statków może chwilę potrwać."
                )
            with st.spinner("Generuję animację..."):
                st.session_state["anim_fig"] = animation_map(
                    df_anim,
                    color_map=mmsi_colors,
                    tail_length=tail_len,
                    frame_duration_ms=frame_ms,
                )
                st.session_state["anim_fig_key"] = anim_key
        elif st.session_state.get("anim_fig_key") != anim_key:
            st.info("Parametry uległy zmianie — kliknij **Generuj** aby zaktualizować animację.")

        if "anim_fig" in st.session_state:
            st.plotly_chart(st.session_state["anim_fig"], use_container_width=True)

# --- Szeregi czasowe ---
with tab_ts:
    if "timestamp" not in df.columns:
        st.warning("Brak kolumny timestamp.")
    else:
        mmsi_options = sorted(df["mmsi"].unique())
        mmsi_choice = st.selectbox("Wybierz statek (MMSI):", mmsi_options,
                                   format_func=lambda x: _mmsi_label(df, x))
        fig_ts = speed_course_plot(df, mmsi=mmsi_choice)
        st.plotly_chart(fig_ts, use_container_width=True)

        vdf = df[df["mmsi"] == mmsi_choice]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Śr. SOG [kn]", f"{vdf['speed'].mean():.1f}")
        c2.metric("Max SOG [kn]", f"{vdf['speed'].max():.1f}")
        c3.metric("Punkty AIS", len(vdf))
        if "ship_type" in vdf.columns:
            c4.metric("Typ statku", str(vdf["ship_type"].iloc[0]))

# --- Statystyki statków ---
with tab_summary:
    summary = vessel_summary(df)
    st.dataframe(
        summary.sort_values("n_points", ascending=False),
        use_container_width=True,
        height=500,
    )
    csv_s = summary.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Pobierz statystyki CSV", csv_s, "vessel_summary.csv", "text/csv")

# --- Dane surowe ---
with tab_data:
    st.dataframe(df.head(50_000), use_container_width=True, height=500)
    st.caption("Wyświetlono max 50 000 wierszy.")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Pobierz przefiltrowane dane CSV", csv_bytes, "ais_filtered.csv", "text/csv")
