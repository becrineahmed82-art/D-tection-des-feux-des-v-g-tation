import streamlit as st
import folium
from streamlit_folium import st_folium
import numpy as np
import rasterio
from folium.plugins import HeatMap, MiniMap, Fullscreen
import pandas as pd
import os
import glob
import re

# =========================================
# CONFIGURATION GÉNÉRALE
# =========================================
st.set_page_config(
    page_title="Détection des feux de végétation",
    page_icon="🔥",
    layout="wide"
)

# =========================================
# STYLE CSS
# =========================================
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}
h1, h2, h3 {
    color: #1f2937;
}
.custom-card {
    background: white;
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.08);
    border-left: 6px solid #ef4444;
    margin-bottom: 10px;
}
.small-note {
    font-size: 13px;
    color: #6b7280;
}
.legend-box {
    background-color: white;
    padding: 12px;
    border-radius: 12px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.12);
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="custom-card">
    <h1>🔥 Détection des feux de végétation</h1>
    <p class="small-note">
        Application interactive de visualisation, détection et analyse des zones brûlées à partir de rasters .tif
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================
# INITIALISATION
# =========================================
if "burned_coords" not in st.session_state:
    st.session_state.burned_coords = None

if "surface_ha" not in st.session_state:
    st.session_state.surface_ha = 0

if "analyse_faite" not in st.session_state:
    st.session_state.analyse_faite = False

if "zone_analysee" not in st.session_state:
    st.session_state.zone_analysee = None

if "annee_analysee" not in st.session_state:
    st.session_state.annee_analysee = None

if "burned_pixels" not in st.session_state:
    st.session_state.burned_pixels = 0

if "total_pixels" not in st.session_state:
    st.session_state.total_pixels = 0

# =========================================
# CONFIGURATION DES ZONES
# =========================================
zone_options = {
    "Meknès": {
        "slug": "meknes",
        "center": [33.8936, -5.5473],
        "zoom": 11,
        "bounds": [[33.80, -5.70], [33.98, -5.40]]
    },
    "Rabat": {
        "slug": "rabat",
        "center": [34.0209, -6.8416],
        "zoom": 11,
        "bounds": [[33.95, -6.95], [34.10, -6.70]]
    },
    "Fès": {
        "slug": "fes",
        "center": [34.0331, -5.0003],
        "zoom": 11,
        "bounds": [[33.95, -5.15], [34.12, -4.85]]
    },
    "Marrakech": {
        "slug": "marrakech",
        "center": [31.6295, -7.9811],
        "zoom": 11,
        "bounds": [[31.53, -8.12], [31.72, -7.85]]
    },
    "Casablanca": {
        "slug": "casablanca",
        "center": [33.5731, -7.5898],
        "zoom": 11,
        "bounds": [[33.48, -7.72], [33.66, -7.48]]
    },
    "Agadir": {
        "slug": "agadir",
        "center": [30.4278, -9.5981],
        "zoom": 11,
        "bounds": [[30.34, -9.72], [30.51, -9.47]]
    }
}

urban_points = {
    "Meknès": [
        [33.8936, -5.5473, "Meknès centre"],
        [33.8800, -5.5600, "Hamria"],
        [33.9000, -5.5300, "Sidi Baba"]
    ],
    "Rabat": [
        [34.0209, -6.8416, "Rabat centre"],
        [34.0133, -6.8326, "Agdal"],
        [33.9985, -6.8526, "Hassan"]
    ],
    "Fès": [
        [34.0331, -5.0003, "Fès centre"],
        [34.0400, -4.9900, "Ville Nouvelle"],
        [34.0600, -5.0200, "Médina"]
    ],
    "Marrakech": [
        [31.6295, -7.9811, "Marrakech centre"],
        [31.6340, -8.0080, "Médina"],
        [31.6410, -7.9990, "Guéliz"]
    ],
    "Casablanca": [
        [33.5731, -7.5898, "Casablanca centre"],
        [33.5890, -7.6110, "Maarif"],
        [33.6040, -7.6320, "Anfa"]
    ],
    "Agadir": [
        [30.4278, -9.5981, "Agadir centre"],
        [30.4200, -9.6100, "Talborjt"],
        [30.4400, -9.5700, "Hay Mohammadi"]
    ]
}

# =========================================
# FONCTIONS
# =========================================
@st.cache_data
def get_available_years(zone_slug):
    pattern = f"burned_{zone_slug}_*.tif"
    files = glob.glob(pattern)

    years = []
    for file_name in files:
        match = re.search(rf"burned_{zone_slug}_(\d{{4}})\.tif$", os.path.basename(file_name))
        if match:
            years.append(int(match.group(1)))

    return sorted(list(set(years)))


@st.cache_data
def load_burned_stats_from_tif(tif_path, sample_limit=1500):
    with rasterio.open(tif_path) as src:
        data = src.read(1)

        burned_mask = data == 1
        burned_pixels = int(np.sum(burned_mask))
        total_pixels = int(data.size)

        rows, cols = np.where(burned_mask)

        if len(rows) == 0:
            coords = []
        else:
            if len(rows) > sample_limit:
                idx = np.random.choice(len(rows), sample_limit, replace=False)
                rows = rows[idx]
                cols = cols[idx]

            xs, ys = src.xy(rows, cols)
            coords = list(zip(ys, xs))

        surface_ha = burned_pixels * 100 / 10000
        percent_burned = (burned_pixels / total_pixels * 100) if total_pixels > 0 else 0

        return {
            "coords": coords,
            "burned_pixels": burned_pixels,
            "total_pixels": total_pixels,
            "surface_ha": surface_ha,
            "percent_burned": percent_burned
        }


@st.cache_data
def build_time_series(zone_slug, years):
    records = []

    for year in years:
        tif_file = f"burned_{zone_slug}_{year}.tif"
        if os.path.exists(tif_file):
            stats = load_burned_stats_from_tif(tif_file)
            records.append({
                "Année": year,
                "Surface brûlée (ha)": round(stats["surface_ha"], 2),
                "Pixels brûlés": stats["burned_pixels"],
                "Pourcentage brûlé (%)": round(stats["percent_burned"], 2)
            })

    if len(records) == 0:
        return pd.DataFrame()

    return pd.DataFrame(records).sort_values("Année")


# =========================================
# SIDEBAR
# =========================================
st.sidebar.header("⚙️ Paramètres")

zone_choisie = st.sidebar.selectbox(
    "Choisir la zone d'étude",
    list(zone_options.keys())
)

zone_slug = zone_options[zone_choisie]["slug"]
annees_disponibles = get_available_years(zone_slug)

if len(annees_disponibles) == 0:
    st.sidebar.warning(f"Aucun raster trouvé pour {zone_choisie}.")
    annee = None
else:
    annee = st.sidebar.selectbox(
        "Choisir l'année",
        annees_disponibles,
        index=len(annees_disponibles) - 1
    )

fond_carte = st.sidebar.selectbox(
    "Fond de carte",
    ["OpenStreetMap", "Satellite"],
    index=0
)

st.sidebar.markdown("---")
show_urban = st.sidebar.checkbox("Afficher les zones urbaines", value=True)
show_admin = st.sidebar.checkbox("Afficher l'emprise de la zone", value=True)
show_heatmap = st.sidebar.checkbox("Afficher la heatmap", value=True)
show_burned_points = st.sidebar.checkbox("Afficher les points brûlés", value=True)

st.sidebar.markdown("---")
analyser = st.sidebar.button("🚀 Lancer l'analyse", type="primary", use_container_width=True)

# =========================================
# ANALYSE
# =========================================
if analyser:
    if annee is None:
        st.error(f"Aucune donnée disponible pour {zone_choisie}.")
        st.session_state.analyse_faite = False
        st.session_state.burned_coords = None
        st.session_state.surface_ha = 0
        st.session_state.burned_pixels = 0
        st.session_state.total_pixels = 0
    else:
        tif_file = f"burned_{zone_slug}_{annee}.tif"

        with st.spinner(f"Chargement des données pour {zone_choisie} - {annee}..."):
            if not os.path.exists(tif_file):
                st.error(f"Fichier introuvable : {tif_file}")
                st.session_state.analyse_faite = False
                st.session_state.burned_coords = None
                st.session_state.surface_ha = 0
                st.session_state.burned_pixels = 0
                st.session_state.total_pixels = 0
            else:
                try:
                    stats = load_burned_stats_from_tif(tif_file)

                    st.session_state.burned_coords = stats["coords"]
                    st.session_state.surface_ha = stats["surface_ha"]
                    st.session_state.burned_pixels = stats["burned_pixels"]
                    st.session_state.total_pixels = stats["total_pixels"]
                    st.session_state.analyse_faite = True
                    st.session_state.zone_analysee = zone_choisie
                    st.session_state.annee_analysee = annee

                    st.sidebar.success(
                        f"{zone_choisie} {annee} : {stats['burned_pixels']} pixels brûlés | {stats['surface_ha']:.2f} ha"
                    )

                except Exception as e:
                    st.sidebar.error(f"Erreur : {e}")
                    st.session_state.analyse_faite = False

# =========================================
# SÉRIES TEMPORELLES
# =========================================
df_series = build_time_series(zone_slug, annees_disponibles) if len(annees_disponibles) > 0 else pd.DataFrame()

current_percent = 0
if (
    st.session_state.analyse_faite
    and st.session_state.total_pixels > 0
    and st.session_state.zone_analysee == zone_choisie
    and st.session_state.annee_analysee == annee
):
    current_percent = st.session_state.burned_pixels / st.session_state.total_pixels * 100

previous_surface = None
if not df_series.empty and annee is not None and annee in df_series["Année"].values:
    current_index = df_series.index[df_series["Année"] == annee].tolist()
    if len(current_index) > 0:
        idx = current_index[0]
        if idx > df_series.index.min():
            previous_surface = df_series.loc[idx - 1, "Surface brûlée (ha)"]

delta_surface = None
if previous_surface is not None and st.session_state.analyse_faite:
    delta_surface = st.session_state.surface_ha - previous_surface

# =========================================
# INDICATEURS
# =========================================
col1, col2, col3, col4 = st.columns(4)

col1.metric("Zone", zone_choisie)
col2.metric("Année sélectionnée", annee if annee is not None else "Aucune")

if (
    st.session_state.analyse_faite
    and st.session_state.zone_analysee == zone_choisie
    and st.session_state.annee_analysee == annee
):
    col3.metric(
        "Surface brûlée (ha)",
        f"{st.session_state.surface_ha:.2f}",
        None if delta_surface is None else f"{delta_surface:+.2f} ha"
    )
    col4.metric("Pourcentage brûlé", f"{current_percent:.2f}%")
else:
    col3.metric("Surface brûlée (ha)", "Non analysé")
    col4.metric("Pourcentage brûlé", "Non analysé")

st.markdown("---")

# =========================================
# ONGLETS
# =========================================
tab1, tab2, tab3 = st.tabs(["🗺️ Carte", "📈 Analyses", "🧾 Données"])

# =========================================
# ONGLET CARTE
# =========================================
with tab1:
    center = zone_options[zone_choisie]["center"]
    zoom_start = zone_options[zone_choisie]["zoom"]
    bounds = zone_options[zone_choisie]["bounds"]

    m = folium.Map(
        location=center,
        zoom_start=zoom_start,
        control_scale=True,
        tiles=None
    )

    if fond_carte == "OpenStreetMap":
        folium.TileLayer(
            tiles="OpenStreetMap",
            name="OpenStreetMap",
            control=True
        ).add_to(m)
    else:
        folium.TileLayer(
            tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
            attr="Google Satellite",
            name="Satellite",
            control=True
        ).add_to(m)

    if show_admin:
        folium.Rectangle(
            bounds=bounds,
            color="blue",
            weight=2,
            fill=True,
            fill_opacity=0.08,
            popup=f"{zone_choisie} - Zone d'étude"
        ).add_to(m)

    if show_urban:
        for lat, lon, nom in urban_points.get(zone_choisie, []):
            folium.Marker(
                location=[lat, lon],
                popup=nom,
                icon=folium.Icon(color="red", icon="home", prefix="fa")
            ).add_to(m)

    if (
        st.session_state.analyse_faite
        and st.session_state.burned_coords
        and st.session_state.zone_analysee == zone_choisie
        and st.session_state.annee_analysee == annee
    ):
        if show_heatmap:
            heat_data = [[lat, lon, 1] for lat, lon in st.session_state.burned_coords]
            HeatMap(
                heat_data,
                radius=18,
                blur=12,
                name="Heatmap zones brûlées"
            ).add_to(m)

        if show_burned_points:
            for lat, lon in st.session_state.burned_coords:
                folium.CircleMarker(
                    location=[lat, lon],
                    radius=2,
                    color="darkred",
                    fill=True,
                    fill_color="red",
                    fill_opacity=0.75
                ).add_to(m)

    Fullscreen(position="topright").add_to(m)
    MiniMap(toggle_display=True).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds(bounds)

    c1, c2 = st.columns([4, 1.2])

    with c1:
        st_folium(m, width=1000, height=620)

    with c2:
        st.markdown("""
        <div class="legend-box">
            <b>Légende</b><br><br>
            🔴 <b>Points brûlés</b><br>
            🌡️ <b>Heatmap</b><br>
            🏠 <b>Zone urbaine</b><br>
            🟦 <b>Emprise de la zone</b><br><br>
            <b>Fond :</b> OSM ou Satellite
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if not df_series.empty:
            best_year = df_series.loc[df_series["Surface brûlée (ha)"].idxmax(), "Année"]
            best_value = df_series["Surface brûlée (ha)"].max()

            st.markdown(f"""
            <div class="legend-box">
                <b>Résumé rapide</b><br><br>
                Zone : <b>{zone_choisie}</b><br>
                Années dispo : <b>{", ".join(map(str, annees_disponibles))}</b><br>
                Année max : <b>{best_year}</b><br>
                Max brûlé : <b>{best_value:.2f} ha</b>
            </div>
            """, unsafe_allow_html=True)

# =========================================
# ONGLET ANALYSES
# =========================================
with tab2:
    st.subheader("Analyse temporelle")

    if df_series.empty:
        st.warning("Aucune série temporelle disponible pour cette zone.")
    else:
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("### Courbe d'évolution de la surface brûlée")
            chart_df = df_series.set_index("Année")[["Surface brûlée (ha)"]]
            st.line_chart(chart_df, height=320)

        with c2:
            st.markdown("### Histogramme des surfaces brûlées")
            bar_df = df_series.set_index("Année")[["Surface brûlée (ha)"]]
            st.bar_chart(bar_df, height=320)

        st.markdown("### Évolution du pourcentage brûlé")
        pct_df = df_series.set_index("Année")[["Pourcentage brûlé (%)"]]
        st.line_chart(pct_df, height=300)

        if (
            st.session_state.analyse_faite
            and st.session_state.zone_analysee == zone_choisie
            and st.session_state.annee_analysee == annee
        ):
            st.markdown("### Lecture rapide")
            if delta_surface is None:
                st.info(
                    f"Pour {zone_choisie} en {annee}, la surface brûlée estimée est de "
                    f"{st.session_state.surface_ha:.2f} ha."
                )
            else:
                tendance = "augmentation" if delta_surface > 0 else "diminution"
                st.info(
                    f"Pour {zone_choisie} en {annee}, la surface brûlée estimée est de "
                    f"{st.session_state.surface_ha:.2f} ha, soit une {tendance} de "
                    f"{abs(delta_surface):.2f} ha par rapport à l'année précédente disponible."
                )

# =========================================
# ONGLET DONNÉES
# =========================================
with tab3:
    st.subheader("Tableau récapitulatif")

    if df_series.empty:
        st.warning("Aucune donnée tabulaire disponible.")
    else:
        st.dataframe(df_series, use_container_width=True)

        csv = df_series.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Télécharger le tableau CSV",
            data=csv,
            file_name=f"statistiques_feux_{zone_slug}.csv",
            mime="text/csv"
        )

    st.markdown("### Fichiers détectés pour cette zone")
    if len(annees_disponibles) == 0:
        st.write("Aucun fichier .tif trouvé.")
    else:
        for y in annees_disponibles:
            st.write(f"- burned_{zone_slug}_{y}.tif")

st.markdown("---")
st.caption(
    "Le fond de carte peut être OpenStreetMap ou Satellite. "
    "Les courbes sont construites automatiquement à partir des fichiers .tif disponibles pour chaque zone."
)