"""
plot_aemet_stations.py
======================
Visualiza todas las estaciones AEMET en un mapa interactivo HTML.

Uso:
    python plot_aemet_stations.py                          # lee aemet_stations.csv
    python plot_aemet_stations.py --csv otra_ruta.csv      # CSV personalizado
    python plot_aemet_stations.py --out mapa.html          # salida personalizada

Dependencias:
    pip install folium pandas
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import folium
from folium.plugins import MarkerCluster, MiniMap


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CSV = "aemet_stations.csv"
DEFAULT_OUT = "aemet_stations_map.html"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_popup(row: pd.Series) -> str:
    """Construye el HTML del popup de cada marcador."""
    altitud = f"{row.get('altitud', '?')} m" if pd.notna(row.get('altitud')) else "—"
    indsinop = row.get('indsinop', '')
    indsinop_str = f"<br><b>SYNOP:</b> {indsinop}" if pd.notna(indsinop) and str(indsinop).strip() else ""
    return f"""
        <div style="font-family: monospace; font-size: 13px; min-width: 200px;">
            <b style="font-size: 15px;">{row.get('nombre', '—')}</b>
            <hr style="margin: 4px 0;">
            <b>Indicativo:</b> {row.get('indicativo', '—')}<br>
            <b>Provincia:</b>  {row.get('provincia', '—')}<br>
            <b>Altitud:</b>    {altitud}<br>
            <b>Lat:</b>        {row.get('lat', '—'):.4f}°<br>
            <b>Lon:</b>        {row.get('lon', '—'):.4f}°
            {indsinop_str}
        </div>
    """


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(csv_path: str, out_path: str):
    print(f"📂 Leyendo: {csv_path}", flush=True)
    df = pd.read_csv(csv_path)

    # Validar columnas necesarias
    for col in ("lat", "lon", "nombre", "indicativo"):
        if col not in df.columns:
            print(f"❌ Columna '{col}' no encontrada en el CSV.", flush=True)
            sys.exit(1)

    # Eliminar filas sin coordenadas
    df = df.dropna(subset=["lat", "lon"])
    print(f"✅ {len(df)} estaciones con coordenadas válidas", flush=True)

    # ── Construir mapa base ──────────────────────────────────────────────────
    centro = [df["lat"].mean(), df["lon"].mean()]
    m = folium.Map(
        location=centro,
        zoom_start=6,
        tiles="CartoDB Positron",
        control_scale=True,
    )

    # ── Capa de clusters (agrupa puntos cercanos al hacer zoom out) ──────────
    cluster = MarkerCluster(
        name="Estaciones AEMET",
        options={
            "maxClusterRadius": 40,
            "disableClusteringAtZoom": 10,
        }
    )

    # ── Agrupar por provincia para poder filtrar por capa ───────────────────
    provincias = df["provincia"].fillna("DESCONOCIDA").unique()
    colores_provincia = {}
    palette = [
        "#e63946", "#2a9d8f", "#e9c46a", "#f4a261", "#264653",
        "#457b9d", "#a8dadc", "#f1faee", "#6d6875", "#b5838d",
        "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#118ab2",
        "#06d6a0", "#ffd166", "#ef476f", "#073b4c", "#d62828",
    ]
    for i, prov in enumerate(sorted(provincias)):
        colores_provincia[prov] = palette[i % len(palette)]

    # ── Añadir marcadores ────────────────────────────────────────────────────
    for _, row in df.iterrows():
        prov  = str(row.get("provincia", "DESCONOCIDA")).upper()
        color = colores_provincia.get(prov, "#888888")

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=6,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            weight=1.5,
            popup=folium.Popup(build_popup(row), max_width=280),
            tooltip=f"{row.get('indicativo','?')}  —  {row.get('nombre','?')}",
        ).add_to(cluster)

    cluster.add_to(m)

    # ── Minimapa ─────────────────────────────────────────────────────────────
    MiniMap(toggle_display=True, tile_layer="CartoDB Positron").add_to(m)

    # ── Título en el mapa ────────────────────────────────────────────────────
    titulo_html = f"""
    <div style="
        position: fixed;
        top: 12px; left: 50%; transform: translateX(-50%);
        z-index: 1000;
        background: rgba(255,255,255,0.92);
        padding: 8px 20px;
        border-radius: 8px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.15);
        font-family: monospace;
        font-size: 15px;
        font-weight: bold;
        color: #1a1a2e;
        pointer-events: none;
    ">
        🌡 AEMET — Inventario de estaciones climatológicas &nbsp;·&nbsp;
        <span style="font-weight:normal; font-size:13px;">{len(df)} estaciones</span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(titulo_html))

    # ── Estadísticas en sidebar ──────────────────────────────────────────────
    stats_html = f"""
    <div style="
        position: fixed;
        bottom: 30px; left: 12px;
        z-index: 1000;
        background: rgba(255,255,255,0.92);
        padding: 10px 14px;
        border-radius: 8px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.12);
        font-family: monospace;
        font-size: 12px;
        color: #333;
        max-width: 220px;
    ">
        <b>Resumen</b><br>
        Estaciones: <b>{len(df)}</b><br>
        Provincias: <b>{df['provincia'].nunique()}</b><br>
        Alt. media: <b>{pd.to_numeric(df.get('altitud'), errors='coerce').mean():.0f} m</b><br>
        Alt. máx:   <b>{pd.to_numeric(df.get('altitud'), errors='coerce').max():.0f} m</b>
    </div>
    """
    m.get_root().html.add_child(folium.Element(stats_html))

    # ── Guardar ──────────────────────────────────────────────────────────────
    m.save(out_path)
    print(f"\n✅ Mapa guardado: {out_path}", flush=True)
    print(f"   Abre el archivo HTML en tu navegador para verlo.", flush=True)


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]
    parser = argparse.ArgumentParser(description="Mapa interactivo de estaciones AEMET")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="CSV de estaciones AEMET")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Fichero HTML de salida")
    args = parser.parse_args(argv)

    main(csv_path=args.csv, out_path=args.out)
