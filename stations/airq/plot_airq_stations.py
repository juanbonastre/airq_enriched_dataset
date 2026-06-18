"""
plot_airq_stations.py
=====================
Visualiza todas las estaciones de calidad del aire en un mapa interactivo HTML.
Las estaciones se colorean por TIPO_ESTACION y se pueden filtrar por capas.

Uso:
    python plot_airq_stations.py                         # lee airq_stations.csv
    python plot_airq_stations.py --csv otra_ruta.csv
    python plot_airq_stations.py --out mapa.html

Dependencias:
    pip install folium pandas
"""

import sys
import argparse
from pathlib import Path

import pandas as pd
import folium
from folium.plugins import MarkerCluster, MiniMap

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CSV = "airq_stations.csv"
DEFAULT_OUT = "airq_stations_map.html"

# Color por tipo de estación
COLORES_TIPO = {
    "TRAFICO":    "#e63946",   # rojo
    "INDUSTRIAL": "#f4a261",   # naranja
    "FONDO":      "#2a9d8f",   # verde azulado
}
COLOR_DEFAULT = "#888888"

# Icono por tipo de área
ICONOS_AREA = {
    "URBANA":    "building",
    "SUBURBANA": "home",
    "RURAL":     "tree",
}
ICONO_DEFAULT = "circle"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_popup(row: pd.Series) -> str:
    def val(col, default="—"):
        v = row.get(col)
        return str(v).strip() if pd.notna(v) and str(v).strip() not in ("", "nan") else default

    tipo_color = COLORES_TIPO.get(val("TIPO_ESTACION"), COLOR_DEFAULT)
    años = val("años_activa")

    return f"""
        <div style="font-family: monospace; font-size: 12px; min-width: 240px;">
            <b style="font-size: 14px;">{val('NOMBRE')}</b>
            <span style="
                background:{tipo_color}; color:white;
                font-size:10px; padding:1px 6px; border-radius:4px;
                margin-left:6px; vertical-align:middle;
            ">{val('TIPO_ESTACION')}</span>
            <hr style="margin:5px 0;">
            <b>COD_LOCAL:</b>      {val('COD_LOCAL')}<br>
            <b>COD_DEM:</b>        {val('COD_ESTACION_DEM')}<br>
            <b>CCAA:</b>           {val('N_CCAA')}<br>
            <b>Provincia:</b>      {val('N_PROVINCIA')}<br>
            <b>Municipio:</b>      {val('N_MUNICIPIO')}<br>
            <b>Área:</b>           {val('TIPO_AREA')}<br>
            <b>Subárea rural:</b>  {val('TIPO_SUBAREA_RURAL')}<br>
            <b>Zona:</b>           {val('ZONA')}<br>
            <b>Altitud:</b>        {val('ALTITUD')} m<br>
            <b>Lat:</b>            {row.get('LATITUD_G', '—')}<br>
            <b>Lon:</b>            {row.get('LONGITUD_G', '—')}<br>
            <b>Fecha inicio:</b>   {val('FECHA_INI')}<br>
            <b>Fecha fin:</b>      {val('FECHA_FIN')}<br>
            <b>Red:</b>            {val('N_RED')}<br>
            <b>Años activa:</b>    {años}<br>
            <b>Dirección:</b>      {val('DIRECCION')}
        </div>
    """


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(csv_path: str, out_path: str):
    print(f"📂 Leyendo: {csv_path}", flush=True)
    df = pd.read_csv(csv_path)

    # Support both old (Spanish) and new (English) column names
    lat_col = "lat" if "lat" in df.columns else "LATITUD_G"
    lon_col = "lon" if "lon" in df.columns else "LONGITUD_G"
    for col in (lat_col, lon_col):
        if col not in df.columns:
            print(f"❌ Columna '{col}' no encontrada.", flush=True)
            sys.exit(1)

    df = df.dropna(subset=[lat_col, lon_col])
    print(f"✅ {len(df)} estaciones con coordenadas válidas", flush=True)

    # ── Mapa base ─────────────────────────────────────────────────────────────
    centro = [df[lat_col].mean(), df[lon_col].mean()]
    m = folium.Map(
        location=centro,
        zoom_start=6,
        tiles="CartoDB Positron",
        control_scale=True,
    )

    # ── Una capa por tipo de estación + cluster dentro de cada una ───────────
    tipo_col = "station_type" if "station_type" in df.columns else "TIPO_ESTACION"
    tipos = df[tipo_col].fillna("DESCONOCIDO").unique()

    for tipo in sorted(tipos):
        color  = COLORES_TIPO.get(tipo, COLOR_DEFAULT)
        subset = df[df[tipo_col].fillna("DESCONOCIDO") == tipo]

        feature_group = folium.FeatureGroup(name=f"🔵 {tipo}  ({len(subset)})", show=True)
        cluster = MarkerCluster(
            options={"maxClusterRadius": 35, "disableClusteringAtZoom": 11}
        )

        for _, row in subset.iterrows():
            area  = str(row.get("area_type", row.get("TIPO_AREA", ""))).upper()
            icon  = ICONOS_AREA.get(area, ICONO_DEFAULT)
            nombre    = str(row.get("name", row.get("NOMBRE", "?")))
            cod_local = str(row.get("station_id", row.get("COD_LOCAL", "?")))

            folium.CircleMarker(
                location=[row[lat_col], row[lon_col]],
                radius=7,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.80,
                weight=1.5,
                popup=folium.Popup(build_popup(row), max_width=300),
                tooltip=f"{cod_local}  —  {nombre}  [{area}]",
            ).add_to(cluster)

        cluster.add_to(feature_group)
        feature_group.add_to(m)

    # ── Control de capas ─────────────────────────────────────────────────────
    folium.LayerControl(collapsed=False).add_to(m)

    # ── Minimapa ─────────────────────────────────────────────────────────────
    MiniMap(toggle_display=True, tile_layer="CartoDB Positron").add_to(m)

    # ── Título ───────────────────────────────────────────────────────────────
    m.get_root().html.add_child(folium.Element(f"""
    <div style="
        position:fixed; top:12px; left:50%; transform:translateX(-50%);
        z-index:1000; background:rgba(255,255,255,0.93);
        padding:8px 22px; border-radius:8px;
        box-shadow:0 2px 10px rgba(0,0,0,0.15);
        font-family:monospace; font-size:14px; font-weight:bold; color:#1a1a2e;
        pointer-events:none;
    ">
        💨 Estaciones de Calidad del Aire — MITECO &nbsp;·&nbsp;
        <span style="font-weight:normal; font-size:12px;">{len(df)} estaciones</span>
    </div>
    """))

    # ── Leyenda ───────────────────────────────────────────────────────────────
    leyenda_items = "".join(
        f'<div style="margin:3px 0;">'
        f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
        f'background:{color};margin-right:6px;vertical-align:middle;"></span>'
        f'{tipo}</div>'
        for tipo, color in COLORES_TIPO.items()
    )
    m.get_root().html.add_child(folium.Element(f"""
    <div style="
        position:fixed; bottom:30px; left:12px; z-index:1000;
        background:rgba(255,255,255,0.93); padding:10px 14px; border-radius:8px;
        box-shadow:0 2px 10px rgba(0,0,0,0.12);
        font-family:monospace; font-size:12px; color:#333;
    ">
        <b>Tipo de estación</b><br>
        {leyenda_items}
        <hr style="margin:6px 0;">
        <b>Total: {len(df)}</b><br>
        TRAFICO:    {len(df[df['TIPO_ESTACION']=='TRAFICO'])}<br>
        INDUSTRIAL: {len(df[df['TIPO_ESTACION']=='INDUSTRIAL'])}<br>
        FONDO:      {len(df[df['TIPO_ESTACION']=='FONDO'])}
    </div>
    """))

    # ── Guardar ───────────────────────────────────────────────────────────────
    m.save(out_path)
    print(f"\n✅ Mapa guardado: {out_path}", flush=True)
    print(f"   Abre el HTML en tu navegador para verlo.", flush=True)


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]
    parser = argparse.ArgumentParser(description="Mapa interactivo de estaciones de calidad del aire")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    main(csv_path=args.csv, out_path=args.out)
