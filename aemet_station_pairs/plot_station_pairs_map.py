"""
plot_station_pairs_map.py
=========================
Generates a PNG map of all AirQ–AEMET station pairs in Spain.

Output:
    station_pairs_map.png  (saved next to this script)

Usage:
    python plot_station_pairs_map.py

Requirements:
    pip install matplotlib geopandas geodatasets shapely
    (geodatasets downloads NaturalEarth shapefiles on first run)
"""

from __future__ import annotations

import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import geopandas as gpd
import geodatasets
import pandas as pd

warnings.filterwarnings("ignore")

HERE = pathlib.Path(__file__).parent

# ── Load station pair data ────────────────────────────────────────────────────
pairs = pd.read_csv(HERE / "aemet_station_pairs.csv")
airq  = pd.read_csv(HERE / "airq_stations.csv")

# Support both old (Spanish) and new (English) column names in airq_stations.csv
id_col   = "station_id" if "station_id" in airq.columns else "COD_LOCAL"
area_col = "area_type"  if "area_type"  in airq.columns else "TIPO_AREA"
airq_meta = airq[[id_col, area_col]].copy()
airq_meta[id_col] = airq_meta[id_col].astype(str)
pairs["cod_local"] = pairs["cod_local"].astype(str)

df = pairs.merge(airq_meta, left_on="cod_local", right_on=id_col, how="left")
df = df.rename(columns={id_col: "station_id", area_col: "area_type"})

# ── Geography (NaturalEarth 50 m, cached automatically) ──────────────────────
world = gpd.read_file(geodatasets.get_path("naturalearth.land"))
cache = pathlib.Path.home() / ".cache/geodatasets/ne_50m_admin_0_countries.zip"
if cache.exists():
    neighbours = gpd.read_file(cache)
    neighbours = neighbours[neighbours["ISO_A2"].isin(["ES", "PT", "FR", "MA", "DZ", "AD"])]
else:
    neighbours = world  # fallback: just land polygons

# ── Split mainland/Baleares vs Canarias ──────────────────────────────────────
LON_CUT = -11.0
df_main = df[df["airq_lon"] >= LON_CUT].copy()
df_can  = df[df["airq_lon"] <  LON_CUT].copy()

# ── Styling ───────────────────────────────────────────────────────────────────
AREA_COLORS = {
    "URBANA":    "#e05c2d",
    "SUBURBANA": "#3a7fc1",
    "RURAL":     "#44a474",
}
FALLBACK_COLOR = "#888888"

def row_color(tipo_area):
    return AREA_COLORS.get(tipo_area, FALLBACK_COLOR)


# ── Draw helper ───────────────────────────────────────────────────────────────
def draw_panel(ax, df_plot, xlim, ylim, title=None, ms=1.0):
    ax.set_facecolor("#d6eaf8")

    if cache.exists():
        neighbours.plot(ax=ax, color="#f5f0e8", edgecolor="#aaaaaa",
                        linewidth=0.7, zorder=1)
    else:
        world.plot(ax=ax, color="#f5f0e8", edgecolor="#aaaaaa",
                   linewidth=0.7, zorder=1)

    # Pair connector lines
    for _, row in df_plot.iterrows():
        ax.plot(
            [row["airq_lon"], row["aemet_lon"]],
            [row["airq_lat"], row["aemet_lat"]],
            color=row_color(row["area_type"]),
            alpha=0.5, linewidth=1.6, zorder=2,
        )

    # AirQ stations (coloured circles)
    for area, grp in df_plot.groupby("area_type", observed=True):
        ax.scatter(
            grp["airq_lon"], grp["airq_lat"],
            s=34 * ms, marker="o", c=AREA_COLORS.get(area, FALLBACK_COLOR),
            edgecolors="white", linewidths=0.4, zorder=4,
        )

    # AEMET stations on top (shared triangles)
    aemet_uniq = df_plot.drop_duplicates("idema")
    ax.scatter(
        aemet_uniq["aemet_lon"], aemet_uniq["aemet_lat"],
        s=28 * ms, marker="^", c="#444444",
        edgecolors="white", linewidths=0.4, zorder=6,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9, pad=3, fontweight="bold")


# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 13), facecolor="white")

ax_main = fig.add_axes([0.0, 0.12, 1.0, 0.88])
ax_can  = fig.add_axes([0.02, 0.02, 0.25, 0.18])

draw_panel(ax_main, df_main, xlim=(-9.5, 4.8), ylim=(35.7, 44.1))
draw_panel(ax_can,  df_can,  xlim=(-18.2, -13.3), ylim=(27.5, 29.5),
           title="Canary Islands", ms=0.85)

for spine in ax_can.spines.values():
    spine.set_edgecolor("#666666")
    spine.set_linewidth(1.2)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_elements = [
    mlines.Line2D([0], [0], marker="^", color="w", markerfacecolor="#444444",
                  markersize=8, label="AEMET station (meteorological)"),
    mlines.Line2D([0], [0], marker="o", color="w",
                  markerfacecolor=AREA_COLORS["URBANA"],
                  markersize=8, label="Air quality – Urban"),
    mlines.Line2D([0], [0], marker="o", color="w",
                  markerfacecolor=AREA_COLORS["SUBURBANA"],
                  markersize=8, label="Air quality – Suburban"),
    mlines.Line2D([0], [0], marker="o", color="w",
                  markerfacecolor=AREA_COLORS["RURAL"],
                  markersize=8, label="Air quality – Rural"),
    mlines.Line2D([0], [0], color="#888888", alpha=0.6, linewidth=1.2,
                  label="AirQ–AEMET pair"),
]
ax_main.legend(
    handles=legend_elements,
    loc="lower right",
    fontsize=9,
    framealpha=0.92,
    edgecolor="#cccccc",
    title="Legend",
    title_fontsize=9.5,
)

# ── Title & subtitle ──────────────────────────────────────────────────────────
fig.text(0.5, 1.00,
         "Air Quality – Meteorological Station Pairs in Spain",
         ha="center", va="top", fontsize=16, fontweight="bold",
         transform=ax_main.transAxes)
fig.text(0.5, 0.965,
         f"{len(df):,} pairs  ·  {df['cod_local'].nunique():,} air quality stations"
         f"  ·  {df['idema'].nunique():,} AEMET stations"
         f"  ·  mean distance {df['distancia_km'].mean():.1f} km",
         ha="center", va="top", fontsize=10, color="#444444",
         transform=ax_main.transAxes)

# ── Save ──────────────────────────────────────────────────────────────────────
out = HERE / "station_pairs_map.png"
fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved: {out}  ({out.stat().st_size / 1024:.0f} KB)")
