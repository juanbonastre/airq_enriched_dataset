#!/usr/bin/env python3
"""
generate_segregated_dataset_plots.py
=========================
Generates publication-quality figures describing the four datasets used in the
study: AIRQ (hourly air quality), AEMET (daily meteorology), MITMA (daily
mobility), and FESTIVOS (Spanish public holidays).

Figures are saved as PNG (300 dpi) in airq_esp/data/figures/.

Usage:
    .venv.3.12/bin/python3 airq_esp/data/generate_segregated_dataset_plots.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE          = Path(__file__).parent
AEMET_DIR     = BASE / "aemet/data/stations"
AIRQ_DIR      = BASE / "airq/data/stations"
MITMA_DIR     = BASE / "mitma_movility/data/trips"
FESTIVOS_FILE  = BASE / "holidays/holidays_spain.csv"
PAIRS_FILE     = BASE / "aemet_station_pairs/aemet_station_pairs.csv"
OUT_DIR       = BASE / "figures"
OUT_DIR.mkdir(exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
# Font sizes increased for figure readability (reviewer request, R2 Q5).
plt.rcParams.update({
    "savefig.dpi"      : 300,
    "figure.dpi"       : 120,
    "font.family"      : "DejaVu Sans",
    "font.size"        : 14,
    "axes.labelsize"   : 14,
    "axes.titlesize"   : 16,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "xtick.labelsize"  : 13,
    "ytick.labelsize"  : 13,
    "legend.fontsize"  : 12,
    "legend.title_fontsize": 12,
    "legend.framealpha": 0.5,
    "figure.titlesize" : 18,
    "figure.constrained_layout.use": True,
    "axes.unicode_minus": True,   # use U+2212 minus sign (not hyphen) on auto tick labels
})

# Typographic minus sign (U+2212) for manually formatted, possibly-negative labels.
MINUS = "\u2212"


def _minus(s: str) -> str:
    """Swap ASCII hyphen-minus for a typographic minus sign in display strings."""
    return s.replace("-", MINUS)


# Display labels for pollutants with proper mathtext subscripts (e.g. NO$_2$).
POLLUTANT_LABELS = {
    "NO2": "NO$_2$", "NOx": "NO$_x$", "PM10": "PM$_{10}$", "PM25": "PM$_{2.5}$",
    "O3": "O$_3$", "CO": "CO", "SO2": "SO$_2$", "C6H6": "C$_6$H$_6$",
}


def _pol(p: str) -> str:
    """Return the mathtext display label for a pollutant code."""
    return POLLUTANT_LABELS.get(p, p)


def _grp(n) -> str:
    """Format an integer with a thousands separator only for 5+ digit magnitudes."""
    n = int(round(n))
    s = f"{abs(n):,}" if abs(n) >= 10000 else str(abs(n))
    return f"{MINUS}{s}" if n < 0 else s

# Font size for in-axes data annotations that the rcParams above cannot govern
# (e.g. heatmap cell values, day-type percentage deltas, off-chart guideline
# labels, network node labels). Centralised here so every figure stays uniform.
ANNOT_SIZE = 12

C = {                           # colour palette
    "NO2"          : "#2166ac",
    "NOx"          : "#4393c3",
    "PM10"         : "#d6604d",
    "PM25"         : "#f4a582",
    "O3"           : "#4dac26",
    "CO"           : "#b8860b",
    "SO2"          : "#762a83",
    "C6H6"         : "#e08214",
    "temp_mean"    : "#f46d43",
    "precip"       : "#74add1",
    "wind_speed"   : "#4dac26",
    "humidity_mean": "#8073ac",
    "mobility"     : "#1b7837",
    "weekday"      : "#4575b4",
    "weekend"      : "#d73027",
    "nat_hol"      : "#fdae61",
    "reg_hol"      : "#fee090",
    "grey"         : "#aaaaaa",
}

# All air quality pollutants and their display units
AIRQ_COLS  = ["NO2", "NOx", "PM10", "PM25", "O3", "CO", "SO2", "C6H6"]
AIRQ_UNITS = {
    "NO2": "µg/m³", "NOx": "µg/m³", "PM10": "µg/m³", "PM25": "µg/m³",
    "O3":  "µg/m³", "CO":  "mg/m³",  "SO2":  "µg/m³", "C6H6": "µg/m³",
}

# WHO AQG 2021 and EU Directive 2008/50/EC reference values (annual unless noted)
AQ_GUIDELINES: dict[str, dict[str, float]] = {
    # ── Annual-mean limits (µg/m³) unless noted ──────────────────────
    # WHO  = WHO 2021 Air Quality Guidelines (annual mean)
    #        https://www.who.int/publications/i/item/9789240034228
    # EU   = Current EU limit (Directive 2008/50/EC)
    #        https://eur-lex.europa.eu/eli/dir/2008/50/oj
    # EU30 = EU 2030 limit (Directive (EU) 2024/2881, Annex I Table 1)
    #        https://eur-lex.europa.eu/eli/dir/2024/2881/oj
    "NO2":  {"WHO": 10.0,  "EU": 40.0,  "EU30": 20.0},
    "PM10": {"WHO": 15.0,  "EU": 40.0,  "EU30": 20.0},
    "PM25": {"WHO":  5.0,  "EU": 25.0,  "EU30": 10.0},
    "O3":   {"WHO": 60.0,  "EU": 120.0, "EU30": 120.0},  # 8-hour peak-season; EU30 unchanged
    "SO2":  {"WHO": 40.0,  "EU": 125.0, "EU30": 20.0},   # 24-hour WHO/EU; EU30 new annual limit
    "CO":   {"WHO":  4.0,  "EU": 10.0,  "EU30": 10.0},   # mg/m³, 24-hour WHO; 8-hour EU (unchanged)
    "C6H6": {"EU":   5.0,  "EU30":  3.4},
    "NOx":  {},
}

SEASON_LABELS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Autumn"}
SEASON_COLORS = {1: "#74add1", 2: "#a6d96a", 3: "#fdae61", 4: "#d73027"}

def month_to_season(month: int) -> int:
    return {12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2,
            6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4}[month]


def savefig(name: str) -> None:
    path = OUT_DIR / name
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
    print(f"  → {path.name}")


def savecsv(df: pd.DataFrame, name: str, index: bool = True) -> None:
    path = OUT_DIR / name
    df.to_csv(path, index=index)
    print(f"  → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_airq() -> pd.DataFrame:
    """
    Load all air-quality station files.
    Returns a DataFrame with columns: date (hourly), NO2, NOx, PM10, PM25,
    O3, CO, SO2, C6H6, station_id.
    """
    print("  Loading AIRQ … ", end="", flush=True)
    want = set(AIRQ_COLS)
    dfs = []
    for f in sorted(AIRQ_DIR.glob("*.csv")):
        try:
            airq_hdr = pd.read_csv(f, nrows=0).columns.tolist()
            airq_idx = "date" if "date" in airq_hdr else "datetime"
            df = pd.read_csv(f, usecols=lambda c: c in want | {airq_idx},
                             parse_dates=[airq_idx], low_memory=False)
            df = df.rename(columns={airq_idx: "date"})
            df["station_id"] = f.stem
            dfs.append(df)
        except Exception:
            pass
    out = pd.concat(dfs, ignore_index=True)
    for col in AIRQ_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
        else:
            out[col] = np.nan
    print(f"{len(out):,} rows, {out['station_id'].nunique()} stations")
    return out


def load_aemet() -> pd.DataFrame:
    """
    Load all AEMET station files.
    Always returns a DataFrame with English column names:
      date, temp_mean, temp_min, temp_max, precip, wind_speed, wind_gust,
      humidity_mean, humidity_max, humidity_min, station_id.
    """
    COLS_OLD = ["fecha", "tmed", "tmin", "tmax", "prec",
                "velmedia", "racha", "hrMedia", "hrMax", "hrMin"]
    COLS_NEW = ["date", "temp_mean", "temp_min", "temp_max", "precip",
                "wind_speed", "wind_gust", "humidity_mean", "humidity_max", "humidity_min"]
    OLD_TO_NEW = dict(zip(COLS_OLD, COLS_NEW))
    print("  Loading AEMET … ", end="", flush=True)
    dfs = []
    for f in sorted(AEMET_DIR.glob("*.csv")):
        try:
            hdr = pd.read_csv(f, nrows=0).columns.tolist()
            is_new   = "date" in hdr
            COLS     = COLS_NEW if is_new else COLS_OLD
            date_col = COLS[0]
            df = pd.read_csv(f, parse_dates=[date_col], low_memory=False)
            if not is_new:
                df = df.rename(columns=OLD_TO_NEW)
            df["station_id"] = f.stem
            dfs.append(df[[c for c in COLS_NEW + ["station_id"] if c in df.columns]])
        except Exception:
            pass
    out = pd.concat(dfs, ignore_index=True)
    for col in COLS_NEW[1:]:
        if col in out.columns and out[col].dtype == object:
            out[col] = (out[col].astype(str)
                               .str.replace(",", ".", regex=False)
                               .str.strip())
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
    print(f"{len(out):,} rows, {out['station_id'].nunique()} stations")
    return out


def load_mitma_daily() -> pd.DataFrame:
    """
    Aggregate MITMA mobility files to national daily totals.
    Returns a DataFrame with columns: date, trips_in, km_in, trips_out, km_out,
    trips_internal, n_zones.
    Only Spanish zones (purely numeric file names) are included.
    """
    print("  Loading MITMA … ", end="", flush=True)
    KEY = ["date", "trips_inbound", "trips_inbound_km",
           "trips_outbound", "trips_outbound_km", "trips_internal"]
    acc: dict[str, list] = {k: [] for k in KEY + ["_zone"]}

    for f in sorted(MITMA_DIR.glob("*.csv")):
        if not f.stem.replace("externo", "0").isdigit():
            continue            # skip FR* / PT* border-zone files
        try:
            df = pd.read_csv(f, usecols=lambda c: c in set(KEY),
                             parse_dates=["date"], low_memory=False)
            df["_zone"] = f.stem
            for col in df.columns:
                acc[col].extend(df[col].tolist())
        except Exception:
            pass

    raw = pd.DataFrame(acc)
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    for col in ["trips_inbound", "trips_inbound_km",
                "trips_outbound", "trips_outbound_km", "trips_internal"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    daily = (raw.groupby("date", sort=True)
                .agg(trips_in      =("trips_inbound",    "sum"),
                     km_in         =("trips_inbound_km", "sum"),
                     trips_out     =("trips_outbound",   "sum"),
                     km_out        =("trips_outbound_km","sum"),
                     trips_internal=("trips_internal",   "sum"),
                     n_zones       =("_zone",            "count"))
                .reset_index())
    print(f"{len(daily):,} daily rows, {raw['_zone'].nunique()} Spanish zones")
    return daily


def load_festivos() -> pd.DataFrame:
    fest_hdr = pd.read_csv(FESTIVOS_FILE, nrows=0).columns.tolist()
    fest_date = "date" if "date" in fest_hdr else "fecha"
    fest = pd.read_csv(FESTIVOS_FILE, parse_dates=[fest_date])
    if fest_date != "date":
        fest = fest.rename(columns={fest_date: "date"})
    nat_col = "is_national" if "is_national" in fest.columns else "es_nacional"
    fest["is_national"] = fest[nat_col].astype(str).str.lower() == "true"
    year_col = "año" if "año" in fest.columns else ("year" if "year" in fest.columns else None)
    if year_col and year_col != "year":
        fest = fest.rename(columns={year_col: "year"})
    elif year_col is None:
        fest["year"] = fest["date"].dt.year
    return fest


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 – Air quality time series 2022–2024
# ══════════════════════════════════════════════════════════════════════════════

def fig01_aq_timeseries(airq: pd.DataFrame) -> None:
    print("  Figure 01: AQ daily time series")

    airq["_date"] = airq["date"].dt.normalize()
    pols = [p for p in AIRQ_COLS if airq[p].notna().any()]

    # Compute daily median + IQR per pollutant across all stations
    agg = (airq.groupby("_date")[pols]
               .agg(["median",
                     lambda x: x.quantile(0.25),
                     lambda x: x.quantile(0.75)])
               .sort_index())
    agg.columns = [f"{p}_{s}" for p in pols
                   for s in ("med", "q25", "q75")]
    roll7 = agg[[f"{p}_med" for p in pols]].rolling("7D").median()

    nrows, ncols = 4, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 12), sharex=True)
    axes_flat = axes.flatten()

    for ax, pol in zip(axes_flat, pols):
        col = C[pol]
        unit = AIRQ_UNITS[pol]
        gl = AQ_GUIDELINES.get(pol, {})
        ax.fill_between(agg.index, agg[f"{pol}_q25"], agg[f"{pol}_q75"],
                        color=col, alpha=0.18, label="IQR across stations")
        ax.plot(agg.index, agg[f"{pol}_med"], color=col, lw=0.7, alpha=0.45)
        ax.plot(roll7.index, roll7[f"{pol}_med"],
                color=col, lw=1.8, label="7-day rolling median")

        # Cap y-axis to data range so far-off guidelines don't flatten the line
        data_top = agg[f"{pol}_q75"].max()
        data_top = data_top * 1.25 if np.isfinite(data_top) and data_top > 0 else 1.0
        ax.set_ylim(bottom=0, top=data_top)

        # Draw guideline as axhline if within range, else annotate at top edge
        offchart_n = 0  # count off-chart labels to stack them vertically
        for gl_label, gl_color, gl_ls, gl_val in [
            ("WHO",  "#b2182b", "--",  gl.get("WHO")),
            ("EU",   "#e08214", ":",   gl.get("EU")),
            ("EU30", "#4dac26", "-.",  gl.get("EU30")),
        ]:
            if gl_val is None:
                continue
            if gl_val <= data_top:
                ax.axhline(gl_val, color=gl_color, lw=1.1, ls=gl_ls,
                           label=f"{gl_label} {gl_val:.0f} {unit}")
            else:
                ax.annotate(
                    f"{gl_label}: {gl_val:.0f} {unit} ↑",
                    xy=(0.01, 0.98 - offchart_n * 0.12), xycoords="axes fraction",
                    va="top", ha="left", fontsize=ANNOT_SIZE,
                    color=gl_color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec=gl_color, alpha=0.7, lw=0.8),
                )
                offchart_n += 1

        ax.set_ylabel(f"{_pol(pol)} ({unit})")
        ax.set_title(_pol(pol))
        ax.legend(loc="upper right", ncol=2)

    # Hide unused axes (if any)
    for ax in axes_flat[len(pols):]:
        ax.set_visible(False)

    axes_flat[len(pols) - 1].xaxis.set_major_locator(
        mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    axes_flat[len(pols) - 1].xaxis.set_major_formatter(
        mdates.DateFormatter("%b %Y"))
    plt.setp(axes_flat[len(pols) - 1].xaxis.get_majorticklabels(),
             rotation=30, ha="right")
    # Also set x-formatting on the last visible ax in each column
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    fig.suptitle("Daily Air Pollutant Concentrations (Median Across All Stations)")
    savefig("fig01_aq_timeseries.png")

    # CSV: daily median, IQR and 7-day rolling median for every pollutant
    csv_df = agg.copy()
    for p in pols:
        csv_df[f"{p}_roll7"] = roll7[f"{p}_med"]
    csv_df.index.name = "date"
    savecsv(csv_df, "fig01_aq_timeseries.csv")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 – Diurnal profiles by season
# ══════════════════════════════════════════════════════════════════════════════

def fig02_diurnal(airq: pd.DataFrame) -> None:
    print("  Figure 02: diurnal profiles by season")

    airq["hour"]   = airq["date"].dt.hour
    airq["season"] = airq["date"].dt.month.map(month_to_season)
    pols = [p for p in AIRQ_COLS if airq[p].notna().any()]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharey=False)
    axes_flat = axes.flatten()

    for ax, pol in zip(axes_flat, pols):
        unit = AIRQ_UNITS[pol]
        for s in [1, 2, 3, 4]:
            sub = airq[airq["season"] == s].groupby("hour")[pol]
            med = sub.median()
            q25 = sub.quantile(0.25)
            q75 = sub.quantile(0.75)
            sc  = SEASON_COLORS[s]
            ax.fill_between(med.index, q25, q75, color=sc, alpha=0.15)
            ax.plot(med.index, med, color=sc, lw=1.8, label=SEASON_LABELS[s])
        ax.set_xlabel("Hour of day")
        ax.set_ylabel(f"{_pol(pol)} ({unit})")
        ax.set_title(_pol(pol))
        ax.set_xticks(range(0, 25, 6))
        ax.set_xlim(0, 23)

    for ax in axes_flat[len(pols):]:
        ax.set_visible(False)

    # Single shared legend drawn in the top-right corner of the figure
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Season", loc="upper right",
               bbox_to_anchor=(1.0, 1.0), borderaxespad=0.5)

    fig.suptitle("Mean Diurnal Cycle of Air Pollutants by Season")
    savefig("fig02_diurnal_by_season.png")

    # CSV: median + IQR per pollutant × hour × season
    records = []
    for pol in pols:
        for s in [1, 2, 3, 4]:
            sub = airq[airq["season"] == s].groupby("hour")[pol]
            for h in range(24):
                vals = airq.loc[(airq["season"] == s) & (airq["hour"] == h), pol].dropna()
                records.append({
                    "pollutant": pol, "season": SEASON_LABELS[s], "hour": h,
                    "median": vals.median(), "q25": vals.quantile(0.25),
                    "q75": vals.quantile(0.75), "mean": vals.mean(),
                })
    savecsv(pd.DataFrame(records), "fig02_diurnal_by_season.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 – Seasonal (monthly) boxplots of air quality
# ══════════════════════════════════════════════════════════════════════════════

def fig03_aq_seasonal(airq: pd.DataFrame) -> None:
    print("  Figure 03: AQ seasonal boxplots")

    airq["month"] = airq["date"].dt.month
    sample = airq.sample(min(len(airq), 1_500_000), random_state=42)
    pols = [p for p in AIRQ_COLS if sample[p].notna().any()]

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes_flat = axes.flatten()

    for ax, pol in zip(axes_flat, pols):
        col  = C[pol]
        unit = AIRQ_UNITS[pol]
        gl   = AQ_GUIDELINES.get(pol, {})
        data = [sample.loc[sample["month"] == m, pol].dropna().values
                for m in range(1, 13)]
        ax.boxplot(data, positions=range(1, 13), widths=0.65,
                   patch_artist=True, showfliers=False, notch=True,
                   medianprops=dict(color="white", lw=2),
                   whiskerprops=dict(color=col, lw=1.2),
                   capprops=dict(color=col, lw=1.2),
                   boxprops=dict(facecolor=col, alpha=0.7, linewidth=0))

        # Read the data-driven y-limit and keep guidelines from distorting it
        _, data_top = ax.get_ylim()

        offchart_n = 0  # count off-chart labels to stack them vertically
        has_legend = False
        for gl_label, gl_color, gl_ls, gl_val in [
            ("WHO",  "#b2182b", "--",  gl.get("WHO")),
            ("EU",   "#e08214", ":",   gl.get("EU")),
            ("EU30", "#4dac26", "-.",  gl.get("EU30")),
        ]:
            if gl_val is None:
                continue
            if gl_val <= data_top:
                ax.axhline(gl_val, color=gl_color, lw=1.1, ls=gl_ls,
                           label=f"{gl_label} {gl_val:.0f}")
                has_legend = True
            else:
                ax.annotate(
                    f"{gl_label}: {gl_val:.0f} {unit} ↑",
                    xy=(0.01, 0.98 - offchart_n * 0.12), xycoords="axes fraction",
                    va="top", ha="left", fontsize=ANNOT_SIZE,
                    color=gl_color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec=gl_color, alpha=0.7, lw=0.8),
                )
                offchart_n += 1

        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_names, rotation=45, ha="right")
        ax.set_xlabel("Month")
        ax.set_ylabel(f"{_pol(pol)} ({unit})")
        ax.set_title(_pol(pol))
        if has_legend:
            ax.legend()

    for ax in axes_flat[len(pols):]:
        ax.set_visible(False)

    fig.suptitle("Monthly Distribution of Air Pollutant Concentrations")
    savefig("fig03_aq_seasonal_boxplots.png")

    # CSV: monthly summary statistics per pollutant
    records = []
    for pol in pols:
        unit = AIRQ_UNITS[pol]
        for m in range(1, 13):
            vals = sample.loc[sample["month"] == m, pol].dropna()
            records.append({
                "month": m, "month_name": month_names[m - 1],
                "pollutant": pol, "unit": unit,
                "mean": vals.mean(), "median": vals.median(),
                "std": vals.std(), "q25": vals.quantile(0.25),
                "q75": vals.quantile(0.75), "n": len(vals),
            })
    savecsv(pd.DataFrame(records), "fig03_aq_seasonal_boxplots.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 – Per-station statistics distribution
# ══════════════════════════════════════════════════════════════════════════════

def fig04_per_station(airq: pd.DataFrame) -> None:
    print("  Figure 04a: per-station mean concentrations")
    print("  Figure 04b: per-station missing-data rates")

    pols = [p for p in AIRQ_COLS if airq[p].notna().any()]

    # Per-station mean and missing-data rate for every pollutant
    agg_dict = {}
    for p in pols:
        agg_dict[f"{p}_mean"] = (p, "mean")
        agg_dict[f"{p}_miss"] = (p, lambda x: 100 * x.isna().mean())
    st = airq.groupby("station_id").agg(**agg_dict).reset_index()

    ncols = 4
    nrows = int(np.ceil(len(pols) / ncols))

    # ── 04a: mean concentration per station ──────────────────────────────────
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.8))
    axes_flat = axes.flatten()
    for ax, pol in zip(axes_flat, pols):
        unit  = AIRQ_UNITS[pol]
        color = C[pol]
        vals  = st[f"{pol}_mean"].dropna()
        ax.hist(vals, bins=30, color=color, alpha=0.78,
                edgecolor="white", lw=0.4)
        ax.axvline(vals.median(), color="#333333", lw=1.4, ls="--",
                   label=f"Med {vals.median():.1f}")
        ax.axvline(vals.mean(),   color="#888888", lw=1.1, ls=":",
                   label=f"Avg {vals.mean():.1f}")
        ax.set_title(_pol(pol))
        ax.set_xlabel(f"Mean {_pol(pol)} ({unit})")
        ax.set_ylabel("Number of stations")
        ax.legend()
        ax.set_xlim(left=0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for ax in axes_flat[len(pols):]:
        ax.set_visible(False)

    fig.suptitle("Distribution of Station-Level Mean Concentrations")
    fig.tight_layout()
    savefig("fig04a_per_station_means.png")

    # CSV: station × pollutant mean concentration (long format)
    mean_rows = []
    for pol in pols:
        for _, row in st[["station_id", f"{pol}_mean"]].dropna().iterrows():
            mean_rows.append({"station_id": row["station_id"], "pollutant": pol,
                              "unit": AIRQ_UNITS[pol], "mean_concentration": row[f"{pol}_mean"]})
    savecsv(pd.DataFrame(mean_rows), "fig04a_per_station_means.csv", index=False)

    # ── 04b: missing-data rate per station ───────────────────────────────────
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.8))
    axes_flat = axes.flatten()
    for ax, pol in zip(axes_flat, pols):
        color = C[pol]
        vals  = st[f"{pol}_miss"].dropna()
        ax.hist(vals, bins=30, color=color, alpha=0.78,
                edgecolor="white", lw=0.4)
        ax.axvline(vals.median(), color="#333333", lw=1.4, ls="--",
                   label=f"Med {vals.median():.1f}%")
        ax.axvline(vals.mean(),   color="#888888", lw=1.1, ls=":",
                   label=f"Avg {vals.mean():.1f}%")
        ax.set_title(_pol(pol))
        ax.set_xlabel("Missing data (%)")
        ax.set_ylabel("Number of stations")
        ax.legend()
        ax.set_xlim(0, 100)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for ax in axes_flat[len(pols):]:
        ax.set_visible(False)

    fig.suptitle("Distribution of Station-Level Missing-Data Rates")
    fig.tight_layout()
    savefig("fig04b_per_station_missing.png")

    # CSV: station × pollutant missing-data rate (long format)
    miss_rows = []
    for pol in pols:
        for _, row in st[["station_id", f"{pol}_miss"]].dropna().iterrows():
            miss_rows.append({"station_id": row["station_id"], "pollutant": pol,
                              "missing_pct": row[f"{pol}_miss"]})
    savecsv(pd.DataFrame(miss_rows), "fig04b_per_station_missing.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 – AEMET seasonal climate patterns
# ══════════════════════════════════════════════════════════════════════════════

def fig05_climate(aemet: pd.DataFrame) -> None:
    print("  Figure 05: AEMET seasonal patterns")

    aemet["month"] = aemet["date"].dt.month
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    daily_nat = aemet.groupby("date").agg(
        temp_mean    =("temp_mean",    "mean"),
        temp_min     =("temp_min",     "mean"),
        temp_max     =("temp_max",     "mean"),
        precip       =("precip",       "mean"),
        wind_speed   =("wind_speed",   "mean"),
        humidity_mean=("humidity_mean","mean"),
    ).reset_index()
    daily_nat["month"] = daily_nat["date"].dt.month

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # ── Temperature ──────────────────────────────────────────────────────────
    ax = axes[0, 0]
    med_mean = daily_nat.groupby("month")["temp_mean"].median()
    med_min  = daily_nat.groupby("month")["temp_min"].median()
    med_max  = daily_nat.groupby("month")["temp_max"].median()
    pct10    = daily_nat.groupby("month")["temp_min"].quantile(0.10)
    pct90    = daily_nat.groupby("month")["temp_max"].quantile(0.90)
    ax.fill_between(range(1, 13), pct10, pct90, color=C["temp_mean"], alpha=0.12,
                    label="10–90th pct (T_min/T_max)")
    ax.plot(range(1, 13), med_max,  color="#d73027", lw=1.6, marker="^", ms=4,
            ls="--", label="Median T_max")
    ax.plot(range(1, 13), med_mean, color=C["temp_mean"], lw=2, marker="o", ms=4,
            label="Median T_mean")
    ax.plot(range(1, 13), med_min,  color="#4575b4", lw=1.6, marker="v", ms=4,
            ls="--", label="Median T_min")
    ax.set_title("Temperature")
    ax.set_ylabel("Temperature (°C)")
    ax.axhline(0, color=C["grey"], lw=0.8, ls="--")
    ax.legend()

    # ── Precipitation ─────────────────────────────────────────────────────────
    ax = axes[0, 1]
    prec_m  = daily_nat.groupby("month")["precip"].mean()
    prec_sd = daily_nat.groupby("month")["precip"].std()
    ax.bar(range(1, 13), prec_m, color=C["precip"], alpha=0.8, edgecolor="white")
    ax.errorbar(range(1, 13), prec_m, yerr=prec_sd, fmt="none",
                color="#333333", capsize=3, lw=1.0)
    ax.set_title("Mean Daily Precipitation")
    ax.set_ylabel("Precipitation (mm/day)")

    # ── Wind speed ────────────────────────────────────────────────────────────
    ax = axes[1, 0]
    wind_data = [daily_nat.loc[daily_nat["month"] == m, "wind_speed"].dropna().values
                 for m in range(1, 13)]
    bp = ax.boxplot(wind_data, positions=range(1, 13), widths=0.6,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=2),
                    boxprops=dict(facecolor=C["wind_speed"], alpha=0.7, linewidth=0),
                    whiskerprops=dict(color=C["wind_speed"]),
                    capprops=dict(color=C["wind_speed"]))
    ax.set_title("Mean Wind Speed")
    ax.set_ylabel("Wind speed (m/s)")

    # ── Humidity ──────────────────────────────────────────────────────────────
    ax = axes[1, 1]
    hum_data = [daily_nat.loc[daily_nat["month"] == m, "humidity_mean"].dropna().values
                for m in range(1, 13)]
    ax.boxplot(hum_data, positions=range(1, 13), widths=0.6,
               patch_artist=True, showfliers=False,
               medianprops=dict(color="white", lw=2),
               boxprops=dict(facecolor=C["humidity_mean"], alpha=0.7, linewidth=0),
               whiskerprops=dict(color=C["humidity_mean"]),
               capprops=dict(color=C["humidity_mean"]))
    ax.set_title("Mean Relative Humidity")
    ax.set_ylabel("Humidity (%)")

    for ax in axes.flat:
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_names)
        ax.set_xlabel("Month")

    fig.suptitle("Seasonal Climate Patterns – National Mean (AEMET)")
    savefig("fig05_climate_seasonal.png")

    # CSV: monthly climate statistics
    csv_df = daily_nat.groupby("month").agg(
        temp_mean_median  =("temp_mean",     "median"),
        temp_min_median   =("temp_min",      "median"),
        temp_max_median   =("temp_max",      "median"),
        temp_min_p10      =("temp_min",      lambda x: x.quantile(0.10)),
        temp_max_p90      =("temp_max",      lambda x: x.quantile(0.90)),
        precip_mean       =("precip",        "mean"),
        precip_std        =("precip",        "std"),
        wind_speed_median =("wind_speed",    "median"),
        humidity_median   =("humidity_mean", "median"),
    ).reset_index()
    csv_df.insert(1, "month_name",
                  csv_df["month"].map(lambda m: month_names[m - 1]))
    savecsv(csv_df, "fig05_climate_seasonal.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 – Correlation matrix (daily AQ + AEMET)
# ══════════════════════════════════════════════════════════════════════════════

_CORR_THRESHOLD = 0.30   # network-graph edge threshold (|ρ| ≥ this)

# Feature groups: name → (column list, hex colour)
_FEAT_GROUPS: dict[str, tuple[list[str], str]] = {
    "AirQ":     (AIRQ_COLS,                                         "#e41a1c"),
    "AEMET":    (["temp_mean", "temp_min", "temp_max", "precip",
                  "wind_speed", "wind_gust", "humidity_mean"],      "#74add1"),
    "MITMA":    (["trips_in", "km_in", "trips_out", "km_out",
                  "trips_internal"],                                 "#a6d96a"),
    "Festivos": (["nat_holiday"],                                    "#fdae61"),
}
_FEAT_LABELS: dict[str, str] = {
    # AirQ pollutants
    "NO2": "NO$_2$", "NOx": "NO$_x$", "PM10": "PM$_{10}$", "PM25": "PM$_{2.5}$",
    "O3": "O$_3$", "CO": "CO", "SO2": "SO$_2$", "C6H6": "C$_6$H$_6$",
    # AEMET
    "temp_mean": "T mean", "temp_min": "T min", "temp_max": "T max",
    "precip": "Precip", "wind_speed": "Wind", "wind_gust": "Gust",
    "humidity_mean": "Humidity",
    # MITMA
    "trips_in": "Trips in", "km_in": "km in",
    "trips_out": "Trips out", "km_out": "km out",
    "trips_internal": "Trips int.",
    # Festivos
    "nat_holiday": "Nat. Holiday",
}


def _build_merged_daily(
    airq: pd.DataFrame,
    aemet: pd.DataFrame,
    mitma: pd.DataFrame,
    fest: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Merge all sources to a common daily index; return (merged_df, pol_list)."""
    airq = airq.copy()
    airq["date"] = airq["date"].dt.normalize()
    pols = [p for p in AIRQ_COLS if airq[p].notna().any()]

    aq_daily = airq.groupby("date")[pols].median().reset_index()

    met_cols = ["temp_mean", "temp_min", "temp_max", "precip",
                "wind_speed", "wind_gust", "humidity_mean"]
    met_daily = (aemet.groupby("date")[[c for c in met_cols if c in aemet.columns]]
                      .mean()
                      .reset_index())

    mob_cols = ["trips_in", "km_in", "trips_out", "km_out", "trips_internal"]
    mob_daily = mitma[["date"] + [c for c in mob_cols if c in mitma.columns]].copy()

    nat_dates = set(fest.loc[fest["is_national"], "date"].dt.normalize())
    hol_daily = aq_daily[["date"]].copy()
    hol_daily["nat_holiday"] = hol_daily["date"].isin(nat_dates).astype(float)

    merged = (aq_daily
              .merge(met_daily,  on="date", how="inner")
              .merge(mob_daily,  on="date", how="left")
              .merge(hol_daily,  on="date", how="left")
              .drop(columns="date"))
    return merged, pols


def _spearman_matrix(merged: pd.DataFrame, pols: list[str]) -> pd.DataFrame:
    """Spearman ρ: rows = AirQ pollutants, columns = predictor features."""
    pred_cols = [c for _, (cols, _) in _FEAT_GROUPS.items()
                 for c in cols if c in merged.columns]
    data = {}
    for pred in pred_cols:
        data[pred] = [
            merged[pol].corr(merged[pred], method="spearman")
            if pol in merged.columns else np.nan
            for pol in pols
        ]
    return pd.DataFrame(data, index=pols)


def fig06_correlation(
    airq: pd.DataFrame,
    aemet: pd.DataFrame,
    mitma: pd.DataFrame,
    fest: pd.DataFrame,
) -> None:
    print("  Figure 06a: grouped Spearman heatmap (AirQ × AirQ + all predictors)")
    print("  Figure 06b: correlation network graph")

    merged, pols = _build_merged_daily(airq, aemet, mitma, fest)
    corr_df = _spearman_matrix(merged, pols)

    pred_cols = corr_df.columns.tolist()

    # ── fig06a: grouped rectangular heatmap ──────────────────────────────────
    fig = plt.figure(figsize=(max(12, len(pred_cols) * 0.95), len(pols) * 0.9 + 2.2))
    gs  = fig.add_gridspec(2, 1, height_ratios=[0.10, 1], hspace=0.03)
    ax_hdr = fig.add_subplot(gs[0])
    ax     = fig.add_subplot(gs[1])

    annot_labels = corr_df[pred_cols].apply(
        lambda col: col.map(lambda v: "" if pd.isna(v) else _minus(f"{v:.2f}"))
    )
    sns.heatmap(corr_df[pred_cols], annot=annot_labels, fmt="",
                cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                linewidths=0.5, linecolor="white",
                annot_kws={"size": ANNOT_SIZE}, ax=ax,
                cbar_kws={"shrink": 0.7, "label": "Spearman ρ"})
    ax.set_xticklabels([_FEAT_LABELS.get(c, c) for c in pred_cols],
                       rotation=35, ha="right")
    ax.set_yticklabels([_pol(p) for p in pols], rotation=0)
    ax.set_ylabel("")

    # Coloured group header bar + vertical separators on the heatmap
    ax_hdr.set_xlim(0, len(pred_cols))
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    x = 0
    for grp_name, (cols, color) in _FEAT_GROUPS.items():
        n = sum(1 for c in cols if c in merged.columns)
        if n == 0:
            continue
        ax_hdr.add_patch(plt.Rectangle((x, 0), n, 1, facecolor=color, alpha=0.85))
        ax_hdr.text(x + n / 2, 0.5, grp_name,
                    ha="center", va="center", fontsize=ANNOT_SIZE,
                    fontweight="bold")
        if x > 0:
            ax.axvline(x, color="black", lw=1.5)
        x += n

    ax_hdr.set_title(
        "Spearman Correlation – AirQ Pollutants vs. AirQ, Meteorology, Mobility & Holidays",
        pad=6)
    savefig("fig06a_correlation_heatmap.png")

    # CSV 06a: full Spearman matrix (pollutants as rows, all features as columns)
    corr_export = corr_df.copy()
    corr_export.index.name = "pollutant"
    savecsv(corr_export, "fig06a_spearman_matrix.csv")

    # ── fig06b: threshold network graph ──────────────────────────────────────
    try:
        import networkx as nx
    except ImportError:
        print("  networkx not installed – skipping fig06b (pip install networkx)")
        return

    G = nx.Graph()
    for pol in pols:
        G.add_node(pol, group="AirQ")
    for pred in pred_cols:
        grp = next(g for g, (cols, _) in _FEAT_GROUPS.items() if pred in cols)
        G.add_node(pred, group=grp)
    for pol in pols:
        for pred in pred_cols:
            if pol == pred:
                continue    # skip trivial self-correlation (ρ = 1.0)
            r = corr_df.loc[pol, pred]
            if np.isfinite(r) and abs(r) >= _CORR_THRESHOLD:
                G.add_edge(pol, pred, weight=float(r))

    # Bipartite layout: AirQ on the left, other predictors grouped on the right.
    # AirQ pollutants that also appear as pred_cols keep their left-side position.
    pols_set = set(pols)
    pos: dict[str, tuple[float, float]] = {}
    for i, node in enumerate(pols):
        pos[node] = (0.0, -(i * 1.4))

    x_right = 3.5
    y = 0.0
    prev_grp = None
    for pred in pred_cols:
        if pred in pols_set:
            continue        # already positioned on the left as a target node
        grp = next(g for g, (cols, _) in _FEAT_GROUPS.items() if pred in cols)
        if prev_grp and grp != prev_grp:
            y -= 0.7          # extra gap between groups
        pos[pred] = (x_right, -y)
        y += 1.4
        prev_grp = grp

    GROUP_NODE_COLORS = {
        "AirQ": "#e41a1c", "AEMET": "#74add1",
        "MITMA": "#4dac26", "Festivos": "#fdae61",
    }

    fig, ax = plt.subplots(
        figsize=(13, max(9, max(len(pols), len(pred_cols)) * 0.85)))

    for grp, color in GROUP_NODE_COLORS.items():
        nodes = [n for n, d in G.nodes(data=True) if d["group"] == grp]
        if nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=color,
                                   node_size=900, alpha=0.90, ax=ax, label=grp)

    pos_edges = [(u, v, d) for u, v, d in G.edges(data=True) if d["weight"] > 0]
    neg_edges = [(u, v, d) for u, v, d in G.edges(data=True) if d["weight"] < 0]
    for edge_list, ecolor in [(pos_edges, "#b2182b"), (neg_edges, "#2166ac")]:
        if edge_list:
            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(u, v) for u, v, _ in edge_list],
                width=[abs(d["weight"]) * 6 for _, _, d in edge_list],
                edge_color=ecolor, alpha=0.55, ax=ax)

    labels = {n: _FEAT_LABELS.get(n, n) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=ANNOT_SIZE, ax=ax)

    # Legend for node groups
    ax.legend(scatterpoints=1, loc="lower right", title="Node group")
    # Manual edge-colour legend (bottom-left, lower slot)
    from matplotlib.lines import Line2D
    ax.add_artist(ax.legend(
        handles=[
            Line2D([0], [0], color="#b2182b", lw=2.5, label="Positive ρ"),
            Line2D([0], [0], color="#2166ac", lw=2.5, label="Negative ρ"),
        ],
        loc="lower left", bbox_to_anchor=(0.01, 0.01), title="Edge sign"))
    # Edge-width scale legend: line thickness encodes |ρ| (reviewer request, R1 Q7).
    # Widths reproduce the abs(weight) * 6 mapping used to draw the edges above.
    ax.add_artist(ax.legend(
        handles=[
            Line2D([0], [0], color="#555555", lw=0.3 * 6, label="|ρ| = 0.3"),
            Line2D([0], [0], color="#555555", lw=0.6 * 6, label="|ρ| = 0.6"),
            Line2D([0], [0], color="#555555", lw=0.9 * 6, label="|ρ| = 0.9"),
        ],
        loc="lower left", bbox_to_anchor=(0.01, 0.18), title="Edge width (|ρ|)"))

    ax.set_title(
        f"Correlation Network – AirQ vs. AirQ & All Predictors  (|ρ| ≥ {_CORR_THRESHOLD})\n"
        "Edge width ∝ |ρ|   ·   Red = positive   ·   Blue = negative")
    ax.axis("off")
    savefig("fig06b_correlation_network.png")

    # CSV 06b: edge list for the network (all pairs above threshold)
    edge_rows = [
        {"source": u, "target": v,
         "spearman_rho": round(d["weight"], 4),
         "abs_rho": round(abs(d["weight"]), 4),
         "sign": "positive" if d["weight"] > 0 else "negative"}
        for u, v, d in G.edges(data=True)
    ]
    savecsv(pd.DataFrame(edge_rows), "fig06b_correlation_edges.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 – Mobility patterns
# ══════════════════════════════════════════════════════════════════════════════

def fig07_mobility(mitma: pd.DataFrame) -> None:
    print("  Figure 07: mobility patterns")

    mitma = mitma.copy()
    mitma["total_trips"] = mitma["trips_in"] + mitma["trips_internal"]
    mitma["dow"]   = mitma["date"].dt.dayofweek   # 0=Mon … 6=Sun
    mitma["month"] = mitma["date"].dt.month
    mitma["week"]  = mitma["date"].dt.to_period("W").apply(lambda p: p.start_time)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    # ── Time series ───────────────────────────────────────────────────────────
    ax = axes[0]
    weekly = mitma.groupby("week")["total_trips"].sum().reset_index()
    ax.fill_between(weekly["week"], 0, weekly["total_trips"] / 1e6,
                    color=C["mobility"], alpha=0.35)
    ax.plot(weekly["week"], weekly["total_trips"] / 1e6,
            color=C["mobility"], lw=1.6)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Trips (millions/week)")
    ax.set_title("Weekly Total Trips")
    ax.set_xlabel("Date")

    # ── By day of week ────────────────────────────────────────────────────────
    ax = axes[1]
    dow_mean = mitma.groupby("dow")["total_trips"].mean() / 1e6
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    colors_dow = [C["weekday"]] * 5 + [C["weekend"]] * 2
    ax.bar(range(7), dow_mean, color=colors_dow, alpha=0.8, edgecolor="white")
    ax.set_xticks(range(7))
    ax.set_xticklabels(dow_labels)
    ax.set_ylabel("Mean daily trips (millions)")
    ax.set_title("Mean Trips by Day of Week")
    weekday_p = mpatches.Patch(color=C["weekday"], label="Weekday")
    weekend_p = mpatches.Patch(color=C["weekend"], label="Weekend")
    ax.legend(handles=[weekday_p, weekend_p])

    # ── By month ──────────────────────────────────────────────────────────────
    ax = axes[2]
    month_mean = mitma.groupby("month")["total_trips"].mean() / 1e6
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.bar(range(1, 13), month_mean, color=C["mobility"], alpha=0.8,
           edgecolor="white")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names)
    ax.set_ylabel("Mean daily trips (millions)")
    ax.set_title("Mean Daily Trips by Month")

    fig.suptitle("Mobility Patterns – Spanish Municipalities (MITMA)")
    savefig("fig07_mobility_patterns.png")

    # CSV: weekly totals
    savecsv(weekly.rename(columns={"total_trips": "total_trips_weekly"}),
            "fig07a_mobility_weekly.csv", index=False)

    # CSV: mean trips by day of week
    dow_df = pd.DataFrame({
        "day_of_week": range(7),
        "day_name": dow_labels,
        "mean_daily_trips": (mitma.groupby("dow")["total_trips"].mean()).values,
    })
    savecsv(dow_df, "fig07b_mobility_by_dow.csv", index=False)

    # CSV: mean trips by month
    month_df = pd.DataFrame({
        "month": range(1, 13),
        "month_name": month_names,
        "mean_daily_trips": (mitma.groupby("month")["total_trips"].mean()).values,
    })
    savecsv(month_df, "fig07c_mobility_by_month.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 – Day-type effects on air quality
# ══════════════════════════════════════════════════════════════════════════════

def fig08_daytype(airq: pd.DataFrame, fest: pd.DataFrame) -> None:
    print("  Figure 08: day-type effects on AQ")

    airq["date"] = airq["date"].dt.normalize()
    pols = [p for p in AIRQ_COLS if airq[p].notna().any()]

    daily = (airq.groupby(["date", "station_id"])[pols]
                 .median().reset_index())
    daily["date"] = pd.to_datetime(daily["date"])

    nat_holidays = set(fest.loc[fest["is_national"], "date"].dt.normalize())
    reg_holidays = set(fest.loc[~fest["is_national"], "date"].dt.normalize())

    def day_type(d):
        if d in nat_holidays:   return "National\nholiday"
        if d.dayofweek >= 5:    return "Weekend"
        if d in reg_holidays:   return "Regional\nholiday"
        return "Weekday"

    daily["day_type"] = daily["date"].map(day_type)

    order   = ["Weekday", "Weekend", "Regional\nholiday", "National\nholiday"]
    palette = [C["weekday"], C["weekend"], C["reg_hol"], C["nat_hol"]]

    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    axes_flat = axes.flatten()

    for ax, pol in zip(axes_flat, pols):
        unit    = AIRQ_UNITS[pol]
        present = [o for o in order if o in daily["day_type"].values]
        pal     = [palette[order.index(o)] for o in present]
        bp_data = [daily.loc[daily["day_type"] == o, pol].dropna().values
                   for o in present]
        counts  = [len(d) for d in bp_data]

        bplot = ax.boxplot(bp_data, positions=range(len(present)),
                           patch_artist=True, showfliers=False, notch=False,
                           widths=0.55,
                           medianprops=dict(color="white", lw=2.2))
        for patch, c in zip(bplot["boxes"], pal):
            patch.set_facecolor(c)
            patch.set_alpha(0.8)
        for whisker, cap, c in zip(
                bplot["whiskers"][::2] + bplot["whiskers"][1::2],
                bplot["caps"][::2]    + bplot["caps"][1::2],
                pal * 2):
            whisker.set_color(c)
            cap.set_color(c)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([f"{o}  (n={_grp(c)})" for o, c in zip(present, counts)],
                           rotation=30, ha="right", fontsize=10)
        ax.set_ylabel(f"{_pol(pol)} ({unit})")
        ax.set_title(_pol(pol))

        # % change vs weekday
        if "Weekday" in present:
            wd_idx = present.index("Weekday")
            wd_med = np.median(bp_data[wd_idx])
            for i, (o, d) in enumerate(zip(present, bp_data)):
                if o == "Weekday" or len(d) == 0:
                    continue
                med_i = np.median(d)
                pct   = 100 * (med_i - wd_med) / wd_med if wd_med else 0
                ax.text(i, np.percentile(d, 80), _minus(f"{pct:+.1f}%"),
                        ha="center", fontsize=ANNOT_SIZE, color="#333333")

    for ax in axes_flat[len(pols):]:
        ax.set_visible(False)

    fig.suptitle("Impact of Day Type on Air Pollutant Concentrations")
    savefig("fig08_daytype_effects.png")

    # CSV: summary statistics per day-type × pollutant
    records = []
    for pol in pols:
        unit = AIRQ_UNITS[pol]
        wd_vals = daily.loc[daily["day_type"] == "Weekday", pol].dropna()
        wd_med  = wd_vals.median() if len(wd_vals) else np.nan
        for dt in order:
            if dt not in daily["day_type"].values:
                continue
            vals = daily.loc[daily["day_type"] == dt, pol].dropna()
            pct_vs_wd = (100 * (vals.median() - wd_med) / wd_med
                         if wd_med and not np.isnan(wd_med) else np.nan)
            records.append({
                "day_type": dt.replace("\n", " "), "pollutant": pol, "unit": unit,
                "n": len(vals), "mean": vals.mean(), "median": vals.median(),
                "q25": vals.quantile(0.25), "q75": vals.quantile(0.75),
                "pct_vs_weekday": round(pct_vs_wd, 2) if np.isfinite(pct_vs_wd) else np.nan,
            })
    savecsv(pd.DataFrame(records), "fig08_daytype_effects.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 – Festivos calendar heatmap
# ══════════════════════════════════════════════════════════════════════════════

def fig09_festivos(fest: pd.DataFrame) -> None:
    print("  Figure 09: festivos calendar")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5),
                             subplot_kw={"aspect": "equal"})
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for ax, year in zip(axes, [2022, 2023, 2024]):
        sub = fest[fest["year"] == year]
        nat_dates  = set(sub.loc[sub["is_national"],  "date"].dt.day.values)
        reg_months = sub.loc[~sub["is_national"], "date"].dt.month.values
        reg_days   = sub.loc[~sub["is_national"], "date"].dt.day.values

        # Build a 12 × 31 grid: 0=no holiday, 1=regional, 2=national
        grid = np.zeros((12, 31), dtype=float)
        for _, row in sub.iterrows():
            m = row["date"].month - 1   # 0-indexed
            d = row["date"].day   - 1
            grid[m, d] = 2.0 if row["is_national"] else max(grid[m, d], 1.0)

        cmap = matplotlib.colors.ListedColormap(["#f7f7f7", C["reg_hol"], C["nat_hol"]])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, aspect="auto",
                  interpolation="nearest")
        ax.set_yticks(range(12))
        ax.set_yticklabels(month_names)
        ax.set_xticks(range(0, 31, 5))
        ax.set_xticklabels(range(1, 32, 5))
        ax.set_xlabel("Day of month")
        ax.set_title(str(year))

    from matplotlib.patches import Patch
    legend_els = [Patch(facecolor=C["nat_hol"], label="National holiday"),
                  Patch(facecolor=C["reg_hol"], label="Regional holiday (CCAA)"),
                  Patch(facecolor="#f7f7f7",     edgecolor="#aaa", label="No holiday")]
    fig.legend(handles=legend_els, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.05), frameon=False)
    fig.suptitle("Spanish Public Holidays by Year (FESTIVOS)", y=1.08)
    fig.tight_layout(rect=[0, 0, 1, 1.0])
    savefig("fig09_festivos_calendar.png")

    # CSV: full list of holidays for the plotted years
    fest_export = (fest[fest["year"].isin([2022, 2023, 2024])]
                   [["date", "year", "is_national"]]
                   .sort_values("date")
                   .reset_index(drop=True))
    savecsv(fest_export, "fig09_festivos_list.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 10 – Distance distribution between MITECO and AEMET station pairs
# ══════════════════════════════════════════════════════════════════════════════

def fig10_pairing_distances() -> None:
    print("  Figure 10: MITECO–AEMET pairing distances")

    pairs = pd.read_csv(PAIRS_FILE)
    # Support both old ("distancia_km") and new ("distance_km") column name
    dist_col = "distance_km" if "distance_km" in pairs.columns else "distancia_km"
    median_km = pairs[dist_col].median()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(pairs[dist_col], bins=40,
            color=C["NO2"], alpha=0.78, edgecolor="white", lw=0.4)
    ax.axvline(median_km, color="#b2182b", lw=1.5, ls="--",
               label=f"Median {median_km:.1f} km")
    ax.set_xlabel("Distance to assigned AEMET station (km)")
    ax.set_ylabel("Number of MITECO stations")
    ax.set_title("Distribution of MITECO–AEMET Station Pairing Distances")
    ax.legend()
    savefig("fig10_pairing_distances.png")

    # CSV 10a: full pairs table
    savecsv(pairs, "fig10a_pairing_distances_full.csv", index=False)

    # CSV 10b: summary statistics
    summary = pairs[dist_col].describe(percentiles=[.10, .25, .50, .75, .90]).to_frame()
    summary.index.name = "statistic"
    summary.columns = ["distance_km"]
    savecsv(summary, "fig10b_pairing_distances_summary.csv")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Loading datasets …")
    print("=" * 60)
    airq  = load_airq()
    aemet = load_aemet()
    mitma = load_mitma_daily()
    fest  = load_festivos()

    print("\nGenerating figures …")
    print("=" * 60)
    fig01_aq_timeseries(airq)
    fig02_diurnal(airq)
    fig03_aq_seasonal(airq)
    fig04_per_station(airq)
    fig05_climate(aemet)
    fig06_correlation(airq, aemet, mitma, fest)
    fig07_mobility(mitma)
    fig08_daytype(airq, fest)
    fig09_festivos(fest)
    fig10_pairing_distances()

    print("=" * 60)
    print(f"All figures saved to: {OUT_DIR}")
