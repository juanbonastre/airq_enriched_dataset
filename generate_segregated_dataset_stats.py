#!/usr/bin/env python3
"""
generate_merged_dataset_stats.py
=================================
Produces TWO CSV files with descriptive statistics for every feature in the
MERGED per-station parquet datasets produced by build_dataset.py:

  · merged_dataset_stats_hourly.csv  (stations_merged/*.parquet)
  · merged_dataset_stats_daily.csv   (stations_merged_daily/*.parquet)

Key differences vs. generate_segregated_dataset_stats.py
---------------------------------------------------------
  · Works on the final joined parquets rather than raw per-source CSVs.
  · pct_missing_of_expected uses the correct denominator:
        n_airq_stations × n_expected_time_points
    (e.g. 588 stations × 26,280 hours for 3 years of hourly data), so
    low-coverage variables like PM25 or CO show their true network-wide
    missingness, not just the rate within the files that happen to report them.
  · Counts the UNIQUE entities actually present in the merged dataset:
      - n_unique_airq_stations   : parquet files found in the directory
      - n_unique_aemet_stations  : distinct AEMET idema values assigned to
                                   those stations (from aemet_station_pairs.csv)
      - n_unique_mobility_munis  : distinct INE municipality codes for those
                                   stations (from airq_stations.csv)
    These are smaller than the raw source inventories because multiple AirQ
    stations may share one AEMET station or one municipality.

Usage (run from airq_esp/data/ or any directory):
    python generate_merged_dataset_stats.py

Outputs:
    airq_esp/data/merged_dataset_stats_hourly.csv
    airq_esp/data/merged_dataset_stats_daily.csv
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE              = Path(__file__).parent
HOURLY_DIR        = BASE / "stations_merged"
DAILY_DIR         = BASE / "stations_merged_daily"
PAIRS_FILE        = BASE / "aemet_station_pairs/aemet_station_pairs.csv"
AIRQ_INV_FILE     = BASE / "airq/data/airq_stations.csv"
# Source-data directories — same as build_dataset.py.  We need them to verify
# which AEMET and MITMA files actually exist on disk, because build_dataset.py
# emits NaN columns when the corresponding source CSV is missing.
AEMET_STATIONS_DIR = BASE / "aemet/data/stations"
PERNOCTACIONES_DIR = BASE / "mitma_movility/data/overnight_stays"
PERSONAS_DIR       = BASE / "mitma_movility/data/people"
VIAJES_DIR         = BASE / "mitma_movility/data/trips"
OUTPUT_HOURLY     = BASE / "merged_dataset_stats_hourly.csv"
OUTPUT_DAILY      = BASE / "merged_dataset_stats_daily.csv"

# ── Column schemas ─────────────────────────────────────────────────────────────
_POLLUTANTS = ["NO2", "NOx", "PM10", "PM25", "O3", "CO", "SO2", "C6H6"]

AIRQ_HOURLY_COLS = _POLLUTANTS

AIRQ_DAILY_COLS = [
    f"{p}_{stat}"
    for p in _POLLUTANTS
    for stat in ["mean", "min", "max"]
]

AEMET_COLS = [
    "temp_mean", "temp_min", "temp_max", "precip",
    "wind_speed", "wind_gust", "humidity_mean", "humidity_min", "humidity_max",
]
MITMA_STAYS_COLS = [
    "stays_total", "stays_visitors", "stays_residents", "stays_visitor_ratio",
]
MITMA_POP_COLS = [
    "pop_age_0_25", "pop_age_25_45", "pop_age_45_65", "pop_age_65_100",
    "pop_trips_0", "pop_trips_1", "pop_trips_2", "pop_trips_2plus",
    "pop_mobile_ratio",
]
MITMA_TRIPS_COLS = [
    "trips_inbound", "trips_inbound_km",
    "trips_inbound_act_home", "trips_inbound_act_frequent",
    "trips_inbound_act_infrequent", "trips_inbound_act_work_study",
    "trips_inbound_income_high", "trips_inbound_income_low", "trips_inbound_income_mid",
    "trips_inbound_age_0_25", "trips_inbound_age_25_45",
    "trips_inbound_age_45_65", "trips_inbound_age_65_100", "trips_inbound_age_na",
    "trips_inbound_residents", "trips_inbound_nonresidents",
    "trips_outbound", "trips_outbound_km",
    "trips_outbound_act_home", "trips_outbound_act_frequent",
    "trips_outbound_act_infrequent", "trips_outbound_act_work_study",
    "trips_internal",
]
FESTIVOS_COLS = ["national_holiday", "regional_holiday"]

# ── Units ──────────────────────────────────────────────────────────────────────
AIRQ_UNITS: dict[str, str] = {
    "NO2": "µg/m³", "NOx": "µg/m³", "PM10": "µg/m³", "PM25": "µg/m³",
    "O3":  "µg/m³", "SO2": "µg/m³", "C6H6": "µg/m³", "CO":   "mg/m³",
}
# Daily aggregate columns inherit the base pollutant unit
for _p in _POLLUTANTS:
    for _s in ["mean", "min", "max"]:
        AIRQ_UNITS[f"{_p}_{_s}"] = AIRQ_UNITS[_p]

AEMET_UNITS: dict[str, str] = {
    "temp_mean": "°C", "temp_min": "°C", "temp_max": "°C",
    "precip": "mm",
    "wind_speed": "m/s", "wind_gust": "m/s",
    "humidity_mean": "%", "humidity_min": "%", "humidity_max": "%",
}
MITMA_TRIPS_UNITS: dict[str, str] = {
    "trips_inbound_km": "km",
    "trips_outbound_km": "km",
}
FESTIVOS_UNITS: dict[str, str] = {
    "national_holiday": "binary",
    "regional_holiday": "binary",
}


# ══════════════════════════════════════════════════════════════════════════════
# Core statistics  (Chan's parallel-update formula, exact mean/std)
# ══════════════════════════════════════════════════════════════════════════════

def pooled_stats(
    frames: list[pd.DataFrame],
    col: str,
    n_expected_total: int | None = None,
) -> dict:
    """
    Compute global statistics for *col* across a list of DataFrames without
    concatenating everything into memory at once.

    Mean and std use Chan's parallel-update formula (exact, not approximate).
    Percentiles use median-of-per-file-quantiles (good approximation at paper
    scale).

    Parameters
    ----------
    frames : list[DataFrame]
        One DataFrame per merged parquet station (index already reset so
        'date' is a regular column).
    col : str
        Column name to analyse.
    n_expected_total : int, optional
        Theoretical maximum number of records across the whole network
        (n_airq_stations × n_expected_time_points).  When provided,
        pct_missing_of_expected is computed as:

            (n_expected_total - n_valid) / n_expected_total

        This differs from pct_missing, which only counts NaN values among
        rows that actually appear in the files (and is thus biased upward
        for low-coverage sensors like PM25).
    """
    n_total   = 0
    n_missing = 0
    n_valid   = 0
    g_mean    = 0.0
    g_m2      = 0.0
    g_min     = np.inf
    g_max     = -np.inf
    q25_list, q50_list, q75_list = [], [], []

    for df in frames:
        if col not in df.columns:
            continue
        s = df[col]
        n_total   += len(s)
        n_missing += int(s.isna().sum())
        v = s.dropna()
        if v.empty:
            continue

        nb     = len(v)
        mean_b = float(v.mean())
        var_b  = float(v.var(ddof=0))

        n_new  = n_valid + nb
        delta  = mean_b - g_mean
        g_mean = (n_valid * g_mean + nb * mean_b) / n_new
        g_m2  += var_b * nb + delta ** 2 * n_valid * nb / n_new
        n_valid = n_new

        g_min = min(g_min, float(v.min()))
        g_max = max(g_max, float(v.max()))
        q25_list.append(float(v.quantile(0.25)))
        q50_list.append(float(v.quantile(0.50)))
        q75_list.append(float(v.quantile(0.75)))

    g_std = np.sqrt(g_m2 / n_valid) if n_valid > 0 else 0.0
    q25   = float(np.median(q25_list)) if q25_list else None
    q50   = float(np.median(q50_list)) if q50_list else None
    q75   = float(np.median(q75_list)) if q75_list else None

    pct_miss_reported = round(100 * n_missing / n_total, 2) if n_total else None
    if n_expected_total and n_expected_total > 0:
        pct_miss_expected = round(
            100 * (n_expected_total - n_valid) / n_expected_total, 2
        )
    else:
        pct_miss_expected = None

    return {
        "n_total"                : n_total,
        "n_missing"              : n_missing,
        "pct_missing"            : pct_miss_reported,
        "pct_missing_of_expected": pct_miss_expected,
        "mean"                   : round(g_mean, 4) if n_valid else None,
        "std"                    : round(g_std,  4) if n_valid else None,
        "min"                    : round(g_min,  4) if np.isfinite(g_min) else None,
        "q25"                    : round(q25,    4) if q25 is not None else None,
        "median"                 : round(q50,    4) if q50 is not None else None,
        "q75"                    : round(q75,    4) if q75 is not None else None,
        "max"                    : round(g_max,  4) if np.isfinite(g_max) else None,
    }


def add_overview(rows: list, dataset: str, metrics: dict) -> None:
    for k, v in metrics.items():
        rows.append({"dataset": dataset, "variable": "overview",
                     "unit": "", "metric": k, "value": v})


def add_variable(rows: list, dataset: str, variable: str,
                 unit: str, stats: dict) -> None:
    for k, v in stats.items():
        rows.append({"dataset": dataset, "variable": variable,
                     "unit": unit, "metric": k, "value": v})


# ══════════════════════════════════════════════════════════════════════════════
# Parquet loader
# ══════════════════════════════════════════════════════════════════════════════

def load_merged_parquets(directory: Path) -> tuple[list[pd.DataFrame], list[str], dict]:
    """
    Load all parquet files in *directory* one by one.

    Each parquet produced by build_dataset.py uses 'date' as the index.
    We reset the index so callers receive a regular DataFrame with 'date'
    as a plain column.

    Returns
    -------
    frames : list[DataFrame]
    station_ids : list[str]  (stems of successfully loaded files)
    date_info : dict
        n_files_ok, date_start, date_end, modal_rows_per_station
    """
    files       = sorted(directory.glob("*.parquet"))
    frames      = []
    station_ids = []
    d_min       = pd.Timestamp.max
    d_max       = pd.Timestamp.min
    n_rows_list: list[int] = []

    for f in files:
        try:
            df = pd.read_parquet(f)
            # build_dataset.py uses 'date' as the index
            if df.index.name == "date" or (
                    hasattr(df.index, "name") and df.index.name is not None
                    and "date" in str(df.index.name).lower()):
                df = df.reset_index()
            elif "date" not in df.columns:
                df = df.reset_index()

            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                local_min = df["date"].min()
                local_max = df["date"].max()
                if pd.notna(local_min):
                    d_min = min(d_min, local_min)
                if pd.notna(local_max):
                    d_max = max(d_max, local_max)

            n_rows_list.append(len(df))
            frames.append(df)
            station_ids.append(f.stem)
        except Exception as e:
            print(f"    ⚠  Could not load {f.name}: {e}")

    n_ok = len(frames)
    # Modal row count: the expected time points per station (stations with
    # missing source data still have a full continuous index; the NaN rows
    # are already counted in their row count).
    modal_rows = (
        int(pd.Series(n_rows_list).mode().iloc[0]) if n_rows_list else 0
    )

    date_info = {
        "n_files_ok"             : n_ok,
        "date_start"             : str(d_min.date()) if d_min != pd.Timestamp.max else None,
        "date_end"               : str(d_max.date()) if d_max != pd.Timestamp.min else None,
        "modal_rows_per_station" : modal_rows,
    }
    return frames, station_ids, date_info


# ══════════════════════════════════════════════════════════════════════════════
# Unique entity counts  (mirrors build_dataset.py lookup logic exactly)
# ══════════════════════════════════════════════════════════════════════════════
#
# The merged parquets do NOT carry station_id, idema, or muni_ine as columns.
# To know which AEMET stations and municipalities are represented, we replicate
# the exact lookup that build_dataset.py performs per-station:
#
#   for cod_local in <parquet stems in stations_merged/>:
#       row_pair = pairs[pairs["station_id"] == cod_local]
#       idema    = row_pair.iloc[0]["idema"]                  # AEMET assignment
#       row_st   = airq_stations[airq_stations["station_id"] == cod_local]
#       cprov    = row_st.iloc[0]["province_code"]            # zfill 2
#       cmuni    = row_st.iloc[0]["municipality_code"]        # zfill 3
#       muni_ine = cprov + cmuni                              # 5-digit INE code
#
# We further distinguish two counts:
#   · "assigned": entities found via the lookup tables (pairs / inventory)
#   · "with_data": entities for which the source CSV actually exists on disk,
#                  which is when build_dataset.py merges real values rather
#                  than all-NaN columns.

# AIRQ inventory rename map — same as column_names.AIRQ_INV_RENAME, inlined
# here so this script stays self-contained (build_dataset.py imports it from
# column_names.py).  Keys cover the original Spanish header names; we map any
# that we actually use downstream.
_AIRQ_INV_RENAME = {
    "COD_LOCAL"  : "station_id",
    "PROVINCIA"  : "province_code",
    "MUNICIPIO"  : "municipality_code",
    "ESTACION"   : "station_number",
}


def _load_pairs() -> pd.DataFrame | None:
    """
    Load aemet_station_pairs.csv using the SAME column handling as
    build_dataset.py: rename 'cod_local' → 'station_id' if needed.
    """
    if not PAIRS_FILE.exists():
        return None
    pairs = pd.read_csv(PAIRS_FILE, dtype=str)
    # Mirror build_dataset.py
    if "station_id" not in pairs.columns and "cod_local" in pairs.columns:
        pairs = pairs.rename(columns={"cod_local": "station_id"})
    if "station_id" not in pairs.columns or "idema" not in pairs.columns:
        return None
    pairs["station_id"] = pairs["station_id"].astype(str).str.strip()
    pairs["idema"]      = pairs["idema"].astype(str).str.strip()
    return pairs


def _load_airq_inv() -> pd.DataFrame | None:
    """
    Load airq_stations.csv using the SAME column handling as build_dataset.py:
    if Spanish names are present, rename to English; zero-pad province_code (2)
    and municipality_code (3), then derive muni_ine = province_code + municipality_code.
    """
    if not AIRQ_INV_FILE.exists():
        return None
    inv = pd.read_csv(AIRQ_INV_FILE, dtype=str)
    # Mirror build_dataset.py
    if "station_id" not in inv.columns and "COD_LOCAL" in inv.columns:
        inv = inv.rename(columns=_AIRQ_INV_RENAME)
    if "station_id" not in inv.columns:
        return None
    inv["station_id"] = inv["station_id"].astype(str).str.strip()
    if "province_code" in inv.columns:
        inv["province_code"] = inv["province_code"].astype(str).str.zfill(2)
    if "municipality_code" in inv.columns:
        inv["municipality_code"] = inv["municipality_code"].astype(str).str.zfill(3)
    if "province_code" in inv.columns and "municipality_code" in inv.columns:
        inv["muni_ine"] = inv["province_code"] + inv["municipality_code"]
    return inv


def count_unique_entities(station_ids: list[str]) -> dict:
    """
    Given the AirQ station IDs present in the merged directory, derive — via
    the same lookups build_dataset.py performs — the set of AEMET stations
    and municipalities represented in the merged dataset.

    Returns
    -------
    dict with these keys (any of which may be None if a lookup file is missing):

      n_unique_airq_stations              : count of parquets found
      n_airq_stations_with_aemet_pair     : how many have a row in pairs file
      n_airq_stations_in_inventory        : how many have a row in airq_stations.csv
      n_unique_aemet_stations_assigned    : distinct idema values across pairs
      n_unique_aemet_stations_with_data   : subset where aemet/data/stations/
                                            {idema}.csv actually exists
                                            (otherwise build_dataset.py merged
                                             all-NaN AEMET columns)
      n_unique_munis_assigned             : distinct muni_ine values across stations
      n_unique_munis_with_data            : subset where at least one of the three
                                            MITMA files (pernoctaciones / personas /
                                            viajes) exists on disk for that muni
      n_unique_munis_with_pernoctaciones  : per-feed breakdown
      n_unique_munis_with_personas        :  "
      n_unique_munis_with_viajes          :  "
    """
    sid_set = {str(s) for s in station_ids}
    n_airq  = len(sid_set)

    # ── AEMET pair lookup ────────────────────────────────────────────────────
    pairs                 = _load_pairs()
    n_airq_paired         = None
    n_aemet_assigned      = None
    n_aemet_with_data     = None

    if pairs is not None:
        matched_pairs = (
            pairs[pairs["station_id"].isin(sid_set)]
                 .drop_duplicates("station_id")
        )
        n_airq_paired   = int(len(matched_pairs))
        aemet_assigned  = sorted(matched_pairs["idema"].dropna().unique().tolist())
        n_aemet_assigned = len(aemet_assigned)
        if AEMET_STATIONS_DIR.exists():
            aemet_with_data = [
                idema for idema in aemet_assigned
                if (AEMET_STATIONS_DIR / f"{idema}.csv").exists()
            ]
            n_aemet_with_data = len(aemet_with_data)
    else:
        print(f"    ⚠  Pairs file not found: {PAIRS_FILE}")

    # ── Municipality lookup ──────────────────────────────────────────────────
    inv                       = _load_airq_inv()
    n_airq_in_inv             = None
    n_munis_assigned          = None
    n_munis_with_data         = None
    n_munis_pernoc            = None
    n_munis_personas          = None
    n_munis_viajes            = None

    if inv is not None and "muni_ine" in inv.columns:
        matched_inv = (
            inv[inv["station_id"].isin(sid_set)]
              .drop_duplicates("station_id")
        )
        n_airq_in_inv     = int(len(matched_inv))
        munis_assigned    = sorted(matched_inv["muni_ine"].dropna().unique().tolist())
        n_munis_assigned  = len(munis_assigned)

        munis_with_pernoc   = [m for m in munis_assigned
                               if (PERNOCTACIONES_DIR / f"{m}.csv").exists()]
        munis_with_personas = [m for m in munis_assigned
                               if (PERSONAS_DIR / f"{m}.csv").exists()]
        munis_with_viajes   = [m for m in munis_assigned
                               if (VIAJES_DIR / f"{m}.csv").exists()]
        munis_any_data      = set(munis_with_pernoc) | set(munis_with_personas) | set(munis_with_viajes)

        n_munis_pernoc    = len(munis_with_pernoc)
        n_munis_personas  = len(munis_with_personas)
        n_munis_viajes    = len(munis_with_viajes)
        n_munis_with_data = len(munis_any_data)
    else:
        print(f"    ⚠  AirQ inventory not usable: {AIRQ_INV_FILE}")

    return {
        "n_unique_airq_stations"            : n_airq,
        "n_airq_stations_with_aemet_pair"   : n_airq_paired,
        "n_airq_stations_in_inventory"      : n_airq_in_inv,
        "n_unique_aemet_stations_assigned"  : n_aemet_assigned,
        "n_unique_aemet_stations_with_data" : n_aemet_with_data,
        "n_unique_munis_assigned"           : n_munis_assigned,
        "n_unique_munis_with_data"          : n_munis_with_data,
        "n_unique_munis_with_pernoctaciones": n_munis_pernoc,
        "n_unique_munis_with_personas"      : n_munis_personas,
        "n_unique_munis_with_viajes"        : n_munis_viajes,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main processing
# ══════════════════════════════════════════════════════════════════════════════

def process_mode(
    directory: Path,
    airq_cols: list[str],
    temporal_resolution: str,
    output_file: Path,
) -> None:
    """
    Process one mode (hourly or daily) and write the stats CSV.

    Parameters
    ----------
    directory : Path
        Merged parquet directory (stations_merged/ or stations_merged_daily/).
    airq_cols : list[str]
        AirQ column names appropriate for this mode.
    temporal_resolution : str
        "hourly" or "daily" – used in overview metadata.
    output_file : Path
        Where to write the output CSV.
    """
    mode_label = temporal_resolution.upper()
    print(f"\n{'='*60}")
    print(f"Processing {mode_label} merged dataset …")
    print(f"  directory : {directory}")
    print(f"{'='*60}")

    if not directory.exists():
        print(f"  ⚠  Directory not found — skipping {mode_label}.")
        return

    # ── Load ──────────────────────────────────────────────────────────────────
    print("  Loading parquets … ", end="", flush=True)
    frames, station_ids, date_info = load_merged_parquets(directory)
    if not frames:
        print("no parquets found — skipping.")
        return

    n_stations  = date_info["n_files_ok"]
    modal_rows  = date_info["modal_rows_per_station"]
    date_start  = date_info["date_start"]
    date_end    = date_info["date_end"]
    total_rows  = sum(len(df) for df in frames)

    # n_expected_total: denominator for pct_missing_of_expected.
    # Each station should contribute modal_rows time-points regardless of
    # how many sensors it actually measured.
    n_expected = n_stations * modal_rows

    print(f"{n_stations} stations  |  {total_rows:,} total rows  "
          f"|  {modal_rows:,} expected rows/station")

    # ── Unique entity counts ──────────────────────────────────────────────────
    print("  Counting unique entities (mirroring build_dataset.py lookup) …")
    entities = count_unique_entities(station_ids)
    print(
        f"    AirQ stations (parquets)             : {entities['n_unique_airq_stations']}"
    )
    print(
        f"    AirQ stations with AEMET pair row    : {entities['n_airq_stations_with_aemet_pair']}"
    )
    print(
        f"    AirQ stations in inventory           : {entities['n_airq_stations_in_inventory']}"
    )
    print(
        f"    Unique AEMET (assigned / with_data)  : "
        f"{entities['n_unique_aemet_stations_assigned']} / "
        f"{entities['n_unique_aemet_stations_with_data']}"
    )
    print(
        f"    Unique munis  (assigned / with_data) : "
        f"{entities['n_unique_munis_assigned']} / "
        f"{entities['n_unique_munis_with_data']}"
    )
    print(
        f"    Munis by MITMA feed (pernoc/personas/viajes): "
        f"{entities['n_unique_munis_with_pernoctaciones']} / "
        f"{entities['n_unique_munis_with_personas']} / "
        f"{entities['n_unique_munis_with_viajes']}"
    )

    # ── Lag metadata ─────────────────────────────────────────────────────────
    # In hourly mode, AEMET and MITMA are aligned at lag d-1 (the previous
    # day's closed observation) to prevent data leakage at forecast time.
    # In daily mode all sources share the same calendar date (no lag needed
    # because the full day's information is available once the day closes).
    is_hourly = (temporal_resolution == "hourly")
    external_lag = "d-1" if is_hourly else "same_day_d"

    # ── Build rows ────────────────────────────────────────────────────────────
    rows: list[dict] = []
    dataset_label = f"MERGED_{mode_label}"

    add_overview(rows, dataset_label, {
        "temporal_resolution"         : temporal_resolution,
        "date_start"                  : date_start,
        "date_end"                    : date_end,
        "modal_rows_per_station"      : modal_rows,
        "total_rows_all_stations"     : total_rows,
        **entities,
        "n_expected_total_per_var"    : n_expected,
        # Lag applied to external features by build_dataset.py
        "aemet_temporal_lag"          : external_lag,
        "mitma_temporal_lag"          : external_lag,
        "airq_temporal_lag"           : "none (target variable, never lagged)",
        "festivos_temporal_lag"       : "none (known calendar fact, no lag needed)",
        "sources"                     : (
            "AIRQ (MITECO) + AEMET + MITMA (pernoctaciones / personas / viajes)"
            " + FESTIVOS"
        ),
        "note_pct_missing_of_expected": (
            "Fraction of n_airq_stations × modal_rows_per_station that are "
            "either absent or NaN; denominator is the same for all variables "
            "so cross-variable comparisons are meaningful."
        ),
    })

    def process_group(
        group_label: str,
        col_list: list[str],
        units_dict: dict[str, str],
        default_unit: str = "",
        lag: str | None = None,
    ) -> None:
        """Emit per-variable stats rows.  *lag* is written as a leading
        overview-style row so the consuming model/reader knows the temporal
        alignment of this group."""
        print(f"  {group_label} … ", end="", flush=True)

        # Emit the lag as an overview metric for this group so it appears in
        # the CSV alongside the variable rows and is unambiguous.
        if lag is not None:
            rows.append({
                "dataset" : group_label,
                "variable": "overview",
                "unit"    : "",
                "metric"  : "temporal_lag",
                "value"   : lag,
            })

        n_found = 0
        for var in col_list:
            if any(var in df.columns for df in frames):
                n_found += 1
            stats = pooled_stats(frames, var, n_expected_total=n_expected)
            add_variable(rows, group_label, var,
                         units_dict.get(var, default_unit), stats)
        print(f"done  ({n_found}/{len(col_list)} columns found in parquets)")

    # AirQ — no lag, it is the target variable
    process_group("AIRQ", airq_cols, AIRQ_UNITS, "µg/m³", lag="none")

    # AEMET — d-1 in hourly mode, same day in daily mode
    process_group("AEMET", AEMET_COLS, AEMET_UNITS, lag=external_lag)

    # MITMA sub-groups — same lag rule as AEMET
    process_group("MITMA_PERNOCTACIONES", MITMA_STAYS_COLS,
                  {"stays_visitor_ratio": "ratio (0-1)"}, "persons",
                  lag=external_lag)
    process_group("MITMA_PERSONAS", MITMA_POP_COLS,
                  {"pop_mobile_ratio": "ratio (0-1)"}, "persons",
                  lag=external_lag)
    process_group("MITMA_VIAJES", MITMA_TRIPS_COLS, MITMA_TRIPS_UNITS, "trips",
                  lag=external_lag)

    # Festivos — no lag (public calendar, known in advance)
    process_group("FESTIVOS", FESTIVOS_COLS, FESTIVOS_UNITS, "binary", lag="none")

    # ── Write CSV ─────────────────────────────────────────────────────────────
    out_df = pd.DataFrame(rows, columns=["dataset", "variable", "unit", "metric", "value"])
    out_df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\n  ✓ Output → {output_file}  ({len(rows):,} rows)")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    process_mode(
        directory           = HOURLY_DIR,
        airq_cols           = AIRQ_HOURLY_COLS,
        temporal_resolution = "hourly",
        output_file         = OUTPUT_HOURLY,
    )
    process_mode(
        directory           = DAILY_DIR,
        airq_cols           = AIRQ_DAILY_COLS,
        temporal_resolution = "daily",
        output_file         = OUTPUT_DAILY,
    )
    print("\nDone.")
