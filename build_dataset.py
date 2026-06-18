"""
build_dataset.py
================
Pre-calcula el dataset conjunto para cada estación airq y lo guarda como
parquet en datasets/airq_esp/stations_merged/ (o stations_merged_daily/ si
se usa --daily-airq).

Modo HORARIO (default):
  Por cada estación airq (station_id):
    - Carga los datos horarios de airq
    - Busca la estación aemet par y añade sus datos diarios (lag d-1) expandidos a horario
    - Añade datos de movilidad del municipio (pernoctaciones, personas, viajes) (lag d-1)
    - Añade festivos del día (sin lag)
    - Guarda el resultado como stations_merged/{station_id}.parquet (una fila por hora)

Modo DIARIO (--daily-airq):
  Granularidad completamente diaria — todas las features son del día D:
    - Carga los agregados diarios de airq desde airq/data_daily/stations/
      (generados por airq/transform_to_daily.py)
    - AEMET y movilidad se unen directamente al día D (SIN lag d-1)
    - Festivos del día D (sin lag)
    - Guarda el resultado como stations_merged_daily/{station_id}.parquet (una fila por día)

  Razonamiento: en el modo diario ya se conoce la totalidad del día D al
  cierre de la jornada, por lo que no es necesario usar datos del día anterior.
  El lag d-1 se aplica solo en el modo horario, donde durante el día en curso
  la meteorología y movilidad del día completo aún no están disponibles.

Columnas del dataset final HORARIO (en orden):
  date (index, hourly)
  -- AirQ -- NO2, NOx, PM10, O3, CO, SO2, C6H6, PM25
  -- AEMET (d-1) -- temp_mean, precip, temp_min, temp_max, wind_speed, wind_gust,
                    humidity_mean, humidity_max, humidity_min
  -- Overnight stays (d-1) -- stays_total, stays_visitors, stays_residents, stays_visitor_ratio
  -- Population (d-1) -- pop_age_*, pop_trips_*, pop_mobile_ratio
  -- Trips (d-1) -- trips_inbound, trips_inbound_km, ...
  -- Holidays (d) -- national_holiday, regional_holiday

Columnas del dataset final DIARIO (en orden):
  date (index, daily)
  -- AirQ (d) -- NO2_mean, NO2_min, NO2_max, NOx_mean, ..., PM25_max
  -- AEMET (d)  -- temp_mean, precip, temp_min, temp_max, wind_speed, wind_gust,
                   humidity_mean, humidity_max, humidity_min
  -- Overnight stays (d) / Population (d) / Trips (d) -- same columns as hourly
  -- Holidays (d) -- national_holiday, regional_holiday

Uso:
  python build_dataset.py                          # modo horario (default)
  python build_dataset.py --daily-airq             # modo diario
  python build_dataset.py --solo 1022001           # solo una estación (debug)
  python build_dataset.py --no-borrar-existentes   # salta estaciones ya procesadas
"""

import sys
import time
import argparse
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from column_names import (
    AIRQ_INV_RENAME, AEMET_METEO_RENAME, FESTIVOS_RENAME,
    PERNOC_RENAME, PERSONAS_RENAME, VIAJES_RENAME, MERGED_EXTRA_RENAME,
)

# ── Rutas ─────────────────────────────────────────────────────────────────────
DS_ROOT                = Path(__file__).parent
AIRQ_STATIONS_DIR      = DS_ROOT / "airq" / "data" / "stations"
AIRQ_DAILY_STATIONS_DIR= DS_ROOT / "airq" / "data_daily" / "stations"
AIRQ_STATIONS_INFO     = DS_ROOT / "airq" / "data" / "airq_stations.csv"
AEMET_STATIONS_DIR     = DS_ROOT / "aemet" / "data" / "stations"
AEMET_STATION_PAIRS    = DS_ROOT / "aemet_station_pairs" / "aemet_station_pairs.csv"
PERNOCTACIONES_DIR     = DS_ROOT / "mitma_movility" / "data" / "overnight_stays"
PERSONAS_DIR           = DS_ROOT / "mitma_movility" / "data" / "people"
VIAJES_DIR             = DS_ROOT / "mitma_movility" / "data" / "trips"
FESTIVOS_PATH          = DS_ROOT / "holidays" / "holidays_spain.csv"
OUT_DIR                = DS_ROOT / "stations_merged"
OUT_DIR_DAILY          = DS_ROOT / "stations_merged_daily"

# ── Columnas esperadas por dataset ────────────────────────────────────────────
AIRQ_COLS = ["NO2", "NOx", "PM10", "O3", "CO", "SO2", "C6H6", "PM25"]
# Daily-AIRQ: tres agregados {mean, min, max} por contaminante
AIRQ_DAILY_STATS = ("mean", "min", "max")
AIRQ_DAILY_COLS  = [f"{p}_{s}" for p in AIRQ_COLS for s in AIRQ_DAILY_STATS]
AEMET_COLS = ["temp_mean", "precip", "temp_min", "temp_max", "wind_speed", "wind_gust",
              "humidity_mean", "humidity_max", "humidity_min"]
PERNOC_COLS = ["stays_total", "stays_visitors", "stays_residents", "stays_visitor_ratio"]
PERSONAS_COLS = [
    "pop_age_0_25", "pop_age_25_45", "pop_age_45_65", "pop_age_65_100",
    "pop_trips_0", "pop_trips_1", "pop_trips_2", "pop_trips_2plus", "pop_mobile_ratio",
]
VIAJES_COLS = [
    "trips_inbound", "trips_inbound_km",
    "trips_inbound_act_home", "trips_inbound_act_frequent",
    "trips_inbound_act_infrequent", "trips_inbound_act_work_study",
    "trips_inbound_income_high", "trips_inbound_income_low", "trips_inbound_income_mid",
    "trips_inbound_age_0_25", "trips_inbound_age_25_45", "trips_inbound_age_45_65",
    "trips_inbound_age_65_100", "trips_inbound_age_na",
    "trips_inbound_residents", "trips_inbound_nonresidents",
    "trips_outbound", "trips_outbound_km",
    "trips_outbound_act_home", "trips_outbound_act_frequent",
    "trips_outbound_act_infrequent", "trips_outbound_act_work_study",
    "trips_internal",
]
FESTIVOS_COLS = ["national_holiday", "regional_holiday"]

ALL_COLS = AIRQ_COLS + AEMET_COLS + PERNOC_COLS + PERSONAS_COLS + VIAJES_COLS + FESTIVOS_COLS + ["area_type"]

# ── Mapeos provincia → CCAA ───────────────────────────────────────────────────
PROVINCIA_TO_CODAUTO = {
    "01": "16", "20": "16", "48": "16",   # País Vasco
    "02": "08", "13": "08", "16": "08", "19": "08", "45": "08",  # Castilla-La Mancha
    "03": "10", "12": "10", "46": "10",   # Comunitat Valenciana
    "04": "01", "11": "01", "14": "01", "18": "01",
    "21": "01", "23": "01", "29": "01", "41": "01",  # Andalucía
    "05": "07", "09": "07", "24": "07", "34": "07",
    "37": "07", "40": "07", "42": "07", "47": "07", "49": "07",  # Castilla y León
    "06": "11", "10": "11",               # Extremadura
    "07": "04",                            # Illes Balears
    "08": "09", "17": "09", "25": "09", "43": "09",  # Cataluña
    "15": "12", "27": "12", "32": "12", "36": "12",  # Galicia
    "22": "02", "44": "02", "50": "02",   # Aragón
    "26": "17",                            # La Rioja
    "28": "13",                            # Comunidad de Madrid
    "30": "14",                            # Región de Murcia
    "31": "15",                            # Comunidad Foral de Navarra
    "33": "03",                            # Principado de Asturias
    "35": "05", "38": "05",               # Canarias
    "39": "06",                            # Cantabria
    "51": "18",                            # Ceuta
    "52": "19",                            # Melilla
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _s(seconds: float) -> str:
    if seconds < 60: return f"{seconds:.1f}s"
    return f"{int(seconds//60)}m{int(seconds%60):02d}s"


def daily_to_hourly(df_daily: pd.DataFrame,
                    hourly_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Expande un DataFrame con índice de fechas (datetime.date o Timestamp)
    al índice horario repitiendo cada día 24 veces."""
    df = df_daily.copy()
    df.index = pd.to_datetime(df.index).normalize()
    # Crear mapping fecha → fila
    date_keys = hourly_index.normalize()
    return df.reindex(date_keys).set_index(hourly_index)


def apply_lag(df_daily: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """Desplaza los datos: la fila de fecha D se asignará a D+lag_days."""
    df = df_daily.copy()
    df.index = pd.to_datetime(df.index) + pd.Timedelta(days=lag_days)
    return df


# ── Carga de metadatos (una sola vez) ─────────────────────────────────────────

def cargar_metadatos() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carga airq_stations, aemet_station_pairs y festivos."""
    print("📋 Loading metadata...", flush=True)

    airq_stations = pd.read_csv(AIRQ_STATIONS_INFO, dtype=str)
    # Support both old (Spanish) and new (English) column names in the inventory
    if "station_id" not in airq_stations.columns and "COD_LOCAL" in airq_stations.columns:
        airq_stations = airq_stations.rename(columns=AIRQ_INV_RENAME)
    airq_stations["station_id"]       = airq_stations["station_id"].astype(str)
    airq_stations["province_code"]    = airq_stations["province_code"].str.zfill(2)
    airq_stations["municipality_code"]= airq_stations["municipality_code"].str.zfill(3)

    pairs = pd.read_csv(AEMET_STATION_PAIRS, dtype=str)
    # Support both old ("cod_local") and new ("station_id") column names
    if "station_id" not in pairs.columns and "cod_local" in pairs.columns:
        pairs = pairs.rename(columns={"cod_local": "station_id"})
    pairs["station_id"] = pairs["station_id"].astype(str)

    # Support both old (Spanish) and new (English) column names in festivos
    date_col = "date" if "date" in pd.read_csv(FESTIVOS_PATH, nrows=0).columns else "fecha"
    festivos = pd.read_csv(FESTIVOS_PATH, parse_dates=[date_col],
                           dtype={"codauto": str})
    if date_col == "fecha":
        festivos = festivos.rename(columns=FESTIVOS_RENAME)
    # codauto may be NaN for national holidays
    festivos["date"]        = festivos["date"].dt.normalize()
    festivos["codauto"]     = festivos["codauto"].fillna("").str.zfill(2)
    nat_col = "is_national"
    festivos[nat_col] = festivos[nat_col].astype(str).str.strip().str.lower() == "true"

    print(f"  {len(airq_stations)} airq stations  |  "
          f"{len(pairs)} aemet pairs  |  "
          f"{len(festivos)} holiday entries", flush=True)
    return airq_stations, pairs, festivos


# ── Procesar una estación ─────────────────────────────────────────────────────

def procesar_estacion(
    cod_local: str,
    airq_stations: pd.DataFrame,
    pairs: pd.DataFrame,
    festivos: pd.DataFrame,
) -> pd.DataFrame | None:
    """
    Construye el DataFrame completo para una estación airq.
    Devuelve None si el fichero airq no existe.
    """

    # ── 1. AirQ (horario) ────────────────────────────────────────────────────
    fpath_airq = AIRQ_STATIONS_DIR / f"{cod_local}.csv"
    if not fpath_airq.exists():
        print(f"    ⚠️  AirQ file not found: {fpath_airq.name}", flush=True)
        return None

    # Support both old ("datetime") and new ("date") index column name
    airq_hdr = pd.read_csv(fpath_airq, nrows=0).columns.tolist()
    airq_idx = "date" if "date" in airq_hdr else "datetime"
    df = pd.read_csv(fpath_airq, parse_dates=[airq_idx], index_col=airq_idx)
    df.index.name = "date"

    # Seleccionar solo columnas de airq que existan
    airq_cols_pres = [c for c in AIRQ_COLS if c in df.columns]
    df = df[airq_cols_pres].copy()

    # Garantizar continuidad horaria (rellenar huecos con NaN)
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_idx)
    df.index.name = "date"

    # Añadir columnas airq ausentes como NaN
    for c in AIRQ_COLS:
        if c not in df.columns:
            df[c] = np.nan

    # ── 2. Metadatos de la estación ──────────────────────────────────────────
    row_st = airq_stations[airq_stations["station_id"] == cod_local]
    if row_st.empty:
        print(f"    ⚠️  Station {cod_local} not found in airq_stations.csv", flush=True)
        cprov = "00"; cmuni = "000"
    else:
        cprov = row_st.iloc[0]["province_code"]       # zero-padded a 2 dígitos
        cmuni = row_st.iloc[0]["municipality_code"]   # zero-padded a 3 dígitos

    muni_ine = cprov + cmuni   # ej: "01022"
    print(f"    📍 cod_local={cod_local}  cprov={cprov}  cmuni={cmuni}  muni_ine={muni_ine}", flush=True)

    # ── 3. AEMET (diario → lag d-1 → horario) ───────────────────────────────
    row_pair = pairs[pairs["station_id"] == cod_local]
    df_aemet = pd.DataFrame(index=full_idx, columns=AEMET_COLS, dtype=float)

    if row_pair.empty:
        print(f"    ⚠️  No AEMET pair for {cod_local}", flush=True)
    else:
        idema = row_pair.iloc[0]["idema"]
        fpath_aemet = AEMET_STATIONS_DIR / f"{idema}.csv"
        if not fpath_aemet.exists():
            print(f"    ⚠️  AEMET file not found: {idema}.csv", flush=True)
        else:
            aemet_hdr = pd.read_csv(fpath_aemet, nrows=0).columns.tolist()
            aemet_idx = "date" if "date" in aemet_hdr else "fecha"
            raw = pd.read_csv(fpath_aemet, parse_dates=[aemet_idx], index_col=aemet_idx)
            raw.index.name = "date"
            # Translate column names if still in Spanish
            raw = raw.rename(columns=AEMET_METEO_RENAME)
            cols_pres = [c for c in AEMET_COLS if c in raw.columns]
            raw = raw[cols_pres]
            raw_lag = apply_lag(raw, lag_days=1)
            df_aemet = daily_to_hourly(raw_lag, full_idx)
            # Añadir columnas ausentes
            for c in AEMET_COLS:
                if c not in df_aemet.columns:
                    df_aemet[c] = np.nan

    df = pd.concat([df, df_aemet[AEMET_COLS]], axis=1)

    # ── 4. Movilidad (diario → lag d-1 → horario) ───────────────────────────
    for dir_path, cols, label in [
        (PERNOCTACIONES_DIR, PERNOC_COLS,    "overnight_stays"),
        (PERSONAS_DIR,       PERSONAS_COLS,  "people"),
        (VIAJES_DIR,         VIAJES_COLS,    "trips"),
    ]:
        fpath = dir_path / f"{muni_ine}.csv"
        print(f"    🔍 {label}: looking for {fpath}", flush=True)
        df_mob = pd.DataFrame(index=full_idx, columns=cols, dtype=float)

        if not fpath.exists():
            ejemplos = sorted(dir_path.glob("*.csv"))[:5] if dir_path.exists() else []
            print(f"    ⚠️  Not found. Examples in {dir_path.name}/: "
                  f"{[p.name for p in ejemplos]}", flush=True)
        else:
            print(f"    ✅ {label} found", flush=True)
            raw = pd.read_csv(fpath, parse_dates=["date"], index_col="date")
            cols_pres = [c for c in cols if c in raw.columns]
            raw = raw[cols_pres]
            raw_lag = apply_lag(raw, lag_days=1)
            df_mob = daily_to_hourly(raw_lag, full_idx)
            for c in cols:
                if c not in df_mob.columns:
                    df_mob[c] = np.nan

        df = pd.concat([df, df_mob[cols]], axis=1)

    # ── 5. Festivos (día D, sin lag) ─────────────────────────────────────────
    codauto = PROVINCIA_TO_CODAUTO.get(cprov)

    # Conjuntos de fechas festivas
    fechas_nac = set(
        festivos.loc[festivos["is_national"], "date"].dt.strftime("%Y-%m-%d")
    )
    fechas_ccaa: set = set()
    if codauto:
        fechas_ccaa = set(
            festivos.loc[
                (~festivos["is_national"]) & (festivos["codauto"] == codauto),
                "date"
            ].dt.strftime("%Y-%m-%d")
        )

    # Construir columnas booleanas usando el índice horario (fecha sin hora)
    fechas_idx = full_idx.strftime("%Y-%m-%d")
    df["national_holiday"] = pd.array(
        [1.0 if f in fechas_nac else 0.0 for f in fechas_idx], dtype=float
    )
    df["regional_holiday"] = pd.array(
        [1.0 if f in fechas_ccaa else 0.0 for f in fechas_idx], dtype=float
    )

    # ── 6. Tipo de área (metadato de la estación) ────────────────────────────
    tipo_area = row_st.iloc[0].get("area_type", "") if not row_st.empty else ""
    df["area_type"] = tipo_area if tipo_area and pd.notna(tipo_area) else None

    # ── 7. Descartar el primer día (movilidad toda NaN por lag d-1) ──────────
    primer_dia = full_idx[0].normalize() + pd.Timedelta(days=1)
    df = df[df.index >= primer_dia]

    # ── 8. Orden canónico de columnas ─────────────────────────────────────────
    col_order = [c for c in ALL_COLS if c in df.columns]
    df = df[col_order]

    return df


# ── Procesar una estación (variante DIARIA) ───────────────────────────────────

def procesar_estacion_daily(
    cod_local: str,
    airq_stations: pd.DataFrame,
    pairs: pd.DataFrame,
    festivos: pd.DataFrame,
) -> pd.DataFrame | None:
    """
    Variante diaria de procesar_estacion. Construye un DataFrame con UNA fila
    por día usando los agregados diarios de calidad del aire generados por
    airq/transform_to_daily.py.

    En esta variante todas las features son del día D (sin lag):
      - AIRQ se carga ya en granularidad diaria desde data_daily/stations/.
      - AEMET se carga en granularidad diaria y se une al día D (sin lag).
      - Movilidad (pernoc/personas/viajes) ídem: diaria, sin lag.
      - Festivos se asignan al día D (sin lag).

    El lag d-1 se omite porque en granularidad diaria ya se conoce la
    totalidad del día al cierre de la jornada.

    Devuelve None si el fichero AIRQ diario no existe.
    """

    # ── 1. AirQ diario ───────────────────────────────────────────────────────
    fpath_airq = AIRQ_DAILY_STATIONS_DIR / f"{cod_local}.csv"
    if not fpath_airq.exists():
        print(f"    ⚠️  Daily AirQ file not found: {fpath_airq.name}", flush=True)
        return None

    df = pd.read_csv(fpath_airq, parse_dates=["date"], index_col="date")
    df.index = df.index.normalize()

    # Seleccionar solo columnas AIRQ_DAILY que existan
    airq_cols_pres = [c for c in AIRQ_DAILY_COLS if c in df.columns]
    df = df[airq_cols_pres].copy()

    # Garantizar continuidad diaria
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D", name="date")
    df = df.reindex(full_idx)

    # Añadir columnas AIRQ diarias ausentes como NaN
    for c in AIRQ_DAILY_COLS:
        if c not in df.columns:
            df[c] = np.nan

    # ── 2. Metadatos de la estación ──────────────────────────────────────────
    row_st = airq_stations[airq_stations["station_id"] == cod_local]
    if row_st.empty:
        print(f"    ⚠️  Station {cod_local} not found in airq_stations.csv", flush=True)
        cprov = "00"; cmuni = "000"
    else:
        cprov = row_st.iloc[0]["province_code"]
        cmuni = row_st.iloc[0]["municipality_code"]

    muni_ine = cprov + cmuni
    print(f"    📍 cod_local={cod_local}  cprov={cprov}  cmuni={cmuni}  muni_ine={muni_ine}", flush=True)

    # ── 3. AEMET (diario, día D, SIN lag, SIN expansión) ────────────────────
    row_pair = pairs[pairs["station_id"] == cod_local]
    df_aemet = pd.DataFrame(index=full_idx, columns=AEMET_COLS, dtype=float)

    if row_pair.empty:
        print(f"    ⚠️  No AEMET pair for {cod_local}", flush=True)
    else:
        idema = row_pair.iloc[0]["idema"]
        fpath_aemet = AEMET_STATIONS_DIR / f"{idema}.csv"
        if not fpath_aemet.exists():
            print(f"    ⚠️  AEMET file not found: {idema}.csv", flush=True)
        else:
            aemet_hdr = pd.read_csv(fpath_aemet, nrows=0).columns.tolist()
            aemet_idx = "date" if "date" in aemet_hdr else "fecha"
            raw = pd.read_csv(fpath_aemet, parse_dates=[aemet_idx], index_col=aemet_idx)
            raw.index.name = "date"
            raw = raw.rename(columns=AEMET_METEO_RENAME)
            cols_pres = [c for c in AEMET_COLS if c in raw.columns]
            raw = raw[cols_pres]
            raw.index = raw.index.normalize()
            df_aemet = raw.reindex(full_idx)
            for c in AEMET_COLS:
                if c not in df_aemet.columns:
                    df_aemet[c] = np.nan

    df = pd.concat([df, df_aemet[AEMET_COLS]], axis=1)

    # ── 4. Movilidad (diario, día D, SIN lag, SIN expansión) ────────────────
    for dir_path, cols, label in [
        (PERNOCTACIONES_DIR, PERNOC_COLS,    "overnight_stays"),
        (PERSONAS_DIR,       PERSONAS_COLS,  "people"),
        (VIAJES_DIR,         VIAJES_COLS,    "trips"),
    ]:
        fpath = dir_path / f"{muni_ine}.csv"
        print(f"    🔍 {label}: looking for {fpath}", flush=True)
        df_mob = pd.DataFrame(index=full_idx, columns=cols, dtype=float)

        if not fpath.exists():
            ejemplos = sorted(dir_path.glob("*.csv"))[:5] if dir_path.exists() else []
            print(f"    ⚠️  Not found. Examples in {dir_path.name}/: "
                  f"{[p.name for p in ejemplos]}", flush=True)
        else:
            print(f"    ✅ {label} found", flush=True)
            raw = pd.read_csv(fpath, parse_dates=["date"], index_col="date")
            cols_pres = [c for c in cols if c in raw.columns]
            raw = raw[cols_pres]
            raw.index = raw.index.normalize()
            df_mob = raw.reindex(full_idx)
            for c in cols:
                if c not in df_mob.columns:
                    df_mob[c] = np.nan

        df = pd.concat([df, df_mob[cols]], axis=1)

    # ── 5. Festivos (día D, sin lag) ─────────────────────────────────────────
    codauto = PROVINCIA_TO_CODAUTO.get(cprov)

    fechas_nac = set(
        festivos.loc[festivos["is_national"], "date"].dt.strftime("%Y-%m-%d")
    )
    fechas_ccaa: set = set()
    if codauto:
        fechas_ccaa = set(
            festivos.loc[
                (~festivos["is_national"]) & (festivos["codauto"] == codauto),
                "date"
            ].dt.strftime("%Y-%m-%d")
        )

    fechas_idx = full_idx.strftime("%Y-%m-%d")
    df["national_holiday"] = pd.array(
        [1.0 if f in fechas_nac else 0.0 for f in fechas_idx], dtype=float
    )
    df["regional_holiday"] = pd.array(
        [1.0 if f in fechas_ccaa else 0.0 for f in fechas_idx], dtype=float
    )

    # ── 6. Tipo de área ──────────────────────────────────────────────────────
    tipo_area = row_st.iloc[0].get("area_type", "") if not row_st.empty else ""
    df["area_type"] = tipo_area if tipo_area and pd.notna(tipo_area) else None

    # ── 7. Orden canónico de columnas ────────────────────────────────────────
    col_order_daily = (
        AIRQ_DAILY_COLS + AEMET_COLS + PERNOC_COLS +
        PERSONAS_COLS + VIAJES_COLS + FESTIVOS_COLS + ["area_type"]
    )
    col_order = [c for c in col_order_daily if c in df.columns]
    df = df[col_order]

    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]
    parser = argparse.ArgumentParser(
        description="Pre-calcula el dataset conjunto por estación airq"
    )
    parser.add_argument(
        "--solo", default=None, metavar="COD_LOCAL",
        help="Procesar solo esta estación (útil para debug)"
    )
    parser.add_argument(
        "--no-borrar-existentes", action="store_true",
        help="Salta estaciones cuyo parquet ya existe en stations_merged/"
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="Guarda también un CSV además del parquet (desactivado por defecto)"
    )
    parser.add_argument(
        "--daily-airq", action="store_true",
        help="Construye el dataset en granularidad DIARIA usando los agregados "
             "de airq/data_daily/stations/ (generados por transform_to_daily.py). "
             "En este modo AEMET y movilidad se unen al día D sin lag (a diferencia "
             "del modo horario donde se usa lag d-1). "
             "El dataset resultante tiene una fila por día y se guarda en stations_merged_daily/."
    )
    args = parser.parse_args(argv)

    # Selección de modo: hourly (default) o daily
    if args.daily_airq:
        out_dir_active     = OUT_DIR_DAILY
        airq_stations_dir  = AIRQ_DAILY_STATIONS_DIR
        procesar_fn        = procesar_estacion_daily
        modo               = "DAILY (--daily-airq)"
    else:
        out_dir_active     = OUT_DIR
        airq_stations_dir  = AIRQ_STATIONS_DIR
        procesar_fn        = procesar_estacion
        modo               = "HOURLY"

    out_dir_active.mkdir(parents=True, exist_ok=True)

    # Cargar metadatos compartidos
    airq_stations, pairs, festivos = cargar_metadatos()

    # Lista de estaciones a procesar
    if args.solo:
        cod_locals = [str(args.solo)]
    else:
        cod_locals = sorted(
            p.stem for p in airq_stations_dir.glob("*.csv")
        )

    print(f"\n🔧 Mode: {modo}")
    print(f"   Stations to process: {len(cod_locals)}")
    print(f"   Output: {out_dir_active}")
    print("=" * 60, flush=True)

    t_total = time.perf_counter()
    ok = 0; skip = 0; err = 0

    for i, cod_local in enumerate(cod_locals, 1):
        out_path = out_dir_active / f"{cod_local}.parquet"

        if args.no_borrar_existentes and out_path.exists():
            print(f"[{i:>4}/{len(cod_locals)}] {cod_local}  ↩ already exists", flush=True)
            skip += 1
            continue

        print(f"[{i:>4}/{len(cod_locals)}] {cod_local}  ...", flush=True, end="")
        t0 = time.perf_counter()

        try:
            df = procesar_fn(cod_local, airq_stations, pairs, festivos)
            if df is None:
                print(f"  ⚠️  skipped", flush=True)
                err += 1
                continue

            df.to_parquet(out_path, index=True)
            if args.csv:
                df.to_csv(out_path.with_suffix(".csv"), index=True)
            elapsed = time.perf_counter() - t0
            fmt = "parquet+csv" if args.csv else "parquet"
            print(f"  ✅  {len(df):,} rows  {len(df.columns)} cols  {elapsed:.1f}s  [{fmt}]", flush=True)
            ok += 1

        except Exception as e:
            print(f"  ❌  {e}", flush=True)
            err += 1

    elapsed_total = time.perf_counter() - t_total
    print(f"\n{'='*60}")
    print(f"  ✅ Completed: {ok}")
    print(f"  ↩ Skipped:   {skip}")
    print(f"  ❌ Errors:    {err}")
    print(f"  ⏱  Total time: {_s(elapsed_total)}")
    print(f"  📁 Output: {out_dir_active}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
