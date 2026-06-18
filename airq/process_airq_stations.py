"""
process_airq_stations.py
========================
Procesa los CSV de calidad del aire del MITECO y genera un CSV por estación
con los datos horarios de todos los contaminantes disponibles (2022-2024).

Entrada:
  ./downloaded_data/{año}/{CONTAMINANTE}_HH_{año}.csv
  (los mismos ficheros que usa AirQEspProvider)

Estructura de salida:
  data/
    airq_stations.csv               ← inventario de estaciones con lat/lon
    stations/
      {COD_LOCAL}.csv               ← datos horarios de cada estación

Columnas de cada {COD_LOCAL}.csv:
  datetime (YYYY-MM-DD HH:MM:SS), NO2, NOx, PM10, PM25, O3, CO, SO2, C6H6

Uso:
  python process_airq_stations.py                     # todas las estaciones
  python process_airq_stations.py --provincias 30 28  # solo esas provincias
  python process_airq_stations.py --años 2022 2023    # rango de años
  python process_airq_stations.py --contaminantes NO2 PM10 O3
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from column_names import AIRQ_INV_RENAME

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
AIRQ_DS_PATH  = Path("downloaded_data")
META_FILES    = [
    (2022, "Metainformacion2022.xlsx",          "Estaciones"),
    (2023, "Metainformacion2023_19022025.xlsx", "Estaciones2023"),
    (2024, "Metainformacion_2024.xlsx",         "Estaciones_2024"),
]
META_DIR      = Path(".")   # directorio con los Excel de metainformación
OUT_DIR       = Path(__file__).resolve().parent / "data"
ALL_YEARS     = [2022, 2023, 2024]
ALL_FEATURES  = ["NO2", "NOx", "PM10", "PM25", "O3", "CO", "SO2", "C6H6"]
HOUR_COLS     = [f"H{h:02d}" for h in range(1, 25)]


# ─────────────────────────────────────────────────────────────────────────────
# Paso 1 — Inventario de estaciones desde los Excel de metainformación
# ─────────────────────────────────────────────────────────────────────────────

def build_station_inventory(meta_dir: Path, out_dir: Path) -> pd.DataFrame:
    """
    Lee los 3 Excel de metainformación y devuelve un inventario de estaciones
    únicas con sus metadatos completos.
    """
    cache = out_dir / "airq_stations.csv"
    if cache.exists():
        print(f"📂 Inventario cacheado: {cache}", flush=True)
        inv = pd.read_csv(cache)
        # Backward compat: rename old Spanish column names if still present
        inv = inv.rename(columns=AIRQ_INV_RENAME)
        return inv

    dfs = []
    for year, fname, sheet in META_FILES:
        path = meta_dir / fname
        if not path.exists():
            print(f"  ⚠️  No encontrado: {path}", flush=True)
            continue
        df = pd.read_excel(path, sheet_name=sheet)
        df["_año"] = year
        dfs.append(df)

    if not dfs:
        raise FileNotFoundError(
            f"No se encontró ningún Excel de metainformación en {meta_dir}\n"
            "Pasa --meta-dir con la ruta correcta."
        )

    all_df = pd.concat(dfs, ignore_index=True)

    # Deduplicar: una fila por COD_LOCAL, conservar la del año más reciente
    all_df_sorted = all_df.sort_values("_año", ascending=False)
    inv = all_df_sorted.drop_duplicates(subset="COD_LOCAL", keep="first").drop(columns=["_año"])

    # Limpiar fechas
    for col in ("FECHA_INI", "FECHA_FIN"):
        if col in inv.columns:
            inv[col] = pd.to_datetime(inv[col], errors="coerce").dt.strftime("%Y-%m-%d")

    out_dir.mkdir(parents=True, exist_ok=True)
    inv = inv.rename(columns=AIRQ_INV_RENAME)
    inv.to_csv(cache, index=False)
    print(f"  ✅ {len(inv)} estaciones → {cache}", flush=True)
    return inv


# ─────────────────────────────────────────────────────────────────────────────
# Paso 2 — Cargar y transformar datos de un contaminante para una estación
# ─────────────────────────────────────────────────────────────────────────────

def load_feature_for_station(
    cod_local: int,
    provincia: int,
    municipio: int,
    estacion: int,
    feature: str,
    years: list[int],
    airq_ds: Path,
) -> pd.Series | None:
    """
    Lee los CSV de un contaminante para los años indicados,
    filtra la estación exacta (PROVINCIA + MUNICIPIO + ESTACION)
    y devuelve una Series horaria con nombre = feature.
    """
    frames = []
    for year in years:
        path = airq_ds / str(year) / f"{feature}_HH_{year}.csv"
        if not path.exists():
            continue

        df = pd.read_csv(path, sep=";", decimal=",", low_memory=False)
        df.columns = [c.strip().upper() for c in df.columns]

        mask = (
            (df["PROVINCIA"] == provincia) &
            (df["MUNICIPIO"] == municipio) &
            (df["ESTACION"]  == estacion)
        )
        df = df[mask].copy()
        if df.empty:
            continue

        df[HOUR_COLS] = df[HOUR_COLS].apply(pd.to_numeric, errors="coerce")
        df["_date"] = pd.to_datetime(
            df["ANNO"].astype(str).str.zfill(4) +
            df["MES"].astype(str).str.zfill(2) +
            df["DIA"].astype(str).str.zfill(2),
            format="%Y%m%d",
        )

        # Una estación puede tener varias magnitudes en el mismo fichero
        # (si hay varios sensores). Promediamos si hay duplicados.
        daily = df.groupby("_date")[HOUR_COLS].mean()

        # Wide → long
        melted = daily.stack().reset_index()
        melted.columns = ["_date", "_hcol", "_value"]
        melted["_hour"] = melted["_hcol"].str[1:].astype(int) - 1
        melted["date"] = melted["_date"] + pd.to_timedelta(melted["_hour"], unit="h")
        melted = melted.set_index("date")["_value"].rename(feature)
        frames.append(melted)

    if not frames:
        return None
    return pd.concat(frames).sort_index()


# ─────────────────────────────────────────────────────────────────────────────
# Paso 3 — Construir y guardar el CSV de una estación
# ─────────────────────────────────────────────────────────────────────────────

def process_station(row: pd.Series, years: list[int], features: list[str],
                    airq_ds: Path, out_dir: Path) -> bool:
    """
    Construye el DataFrame horario de una estación (todos los contaminantes)
    y lo guarda en out_dir/stations/{COD_LOCAL}.csv.

    Retorna True si se generó algún dato.
    """
    cod_local = int(row["station_id"])
    out_path  = out_dir / "stations" / f"{cod_local}.csv"

    if out_path.exists():
        print(f"    ↩  ya procesado", flush=True)
        return True

    provincia = int(row["province_code"])
    municipio = int(row["municipality_code"])
    estacion  = int(row["station_number"])

    series_list = []
    for feat in features:
        s = load_feature_for_station(
            cod_local, provincia, municipio, estacion, feat, years, airq_ds
        )
        if s is not None:
            series_list.append(s)

    if not series_list:
        print(f"    ✗  sin datos", flush=True)
        return False

    df = pd.concat(series_list, axis=1).sort_index()
    df.index.name = "date"

    # Garantizar frecuencia horaria continua
    if not df.empty:
        fi = df.index.min()
        ff = df.index.max()
        full_idx = pd.date_range(fi, ff, freq="h", name="date")
        df = df.reindex(full_idx)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)

    n_cols = len(series_list)
    n_rows = df.notna().any(axis=1).sum()
    print(f"    ✓  {n_rows} horas × {n_cols} contaminantes → {out_path.name}", flush=True)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(years: list[int], provincias: list[int] | None, features: list[str],
         airq_ds: Path, meta_dir: Path, out_dir: Path):

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}", flush=True)
    print(f"  Air Quality Station Extractor — MITECO", flush=True)
    print(f"  Años:          {years}", flush=True)
    print(f"  Contaminantes: {features}", flush=True)
    print(f"  Fuente:        {airq_ds}", flush=True)
    print(f"  Salida:        {out_dir}", flush=True)
    if provincias:
        print(f"  Provincias:    {provincias}", flush=True)
    print(f"{'='*60}\n", flush=True)

    # 1. Inventario de estaciones
    inv = build_station_inventory(meta_dir, out_dir)

    if provincias:
        inv = inv[inv["province_code"].isin(provincias)]
        print(f"  Estaciones filtradas: {len(inv)}\n", flush=True)

    print(f"📡 Estaciones a procesar: {len(inv)}\n", flush=True)

    # 2. Procesar estación por estación
    ok = fallo = 0
    for i, (_, row) in enumerate(inv.iterrows(), 1):
        cod    = int(row["station_id"])
        nombre = str(row.get("name", "")).strip()
        prov   = str(row.get("province_name", row["province_code"])).strip()
        muni   = str(row.get("municipality_name", row["municipality_code"])).strip()
        print(f"[{i:>4}/{len(inv)}] {cod}  —  {nombre}  ({prov} / {muni})", flush=True)

        if process_station(row, years, features, airq_ds, out_dir):
            ok += 1
        else:
            fallo += 1

    print(f"\n{'='*60}", flush=True)
    print(f"  ✅  Extracción completada", flush=True)
    print(f"      Con datos:  {ok}", flush=True)
    print(f"      Sin datos:  {fallo}", flush=True)
    print(f"      Directorio: {out_dir}/stations/", flush=True)
    print(f"{'='*60}\n", flush=True)


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]

    parser = argparse.ArgumentParser(
        description="Extrae datos de calidad del aire del MITECO por estación"
    )
    parser.add_argument(
        "--años", nargs="+", type=int, default=None, metavar="AÑO",
        help="Rango de años. 1 valor = ese año. 2 valores = rango. Ej: --años 2022 2024"
    )
    parser.add_argument(
        "--provincias", nargs="*", type=int, default=None,
        help="Filtrar por código INE de provincia, ej: --provincias 30 28"
    )
    parser.add_argument(
        "--contaminantes", nargs="*", default=None,
        choices=ALL_FEATURES,
        help=f"Contaminantes a extraer (default: todos). Opciones: {ALL_FEATURES}"
    )
    parser.add_argument(
        "--airq-dir", default=str(AIRQ_DS_PATH),
        help=f"Directorio con los CSV del MITECO (default: {AIRQ_DS_PATH})"
    )
    parser.add_argument(
        "--meta-dir", default=str(META_DIR),
        help=f"Directorio con los Excel de metainformación (default: {META_DIR})"
    )
    parser.add_argument(
        "--out-dir", default=str(OUT_DIR),
        help=f"Directorio de salida (default: {OUT_DIR})"
    )
    args = parser.parse_args(argv)

    # Resolver años
    if args.años is None:
        years = ALL_YEARS
    elif len(args.años) == 1:
        years = [args.años[0]]
    else:
        a, b = sorted(args.años[:2])
        years = list(range(a, b + 1))

    main(
        years      = years,
        provincias = args.provincias,
        features   = args.contaminantes or ALL_FEATURES,
        airq_ds    = Path(args.airq_dir),
        meta_dir   = Path(args.meta_dir),
        out_dir    = Path(args.out_dir),
    )
