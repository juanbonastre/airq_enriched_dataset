"""
transform_to_daily.py
=====================
Transforma los CSV horarios por estación que produce process_airq_stations.py
en una versión diaria con agregados {mean, min, max} por contaminante,
imitando el estilo de AEMET (tmed, tmin, tmax, etc.).

Entrada:
  data/stations/{COD_LOCAL}.csv     ← horario, cols: datetime, NO2, NOx, PM10, ...

Salida:
  data_daily/stations/{COD_LOCAL}.csv
      cols: date, NO2_mean, NO2_min, NO2_max, NOx_mean, ..., PM10_max, ...

Reglas de agregación:
  Para cada día calendario y cada contaminante presente en el fichero,
  se calculan tres estadísticos a partir de las horas válidas (no-NaN).
  Si el número de horas válidas en un día es menor que `--min-hours`
  (por defecto 18, equivalente a la regla EU del 75% de cobertura para
  agregados diarios válidos), las tres estadísticas de ese (día,
  contaminante) salen como NaN.

Idempotencia: si el CSV de salida ya existe, la estación se omite.
Usa --force para sobreescribir todos.

Uso:
  python transform_to_daily.py
  python transform_to_daily.py --data-dir /ruta/data --out-dir /ruta/data_daily
  python transform_to_daily.py --min-hours 12       # umbral más laxo
  python transform_to_daily.py --solo 1022001       # solo una estación (debug)
  python transform_to_daily.py --force              # sobreescribir existentes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# ── Defaults ──────────────────────────────────────────────────────────────────
DATA_DIR_DEFAULT     = HERE / "data"
OUT_DIR_DEFAULT      = HERE / "data_daily"
MIN_HOURS_DEFAULT    = 18           # 75% de 24, regla EU para agregados válidos
STATS                = ("mean", "min", "max")


# ── Núcleo de la transformación ───────────────────────────────────────────────

def hourly_to_daily(df_hourly: pd.DataFrame, min_hours: int) -> pd.DataFrame:
    """
    Convierte un DataFrame horario (índice datetime, columnas = contaminantes)
    en un DataFrame diario con columnas {col}_mean, {col}_min, {col}_max
    para cada columna de entrada.

    - Agrupa por fecha calendario (truncando la hora del índice).
    - Días con menos de `min_hours` horas válidas para un contaminante quedan
      como NaN en las tres columnas correspondientes.
    """
    if df_hourly.empty:
        return pd.DataFrame()

    # Asegurar índice datetime y agrupador por fecha
    df = df_hourly.copy()
    df.index = pd.to_datetime(df.index)
    by_day = df.groupby(df.index.normalize())

    # Para cada columna, calcular n_valid + agregados
    out_blocks = []
    for col in df.columns:
        n_valid = by_day[col].count()
        agg = by_day[col].agg(["mean", "min", "max"])
        agg.columns = [f"{col}_{s}" for s in agg.columns]
        # Enmascarar días con cobertura insuficiente
        bad = n_valid < min_hours
        agg.loc[bad, :] = np.nan
        out_blocks.append(agg)

    daily = pd.concat(out_blocks, axis=1)
    daily.index.name = "date"

    # Reindexar a un rango diario continuo entre el primer y último día con datos
    if not daily.empty:
        full_idx = pd.date_range(daily.index.min(), daily.index.max(),
                                 freq="D", name="date")
        daily = daily.reindex(full_idx)

    return daily


# ── Procesado por estación ────────────────────────────────────────────────────

def process_station(in_path: Path, out_path: Path,
                    min_hours: int, force: bool) -> str:
    """
    Lee la estación horaria, escribe la versión diaria.
    Devuelve 'skipped', 'ok', o 'error'.
    """
    if out_path.exists() and not force:
        return "skipped"

    try:
        df = pd.read_csv(in_path, parse_dates=["date"], index_col="date")
    except Exception as e:
        print(f"    ❌  no se pudo leer {in_path.name}: {e}", flush=True)
        return "error"

    if df.empty:
        print(f"    ⚠️  fichero vacío: {in_path.name}", flush=True)
        return "error"

    daily = hourly_to_daily(df, min_hours=min_hours)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out_path)

    n_rows = len(daily)
    n_cols = daily.shape[1]
    n_full = daily.notna().any(axis=1).sum()
    print(f"    ✓  {n_rows} días ({n_full} con dato) × {n_cols} cols → {out_path.name}",
          flush=True)
    return "ok"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]

    parser = argparse.ArgumentParser(
        description="Transforma los CSV horarios de calidad del aire en agregados diarios"
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR_DEFAULT),
                        help=f"Directorio raíz con stations/*.csv horarios "
                             f"(default: {DATA_DIR_DEFAULT})")
    parser.add_argument("--out-dir",  default=str(OUT_DIR_DEFAULT),
                        help=f"Directorio raíz de salida; se escribirá "
                             f"out-dir/stations/*.csv (default: {OUT_DIR_DEFAULT})")
    parser.add_argument("--min-hours", type=int, default=MIN_HOURS_DEFAULT,
                        help=f"Mínimo de horas válidas por día y contaminante para "
                             f"que las estadísticas diarias sean computadas; los días "
                             f"con menos quedan como NaN. Default: {MIN_HOURS_DEFAULT} "
                             f"(regla EU del 75%%).")
    parser.add_argument("--solo", default=None, metavar="COD_LOCAL",
                        help="Procesar solo esta estación (útil para debug)")
    parser.add_argument("--force", action="store_true",
                        help="Sobreescribe ficheros de salida existentes")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    in_stations  = data_dir / "stations"
    out_stations = out_dir / "stations"

    if not in_stations.exists():
        sys.exit(f"❌  No existe el directorio de entrada: {in_stations}")

    out_stations.mkdir(parents=True, exist_ok=True)

    # Lista de estaciones a procesar
    if args.solo:
        files = [in_stations / f"{args.solo}.csv"]
        if not files[0].exists():
            sys.exit(f"❌  Estación no encontrada: {files[0]}")
    else:
        files = sorted(in_stations.glob("*.csv"))

    print(f"\n{'='*60}", flush=True)
    print(f"  Air Quality: hourly → daily aggregates", flush=True)
    print(f"  Entrada:    {in_stations}", flush=True)
    print(f"  Salida:     {out_stations}", flush=True)
    print(f"  min_hours:  {args.min_hours}", flush=True)
    print(f"  Estaciones: {len(files)}", flush=True)
    print(f"{'='*60}\n", flush=True)

    counts = {"ok": 0, "skipped": 0, "error": 0}
    t0 = time.perf_counter()
    for i, in_path in enumerate(files, 1):
        cod = in_path.stem
        out_path = out_stations / f"{cod}.csv"
        print(f"[{i:>4}/{len(files)}] {cod}", flush=True)
        status = process_station(in_path, out_path, args.min_hours, args.force)
        counts[status] += 1

    elapsed = time.perf_counter() - t0
    print(f"\n{'='*60}")
    print(f"  ✅  Completadas:  {counts['ok']}")
    print(f"  ↩  Omitidas:     {counts['skipped']}")
    print(f"  ❌  Errores:      {counts['error']}")
    print(f"  ⏱  Tiempo total: {elapsed:.1f}s")
    print(f"  📁  Salida:       {out_stations}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
