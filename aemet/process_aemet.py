"""
process_aemet.py
================
Procesa los CSV brutos de estaciones AEMET (descargados con
download_aemet_stations.py) y escribe un CSV limpio por estación,
eliminando columnas que no son features del modelo ML.

Sustituye el flujo anterior merge_aemet.py → split_aemet.py, que producía
un CSV global intermedio innecesario (≈1M filas) solo para re-dividirlo.

Columnas que se eliminan (metadatos / no usados como features):
  indicativo, nombre, provincia, altitud,
  horatmin, horatmax, dir, horaracha,
  horaHrMax, horaHrMin,
  presMax, horaPresMax, presMin, horaPresMin,
  sol

Idempotencia: si el CSV de salida ya existe, se omite esa estación.
Usa --force para sobreescribir todos.

Uso:
  python process_aemet.py                          # defaults: downloaded_data/stations → data/stations
  python process_aemet.py --raw-dir /ruta/raw      # directorio con CSVs brutos
  python process_aemet.py --out-dir /ruta/clean    # directorio de salida
  python process_aemet.py --force                  # sobreescribir existentes
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from column_names import AEMET_METEO_RENAME

HERE = Path(__file__).resolve().parent

# Columns to drop from raw AEMET downloads (timing, metadata, unused variables)
COLS_DROP = {
    "indicativo", "nombre", "provincia", "altitud",
    "horatmin", "horatmax",
    "dir",
    "horaracha",
    "horaHrMax", "horaHrMin",
    "presMax", "horaPresMax",
    "presMin", "horaPresMin",
    "sol",
}

# Expected string columns (station codes can be alphanumeric like "0009X")
STRING_COLS = {"indicativo", "fecha", "date"}


def process_station(raw_path: Path, out_path: Path, force: bool) -> str:
    """
    Reads a raw AEMET station CSV, drops unwanted columns, writes the clean
    version. Returns 'skipped', 'ok', or 'error'.
    """
    if out_path.exists() and not force:
        return "skipped"

    try:
        header = pd.read_csv(raw_path, nrows=0).columns.tolist()
        dtype_map = {c: str for c in STRING_COLS if c in header}
        df = pd.read_csv(raw_path, dtype=dtype_map, low_memory=False)
    except Exception as e:
        print(f"  ⚠️  Error leyendo {raw_path.name}: {e}", flush=True)
        return "error"

    # Drop unwanted columns (only those present)
    drop = [c for c in COLS_DROP if c in df.columns]
    df = df.drop(columns=drop)

    # Translate any remaining Spanish column names to English
    df = df.rename(columns=AEMET_METEO_RENAME)

    # Ensure date column is present and rows are sorted
    date_col = "date" if "date" in df.columns else None
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return "ok"


def main():
    parser = argparse.ArgumentParser(
        description="Limpia los CSV brutos de AEMET descartando columnas no usadas"
    )
    parser.add_argument(
        "--raw-dir", type=Path,
        default=HERE / "downloaded_data" / "stations",
        help="Directorio con los CSV brutos descargados (default: downloaded_data/stations/)",
    )
    parser.add_argument(
        "--out-dir", type=Path,
        default=HERE / "data" / "stations",
        help="Directorio de salida con un CSV limpio por estación (default: data/stations/)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Sobreescribir ficheros de salida existentes",
    )
    args = parser.parse_args()

    raw_dir = args.raw_dir
    out_dir = args.out_dir

    if not raw_dir.is_dir():
        print(f"❌  No existe el directorio de entrada: {raw_dir}", file=sys.stderr)
        sys.exit(1)

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        print(f"❌  No hay ficheros CSV en: {raw_dir}", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂  Entrada:  {raw_dir}  ({len(csv_files)} ficheros)")
    print(f"📂  Salida:   {out_dir}")
    print(f"🔄  Force:    {'sí' if args.force else 'no (omite existentes)'}\n")

    ok = skipped = errors = 0
    for i, raw_path in enumerate(csv_files, 1):
        out_path = out_dir / raw_path.name
        status = process_station(raw_path, out_path, args.force)
        if status == "ok":
            ok += 1
            print(f"  ✅  [{i:>4}/{len(csv_files)}] {raw_path.name}", flush=True)
        elif status == "skipped":
            skipped += 1
        else:
            errors += 1
            print(f"  ❌  [{i:>4}/{len(csv_files)}] {raw_path.name}  — error", flush=True)

    print(f"\n{'='*50}")
    print(f"  Procesados:  {ok}")
    print(f"  Omitidos:    {skipped}  (ya existían)")
    print(f"  Errores:     {errors}")
    print(f"  Directorio:  {out_dir}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
