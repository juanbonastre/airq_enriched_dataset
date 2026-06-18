"""
get_airq_stations.py
====================
Consolida las estaciones de calidad del aire de los 3 archivos de
metainformación del MITECO (2022, 2023, 2024) en un único CSV limpio.

Lógica de deduplicación:
  - Clave única: COD_LOCAL  (identificador de estación)
  - Para estaciones que aparecen en varios años se conservan los datos
    del año más reciente (coordenadas, nombre, tipo, etc.)
  - Se añade la columna 'años_activa' con los años en que aparece
    (ej: "2022,2023,2024") y 'n_años' con el conteo

Salida:
  airq_stations.csv   ← estaciones únicas con todos sus campos

Uso:
  python get_airq_stations.py
  python get_airq_stations.py --meta-dir /ruta/a/los/excels
  python get_airq_stations.py --out otro_nombre.csv
"""

import sys
import argparse
from pathlib import Path

import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
META_FILES = [
    (2022, "Metainformacion2022.xlsx",          "Estaciones"),
    (2023, "Metainformacion2023_19022025.xlsx", "Estaciones2023"),
    (2024, "Metainformacion_2024.xlsx",         "Estaciones_2024"),
]
DEFAULT_META_DIR = "."
DEFAULT_OUT      = "airq_stations.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(meta_dir: str, out_path: str):
    print("=" * 60, flush=True)
    print("  Estaciones de calidad del aire — MITECO", flush=True)
    print("=" * 60, flush=True)

    # ── 1. Leer los 3 Excel ──────────────────────────────────────────────────
    dfs_por_año = {}
    for year, fname, sheet in META_FILES:
        path = Path(meta_dir) / fname
        if not path.exists():
            print(f"  ⚠️  No encontrado: {path}", flush=True)
            continue
        df = pd.read_excel(path, sheet_name=sheet)
        df["_año"] = year
        dfs_por_año[year] = df
        print(f"  ✅ {year}: {len(df)} estaciones leídas de {fname}", flush=True)

    if not dfs_por_año:
        print("❌ No se encontró ningún archivo. Revisa --meta-dir.", flush=True)
        sys.exit(1)

    # ── 2. Concatenar todos los años ─────────────────────────────────────────
    all_df = pd.concat(dfs_por_año.values(), ignore_index=True)
    print(f"\n  Total filas (con duplicados): {len(all_df)}", flush=True)

    # ── 3. Calcular años_activa y n_años por estación ────────────────────────
    años_por_estacion = (
        all_df.groupby("COD_LOCAL")["_año"]
        .apply(lambda s: ",".join(str(y) for y in sorted(s.unique())))
        .reset_index()
        .rename(columns={"_año": "años_activa"})
    )
    años_por_estacion["n_años"] = años_por_estacion["años_activa"].str.count(",") + 1

    # ── 4. Deduplicar: conservar la fila del año más reciente ────────────────
    all_df_sorted = all_df.sort_values("_año", ascending=False)
    unique_df = all_df_sorted.drop_duplicates(subset="COD_LOCAL", keep="first")
    unique_df = unique_df.drop(columns=["_año"])

    # ── 5. Unir con info de años ─────────────────────────────────────────────
    result = unique_df.merge(años_por_estacion, on="COD_LOCAL", how="left")

    # ── 6. Limpiar fechas ────────────────────────────────────────────────────
    for col in ("FECHA_INI", "FECHA_FIN"):
        if col in result.columns:
            result[col] = pd.to_datetime(result[col], errors="coerce").dt.strftime("%Y-%m-%d")

    # ── 7. Reordenar columnas: identificadores primero, coords, luego el resto
    id_cols    = ["COD_LOCAL", "COD_ESTACION_DEM", "PROVINCIA", "MUNICIPIO",
                  "ESTACION", "N_CCAA", "N_PROVINCIA", "N_MUNICIPIO", "NOMBRE"]
    coord_cols = ["LATITUD_G", "LONGITUD_G", "ALTITUD"]
    meta_cols  = ["TIPO_ESTACION", "TIPO_AREA", "TIPO_SUBAREA_RURAL",
                  "EST", "ZONA", "N_RED", "DIRECCION",
                  "FECHA_INI", "FECHA_FIN", "años_activa", "n_años"]

    ordered = [c for c in id_cols + coord_cols + meta_cols if c in result.columns]
    rest    = [c for c in result.columns if c not in ordered]
    result  = result[ordered + rest]

    # ── 8. Guardar ───────────────────────────────────────────────────────────
    result.to_csv(out_path, index=False, encoding="utf-8-sig")

    # ── 9. Resumen ───────────────────────────────────────────────────────────
    print(f"\n✅ CSV guardado: {out_path}", flush=True)
    print(f"   Estaciones únicas:  {len(result)}", flush=True)
    print(f"   Columnas:           {list(result.columns)}", flush=True)
    print(f"\n   Por años activos:", flush=True)
    for n, cnt in result["n_años"].value_counts().sort_index().items():
        label = "año " if n == 1 else "años"
        print(f"     {n} {label}: {cnt} estaciones", flush=True)
    print(f"\n   Por tipo de estación:", flush=True)
    for tipo, cnt in result["TIPO_ESTACION"].value_counts().items():
        print(f"     {tipo}: {cnt}", flush=True)
    print(f"\n   Por tipo de área:", flush=True)
    for area, cnt in result["TIPO_AREA"].value_counts().items():
        print(f"     {area}: {cnt}", flush=True)
    print(f"\n--- Primeras 3 filas ---", flush=True)
    print(result[["COD_LOCAL","COD_ESTACION_DEM","N_PROVINCIA","N_MUNICIPIO",
                  "NOMBRE","LATITUD_G","LONGITUD_G","TIPO_ESTACION",
                  "TIPO_AREA","años_activa"]].head(3).to_string(), flush=True)


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]
    parser = argparse.ArgumentParser(
        description="Consolida estaciones de calidad del aire de los 3 Excel MITECO"
    )
    parser.add_argument(
        "--meta-dir", default=DEFAULT_META_DIR,
        help=f"Directorio con los 3 Excel (default: {DEFAULT_META_DIR})"
    )
    parser.add_argument(
        "--out", default=DEFAULT_OUT,
        help=f"CSV de salida (default: {DEFAULT_OUT})"
    )
    args = parser.parse_args(argv)
    main(meta_dir=args.meta_dir, out_path=args.out)
