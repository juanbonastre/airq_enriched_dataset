"""
process_pernoctaciones.py
=========================
Procesa los archivos de pernoctaciones MITMA (.tar con .csv.gz dentro)
y escribe directamente un CSV por municipio, sin pasar por un CSV global.

Columnas de salida — una fila por date en cada {cod_muni_ine}.csv:
  date
  stays_total          personas que pernoctaron en el municipio
  stays_visitors       de fuera del municipio
  stays_residents      del propio municipio
  stays_visitor_ratio  visitantes / total (0-1)

Estructura de salida:
  downloaded_data/pernoctaciones/         ← carpeta de los tars descargados
    cache/
      {tar_stem}.parquet                 ← caché de parquets mensuales
  data/overnight_stays/                   ← CSVs procesados, uno por municipio
    01001.csv
    01002.csv
    ...

Idempotencia:
  - Caché mensual en parquet. Si el parquet existe, salta el tar.
  - Si no hay nuevos meses y data/overnight_stays/ ya tiene ficheros, termina.

Uso:
  python process_pernoctaciones.py /ruta/a/tars
  python process_pernoctaciones.py /ruta/a/tars --out-dir ./data/overnight_stays
  python process_pernoctaciones.py /ruta/a/tars --provincias 30 28
  python process_pernoctaciones.py /ruta/a/tars --no-borrar
  python process_pernoctaciones.py /ruta/a/tars --workers 4
"""

import sys
import gzip
import time
import tarfile
import tempfile
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from column_names import PERNOC_RENAME

RELACION_CSV = Path(__file__).parent / "relacion_ine_zonificacionMitma.csv"

COL_FECHA    = ["fecha", "Fecha", "date"]
COL_AREA     = ["zona_pernoctacion", "area_pernoctacion", "Area_pernoctacion", "overnight_stay_area"]
COL_PERSONAS = ["personas", "Personas", "people"]
COL_RESID    = ["zona_residencia", "residencia", "Residencia", "residence_area"]


# ── Helpers de timing ─────────────────────────────────────────────────────────

def _s(seconds: float) -> str:
    if seconds < 1:    return f"{seconds*1000:.0f}ms"
    if seconds < 60:   return f"{seconds:.1f}s"
    return f"{int(seconds//60)}m{int(seconds%60):02d}s"

def _log(label: str, t0: float, extra: str = "") -> float:
    elapsed = time.perf_counter() - t0
    suffix  = f"  {extra}" if extra else ""
    print(f"      ⏱  {label:<32} {_s(elapsed)}{suffix}", flush=True)
    return time.perf_counter()


# ── Mapa MITMA → INE ──────────────────────────────────────────────────────────

def normalizar_zona(zona: str) -> str:
    zona = str(zona).strip()
    if "_" in zona:
        prefix, suffix = zona.split("_", 1)
        return prefix.zfill(5) + "_" + suffix
    return zona.zfill(5)

def zona_a_ine(zona: str, mapa: dict[str, str]) -> str:
    zona_n = normalizar_zona(zona)
    if zona_n in mapa:
        return mapa[zona_n]
    return zona_n.split("_")[0].zfill(5)

def cargar_mapa_mitma_ine(csv_path: Path = RELACION_CSV) -> dict[str, str]:
    if not csv_path.exists():
        print(f"  ⚠️  No encontrado: {csv_path} — se usará str[:5] como fallback", flush=True)
        return {}
    t0  = time.perf_counter()
    rel = pd.read_csv(csv_path, sep="|", dtype=str)
    t0  = _log("read_csv relacion", t0, f"{len(rel):,} filas")
    pairs = rel[["municipio_mitma", "municipio_ine"]].drop_duplicates()
    mapping: dict[str, str] = {}
    for mitma, grp in pairs.groupby("municipio_mitma"):
        ines      = set(grp["municipio_ine"].str.strip())
        mitma_n   = normalizar_zona(str(mitma).strip())
        mapping[mitma_n] = next(iter(ines)) if len(ines) == 1 else mitma_n.split("_")[0].zfill(5)
    _log("construir mapa", t0, f"{len(mapping):,} zonas")
    return mapping


# ── Detectar columna ──────────────────────────────────────────────────────────

def detectar_col(cols: list[str], candidatos: list[str]) -> str | None:
    for c in candidatos:
        if c in cols:
            return c
    return None


# ── Procesar un día ───────────────────────────────────────────────────────────

def agregar_dia(fileobj, nombre: str,
                prov_filter: set[str] | None,
                mapa: dict[str, str],
                verbose: bool = True) -> pd.DataFrame | None:
    t_dia = t0 = time.perf_counter()

    try:
        if verbose: print(f"      → read_csv...", flush=True)
        df = pd.read_csv(
            fileobj, sep="|",
            dtype={"fecha": str, "zona_pernoctacion": str, "zona_residencia": str,
                   "area_pernoctacion": str, "residencia": str,
                   "Fecha": str, "Area_pernoctacion": str, "Residencia": str},
            low_memory=False,
        )
    except Exception as e:
        print(f"      ⚠️  Error leyendo {nombre}: {e}", flush=True)
        return None

    if df.empty:
        return None

    cols = list(df.columns)
    c_fecha    = detectar_col(cols, COL_FECHA)
    c_area     = detectar_col(cols, COL_AREA)
    c_personas = detectar_col(cols, COL_PERSONAS)
    c_resid    = detectar_col(cols, COL_RESID)

    if not all([c_fecha, c_area, c_personas, c_resid]):
        print(f"      ⚠️  {nombre}: columnas no encontradas. Cols: {cols}", flush=True)
        return None

    if verbose: t0 = _log("read_csv", t0, f"{len(df):,} filas")

    # Normalizar numérico y fecha
    df["_personas"] = pd.to_numeric(df[c_personas], errors="coerce").fillna(0)
    df["_date"]     = pd.to_datetime(df[c_fecha], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["_date"])
    if df.empty:
        return None
    date_val = df["_date"].iloc[0]
    if verbose: t0 = _log("normalizar fecha+personas", t0)

    # Mapeo vectorizado de zonas únicas
    all_zones   = pd.unique(pd.concat([df[c_area], df[c_resid]], ignore_index=True))
    zone_lookup = {z: zona_a_ine(z, mapa) for z in all_zones}
    df["_cod"]   = df[c_area].map(zone_lookup)
    df["_resid_cod"] = df[c_resid].map(zone_lookup)
    if verbose: t0 = _log("mapeo zonas MITMA→INE", t0,
                           f"{len(all_zones):,} zonas únicas")

    # Filtro por provincia
    if prov_filter is not None:
        df = df[df["_cod"].str[:2].isin(prov_filter)]
    if df.empty:
        return None

    # Total por municipio (suma zonas _AM → mismo cod_muni_ine)
    total = (
        df.groupby(["_date", "_cod"])["_personas"]
        .sum().reset_index()
        .rename(columns={"_personas": "pernoc_total"})
    )

    # Residentes: zona_residencia con mismo cod_muni_ine que zona_pernoctacion
    residentes = (
        df[df["_resid_cod"] == df["_cod"]]
        .groupby(["_date", "_cod"])["_personas"]
        .sum().reset_index()
        .rename(columns={"_personas": "pernoc_residentes"})
    )
    if verbose: t0 = _log("groupby total+residentes", t0)

    result = total.merge(residentes, on=["_date", "_cod"], how="left")
    result["pernoc_residentes"] = result["pernoc_residentes"].fillna(0)
    result["pernoc_visitantes"] = result["pernoc_total"] - result["pernoc_residentes"]
    result["pernoc_ratio_visitantes"] = (
        result["pernoc_visitantes"] / result["pernoc_total"].replace(0, pd.NA)
    ).round(4)

    result = result.rename(columns={"_date": "date", "_cod": "cod_muni_ine"})
    for c in ["pernoc_total", "pernoc_visitantes", "pernoc_residentes"]:
        result[c] = result[c].round().astype("Int64")

    result.insert(0, "date", result.pop("date"))
    result["cod_muni_ine"] = result["cod_muni_ine"].astype(str).str.zfill(5)

    # Translate Spanish column names to English
    result = result.rename(columns=PERNOC_RENAME)

    if verbose: t0 = _log("merge+ratio final", t0)

    total_s = time.perf_counter() - t_dia
    if verbose: print(f"      ── TOTAL día: {_s(total_s)}  ({len(result):,} munis)", flush=True)

    return result[["date", "cod_muni_ine",
                   "stays_total", "stays_visitors",
                   "stays_residents", "stays_visitor_ratio"]]


# ── Worker para procesamiento paralelo ───────────────────────────────────────

def _worker_gz(gz_path_str: str, nombre: str,
               prov_filter: set[str] | None,
               mapa: dict[str, str]) -> tuple[str, object]:
    import gzip
    from pathlib import Path
    with gzip.open(Path(gz_path_str), "rt", encoding="utf-8") as gz:
        df = agregar_dia(gz, nombre, prov_filter, mapa, verbose=False)
    return nombre, df


# ── Procesar un tar ───────────────────────────────────────────────────────────

def procesar_tar(tar_path: Path, cache_path: Path,
                 prov_filter: set[str] | None, borrar: bool,
                 mapa: dict[str, str], workers: int = 1) -> bool:
    try:
        tf = tarfile.open(tar_path)
    except Exception as e:
        print(f"  ❌ No se pudo abrir: {e}", flush=True)
        return False

    members = sorted(
        [m for m in tf.getmembers() if m.name.endswith(".csv.gz") and m.isfile()],
        key=lambda m: m.name
    )
    print(f"  {len(members)} ficheros diarios"
          + (f"  — {workers} workers en paralelo" if workers > 1 else ""),
          flush=True)

    frames = []

    if workers > 1:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            t0 = time.perf_counter()
            print(f"  → extrayendo {len(members)} ficheros a directorio temporal...", flush=True)
            tf.extractall(tmp_dir, members=members, filter="data")
            tf.close()
            t0 = _log("extractall al temp dir", t0)

            gz_infos = [(tmp_dir / m.name, Path(m.name).name) for m in members]

            t_par = time.perf_counter()
            completados = 0
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(_worker_gz, str(gz), nombre, prov_filter, mapa): (j + 1, nombre)
                    for j, (gz, nombre) in enumerate(gz_infos)
                }
                for fut in as_completed(futures):
                    j, nombre = futures[fut]
                    try:
                        _, df = fut.result()
                        completados += 1
                        status = f"✓  ({len(df):,} munis)" if df is not None and not df.empty else "⚠️  sin datos"
                        print(f"    [{j:>3}/{len(members)}] {nombre}  {status}", flush=True)
                        if df is not None and not df.empty:
                            frames.append(df)
                    except Exception as e:
                        print(f"    [{j:>3}/{len(members)}] {nombre}  ❌ {e}", flush=True)
            _log(f"procesamiento paralelo ({completados}/{len(members)} días)", t_par)
    else:
        t_tar = time.perf_counter()
        for j, member in enumerate(members, 1):
            nombre = Path(member.name).name
            print(f"    [{j:>3}/{len(members)}] {nombre}", flush=True)
            try:
                t0  = time.perf_counter()
                raw = tf.extractfile(member)
                if raw is None:
                    print(f"      ⚠️  No se pudo leer {nombre}", flush=True)
                    continue
                _log("extractfile del tar", t0)
                print(f"      → descomprimiendo y parseando CSV...", flush=True)
                with gzip.open(raw, "rt", encoding="utf-8") as gz:
                    df = agregar_dia(gz, nombre, prov_filter, mapa, verbose=True)
            except Exception as e:
                print(f"      ⚠️  Error: {e}", flush=True)
                continue
            if df is not None and not df.empty:
                frames.append(df)
        tf.close()

    if not frames:
        print("  ⚠️  Sin datos", flush=True)
        return False

    t0  = time.perf_counter()
    mes = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["cod_muni_ine", "date"])
        .reset_index(drop=True)
    )
    t0  = _log("concat+sort mes", t0, f"{len(mes):,} filas")
    mes.to_parquet(cache_path, index=False)
    _log("write parquet", t0)
    print(f"  💾 {cache_path.name}  ({len(mes):,} filas)", flush=True)

    if borrar:
        tar_path.unlink()
        print(f"  🗑  {tar_path.name} borrado", flush=True)
    return True


# ── Write per-municipality ────────────────────────────────────────────────────

def escribir_por_municipio(parquets: list[Path], out_dir: Path) -> int:
    """
    Lee los parquets mensuales en orden cronológico y escribe/sobreescribe
    un CSV por municipio en out_dir (sin columna cod_muni_ine).
    Devuelve el número de municipios escritos.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Primera pasada: limpiar ficheros existentes para evitar duplicados
    for f in out_dir.glob("*.csv"):
        f.unlink()

    municipios_escritos: set[str] = set()
    filas_total = 0

    for k, pq in enumerate(parquets, 1):
        t_pq = time.perf_counter()
        chunk = (
            pd.read_parquet(pq)
            .rename(columns=PERNOC_RENAME)   # no-op on already-renamed parquets
            .sort_values(["cod_muni_ine", "date"])
            .reset_index(drop=True)
        )

        for muni, grupo in chunk.groupby("cod_muni_ine", observed=True):
            muni_str  = str(muni).zfill(5)
            muni_path = out_dir / f"{muni_str}.csv"
            header    = muni_str not in municipios_escritos
            grupo.drop(columns=["cod_muni_ine"]).to_csv(
                muni_path, mode="w" if header else "a", header=header, index=False
            )
            municipios_escritos.add(muni_str)

        filas_total += len(chunk)
        print(f"  [{k:>3}/{len(parquets)}] {pq.name}  "
              f"({len(chunk):,} filas, {len(municipios_escritos):,} munis)  "
              f"{_s(time.perf_counter() - t_pq)}", flush=True)
        del chunk

    return len(municipios_escritos)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]
    parser = argparse.ArgumentParser(description="Procesa pernoctaciones MITMA con caché e idempotencia")
    parser.add_argument("directorio",   nargs="?",
                        default=str(Path(__file__).parent / "downloaded_data" / "pernoctaciones"),
                        help="Directorio con los .tar de pernoctaciones "
                             "(default: ./downloaded_data/pernoctaciones/)")
    parser.add_argument("--out-dir",    default=str(Path(__file__).parent / "data" / "overnight_stays"),
                        help="Directorio de salida con un CSV por municipio "
                             "(default: ./data/overnight_stays/)")
    parser.add_argument("--cache",      default=None,
                        help="Directorio de caché de parquets mensuales "
                             "(default: ./downloaded_data/pernoctaciones/cache/)")
    parser.add_argument("--provincias", nargs="+", type=int, default=None, metavar="CPRO")
    parser.add_argument("--no-borrar",  action="store_true")
    parser.add_argument("--workers",    type=int, default=1, metavar="N",
                        help="Procesos paralelos por tar (default: 1). "
                             "Cada worker usa ~200MB RAM adicional.")
    args = parser.parse_args(argv)

    directorio  = Path(args.directorio).resolve()
    out_dir     = Path(args.out_dir)
    cache_dir   = Path(args.cache) if args.cache else Path(__file__).parent / "downloaded_data" / "pernoctaciones" / "cache"
    prov_filter = {f"{p:02d}" for p in args.provincias} if args.provincias else None
    borrar      = not args.no_borrar
    workers     = max(1, args.workers)

    if not directorio.exists():
        print(f"❌ No existe: {directorio}"); sys.exit(1)

    print("\n📖 Cargando mapa MITMA→INE...", flush=True)
    t0   = time.perf_counter()
    mapa = cargar_mapa_mitma_ine()
    _log("carga mapa total", t0)

    cache_dir.mkdir(parents=True, exist_ok=True)

    tars = sorted(directorio.rglob("*Pernoctaciones*.tar"))
    if not tars:
        tars = sorted(directorio.rglob("*.tar"))

    print(f"\nDirectorio:   {directorio}")
    print(f"Archivos tar: {len(tars)}")
    print(f"Caché:        {cache_dir}")
    if prov_filter:
        print(f"Filtro:       provincias {sorted(prov_filter)}")
    print(f"Salida:       {out_dir}/  |  Borrar: {'sí' if borrar else 'no'}  |  Workers: {workers}")
    print("=" * 60, flush=True)

    t_total = time.perf_counter()
    nuevos  = 0
    for i, tar_path in enumerate(tars, 1):
        cache_path = cache_dir / (tar_path.stem + ".parquet")
        if cache_path.exists():
            print(f"\n[{i:>3}/{len(tars)}] {tar_path.name}  ↩ cacheado", flush=True)
            continue
        print(f"\n[{i:>3}/{len(tars)}] {tar_path.name}", flush=True)
        t_tar = time.perf_counter()
        if procesar_tar(tar_path, cache_path, prov_filter, borrar, mapa, workers):
            nuevos += 1
            print(f"  → tar completo en {_s(time.perf_counter() - t_tar)}", flush=True)

    parquets = sorted(cache_dir.glob("*.parquet"))
    if not parquets:
        print("❌ No hay datos en caché."); sys.exit(1)

    if nuevos == 0 and any(out_dir.glob("*.csv")):
        print(f"\nℹ️  Sin nuevos meses. Ficheros al día en {out_dir}/"); sys.exit(0)

    print(f"\n📊 Escribiendo por municipio desde {len(parquets)} meses...", flush=True)
    t_split = time.perf_counter()
    n_munis = escribir_por_municipio(parquets, out_dir)

    print(f"\n{'='*60}")
    print(f"  ✅ {n_munis:,} ficheros en {out_dir}/")
    print(f"  Tiempo split:  {_s(time.perf_counter() - t_split)}")
    print(f"  Tiempo total:  {_s(time.perf_counter() - t_total)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
