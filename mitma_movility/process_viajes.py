"""
process_viajes.py
=================
Procesa los tars de viajes MITMA y escribe directamente un CSV por municipio,
sin pasar por un CSV global intermedio.

Columnas de salida — una fila por date en cada {cod_muni_ine}.csv:

  Totales:
    trips_inbound           viajes con destino en el municipio
    trips_inbound_km
    trips_outbound          viajes con origen en el municipio
    trips_outbound_km
    trips_internal          viajes con origen Y destino en el municipio

  Entrantes por actividad_destino:
    trips_inbound_act_home
    trips_inbound_act_work_study
    trips_inbound_act_frequent
    trips_inbound_act_infrequent

  Salientes por actividad_origen:
    trips_outbound_act_home
    trips_outbound_act_work_study
    trips_outbound_act_frequent
    trips_outbound_act_infrequent

  Entrantes por renta del viajero:
    trips_inbound_income_low    (< 10)
    trips_inbound_income_mid    (10-15)
    trips_inbound_income_high   (> 15)

  Entrantes por edad del viajero:
    trips_inbound_age_0_25
    trips_inbound_age_25_45
    trips_inbound_age_45_65
    trips_inbound_age_65_100
    trips_inbound_age_na        (NA: viajeros sin dato de edad)

  Entrantes por residencia:
    trips_inbound_residents     viajero reside en la misma provincia que el destino
    trips_inbound_nonresidents  viajero reside en otra provincia

Estructura de salida:
  downloaded_data/viajes/               ← carpeta de los tars descargados
    cache/
      {tar_stem}.parquet                 ← caché de parquets mensuales
  data/trips/                           ← CSVs procesados, uno por municipio
    01001.csv
    01002.csv
    ...

Idempotencia:
  - Caché mensual en parquet. Si el parquet existe, se salta el tar.
  - Si no hay nuevos meses y data/trips/ ya tiene ficheros, termina.

Uso:
  python process_viajes.py /ruta/a/tars
  python process_viajes.py /ruta/a/tars --out-dir ./data/trips
  python process_viajes.py /ruta/a/tars --provincias 30 28
  python process_viajes.py /ruta/a/tars --no-borrar
  python process_viajes.py /ruta/a/tars --cache /ruta/cache
"""

import io
import sys
import gzip
import time
import tarfile
import tempfile
import argparse
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from column_names import VIAJES_RENAME

def _s(seconds: float) -> str:
    """Formatea segundos de forma legible."""
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds//60)}m{int(seconds%60):02d}s"


def _log(label: str, t0: float, extra: str = "") -> float:
    """Imprime el tiempo transcurrido desde t0 y devuelve el nuevo t0."""
    elapsed = time.perf_counter() - t0
    suffix = f"  {extra}" if extra else ""
    print(f"      ⏱  {label:<30} {_s(elapsed)}{suffix}", flush=True)
    return time.perf_counter()


# ── Mapeo de valores categóricos ─────────────────────────────────────────────

# actividad → English short name used in column suffix
ACTIVIDAD_MAP = {
    "casa":            "home",
    "trabajo_estudio": "work_study",
    "frecuente":       "frequent",
    "no_frecuente":    "infrequent",
}

# renta → English short name used in column suffix
RENTA_MAP = {
    "<10":   "low",
    "0-10":  "low",
    "10-15": "mid",
    ">15":   "high",
}

# edad → short name used in column suffix (kept as numeric range, language-neutral)
EDAD_MAP = {
    "0-25":   "0_25",
    "25-45":  "25_45",
    "45-65":  "45_65",
    "65-100": "65_100",
    "NA":     "na",
    "nan":    "na",
}

SEP = "|"

RELACION_CSV = Path(__file__).parent / "relacion_ine_zonificacionMitma.csv"

COL_FECHA    = ["fecha", "Fecha", "date"]
COL_ORIGEN   = ["origen", "Origen"]
COL_DESTINO  = ["destino", "Destino"]
COL_VIAJES   = ["viajes", "Viajes"]
COL_KM       = ["viajes_km", "Viajes_km"]
COL_ACT_ORI  = ["actividad_origen", "Actividad_origen"]
COL_ACT_DES  = ["actividad_destino", "Actividad_destino"]
COL_RENTA    = ["renta", "Renta"]
COL_EDAD     = ["edad", "Edad"]
COL_RESID    = ["residencia", "Residencia"]


def detectar_col(cols: list[str], candidatos: list[str]) -> str | None:
    for c in candidatos:
        if c in cols:
            return c
    return None


def normalizar_zona(zona: str) -> str:
    zona = str(zona).strip()
    if "_" in zona:
        prefix, suffix = zona.split("_", 1)
        return prefix.zfill(5) + "_" + suffix
    return zona.zfill(5)


def cargar_mapa_mitma_ine(csv_path: Path = RELACION_CSV) -> dict[str, str]:
    """
    Lee relacion_ine_zonificacionMitma.csv y construye un dict:
        municipio_mitma → municipio_ine

    Para zonas _AM que agrupan varios municipios INE, usa el municipio
    ancla (el prefijo numérico de la zona), ya que no hay correspondencia 1:1.
    """
    if not csv_path.exists():
        print(f"  ⚠️  No encontrado: {csv_path} — se usará str[:5] como fallback", flush=True)
        return {}

    t0 = time.perf_counter()
    rel = pd.read_csv(csv_path, sep="|", dtype=str)
    t0 = _log("read_csv relacion", t0, f"{len(rel):,} filas")
    pairs = rel[["municipio_mitma", "municipio_ine"]].drop_duplicates()
    mapping: dict[str, str] = {}
    for mitma, grp in pairs.groupby("municipio_mitma"):
        ines = set(grp["municipio_ine"].str.strip())
        mitma_norm = normalizar_zona(str(mitma).strip())
        if len(ines) == 1:
            mapping[mitma_norm] = next(iter(ines))
        else:
            # Zona agregada (_AM): asigna el municipio ancla (prefijo numérico)
            mapping[mitma_norm] = mitma_norm.split("_")[0].zfill(5)
    _log("construir mapa", t0, f"{len(mapping):,} zonas")
    print(f"  Mapa MITMA→INE cargado: {len(mapping):,} zonas", flush=True)
    return mapping


def zona_a_ine(zona: str, mapa: dict[str, str]) -> str:
    """Convierte una zona MITMA a su código INE de municipio (5 chars)."""
    zona_n = normalizar_zona(zona)
    if zona_n in mapa:
        return mapa[zona_n]
    # Fallback: primeros 5 chars numéricos
    return zona_n.split("_")[0].zfill(5)


def agregar_dia(fileobj, nombre: str,
                prov_filter: set[str] | None,
                mapa: dict[str, str],
                verbose: bool = True) -> pd.DataFrame | None:
    """
    Lee un CSV diario de viajes y devuelve una tabla agregada
    con una fila por (date, cod_muni_ine) y todas las columnas de desglose.

    Optimizaciones vs versión anterior:
    - usecols: salta 5 columnas innecesarias (periodo, distancia, estudio_*, sexo)
    - dtype específico: trips/viajes_km se leen como float, no str → elimina pd.to_numeric
    - skip str.strip(): MITMA no tiene espacios extraños en los datos
    - mapeo vectorizado: construye lookup de zonas únicas (~3K) en vez de apply fila a fila
    """
    t_dia = time.perf_counter()
    t0    = t_dia

    # Columnas que NO necesitamos (ahorran I/O y memoria)
    SKIP_COLS = {"periodo", "distancia",
                 "estudio_origen_posible", "estudio_destino_posible",
                 "sexo"}

    try:
        if verbose: print(f"      → read_csv...", flush=True)
        df = pd.read_csv(
            fileobj, sep=SEP,
            usecols=lambda c: c.strip() not in SKIP_COLS,
            dtype={                        # solo los categóricos como str
                "fecha":              str,
                "origen":             str,
                "destino":            str,
                "actividad_origen":   str,
                "actividad_destino":  str,
                "residencia":         str,
                "renta":              str,
                "edad":               str,
            },
            # viajes y viajes_km quedan como float64 automáticamente
            low_memory=False,
        )
    except Exception as e:
        if verbose: print(f"      ⚠️  Error leyendo {nombre}: {e}", flush=True)
        return None
    if verbose: t0 = _log("read_csv", t0, f"{len(df):,} filas, {len(df.columns)} cols")

    if df.empty:
        return None

    cols = list(df.columns)

    c_fecha   = detectar_col(cols, COL_FECHA)
    c_origen  = detectar_col(cols, COL_ORIGEN)
    c_destino = detectar_col(cols, COL_DESTINO)
    c_viajes  = detectar_col(cols, COL_VIAJES)
    c_km      = detectar_col(cols, COL_KM)
    c_act_ori = detectar_col(cols, COL_ACT_ORI)
    c_act_des = detectar_col(cols, COL_ACT_DES)
    c_renta   = detectar_col(cols, COL_RENTA)
    c_edad    = detectar_col(cols, COL_EDAD)
    c_resid   = detectar_col(cols, COL_RESID)

    if not all([c_fecha, c_origen, c_destino, c_viajes]):
        if verbose: print(f"      ⚠️  {nombre}: columnas esenciales no encontradas. Cols: {cols}", flush=True)
        return None

    # ── Normalizar columnas numéricas y fecha ────────────────────────────────
    # viajes y viajes_km ya son float64 — no hay to_numeric ni strip
    df["_viajes"] = df[c_viajes].fillna(0)
    df["_km"]     = df[c_km].fillna(0) if c_km else 0.0
    # fecha viene como str "20220101"
    df["_date"]   = pd.to_datetime(df[c_fecha], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["_date"])
    if df.empty:
        return None
    date_val = df["_date"].iloc[0]
    if verbose: t0 = _log("normalizar fecha+viajes", t0)

    # ── Mapeo zonas MITMA→INE (vectorizado) ─────────────────────────────────
    # En vez de apply fila a fila (9M llamadas), construimos un dict de zonas
    # únicas (~3K) y usamos .map() vectorizado
    all_zones = pd.unique(
        pd.concat([df[c_origen], df[c_destino]], ignore_index=True)
    )
    zone_lookup = {z: zona_a_ine(z, mapa) for z in all_zones}
    df["_orig"] = df[c_origen].map(zone_lookup)
    df["_dest"] = df[c_destino].map(zone_lookup)
    if verbose: t0 = _log("mapeo zonas MITMA→INE", t0,
              f"{len(all_zones):,} zonas únicas → {len(zone_lookup):,} entradas en lookup")

    # Filtro por provincia de destino
    if prov_filter is not None:
        df = df[df["_dest"].str[:2].isin(prov_filter)]
    if df.empty:
        return None

    # ── Entrantes (agrupados por destino) ────────────────────────────────────
    ent = df.groupby("_dest").agg(
        trips_inbound=("_viajes", "sum"),
        trips_inbound_km=("_km", "sum"),
    ).reset_index().rename(columns={"_dest": "cod_muni_ine"})
    if verbose: t0 = _log("groupby entrantes total", t0)

    # Actividad destino
    if c_act_des:
        df["_act_des"] = df[c_act_des].map(ACTIVIDAD_MAP).fillna("other")
        act_des = (
            df.groupby(["_dest", "_act_des"])["_viajes"].sum()
            .unstack(fill_value=0).reset_index()
            .rename(columns={"_dest": "cod_muni_ine"})
        )
        act_des.columns = (
            ["cod_muni_ine"] + [f"trips_inbound_act_{c}" for c in act_des.columns[1:]]
        )
        ent = ent.merge(act_des, on="cod_muni_ine", how="left")
        if verbose: t0 = _log("pivot actividad_destino", t0)

    # Renta
    if c_renta:
        df["_renta"] = df[c_renta].map(RENTA_MAP).fillna("other")
        renta_df = (
            df.groupby(["_dest", "_renta"])["_viajes"].sum()
            .unstack(fill_value=0).reset_index()
            .rename(columns={"_dest": "cod_muni_ine"})
        )
        renta_df.columns = (
            ["cod_muni_ine"] + [f"trips_inbound_income_{c}" for c in renta_df.columns[1:]]
        )
        ent = ent.merge(renta_df, on="cod_muni_ine", how="left")
        if verbose: t0 = _log("pivot renta", t0)

    # Edad
    if c_edad:
        df["_edad"] = df[c_edad].map(EDAD_MAP).fillna("na")
        edad_df = (
            df.groupby(["_dest", "_edad"])["_viajes"].sum()
            .unstack(fill_value=0).reset_index()
            .rename(columns={"_dest": "cod_muni_ine"})
        )
        edad_df.columns = (
            ["cod_muni_ine"] + [f"trips_inbound_age_{c}" for c in edad_df.columns[1:]]
        )
        ent = ent.merge(edad_df, on="cod_muni_ine", how="left")
        if verbose: t0 = _log("pivot edad", t0)

    # Residencia
    if c_resid:
        df["_cprov_dest"]  = df["_dest"].str[:2]
        df["_cprov_resid"] = df[c_resid].str.zfill(2).str[:2]
        df["_es_resid"]    = df["_cprov_resid"] == df["_cprov_dest"]
        resid_df = (
            df.groupby(["_dest", "_es_resid"])["_viajes"].sum()
            .unstack(fill_value=0).reset_index()
            .rename(columns={"_dest": "cod_muni_ine",
                             True:  "trips_inbound_residents",
                             False: "trips_inbound_nonresidents"})
        )
        for col in ["trips_inbound_residents", "trips_inbound_nonresidents"]:
            if col not in resid_df.columns:
                resid_df[col] = 0
        ent = ent.merge(
            resid_df[["cod_muni_ine", "trips_inbound_residents", "trips_inbound_nonresidents"]],
            on="cod_muni_ine", how="left"
        )
        if verbose: t0 = _log("pivot residencia", t0)

    # ── Salientes ─────────────────────────────────────────────────────────────
    df_sal = df if prov_filter is None else df[df["_orig"].str[:2].isin(prov_filter)]
    sal = pd.DataFrame(columns=["cod_muni_ine"])
    if not df_sal.empty:
        sal = df_sal.groupby("_orig").agg(
            trips_outbound=("_viajes", "sum"),
            trips_outbound_km=("_km", "sum"),
        ).reset_index().rename(columns={"_orig": "cod_muni_ine"})
        if c_act_ori:
            df_sal = df_sal.copy()
            df_sal["_act_ori"] = df_sal[c_act_ori].map(ACTIVIDAD_MAP).fillna("other")
            act_ori = (
                df_sal.groupby(["_orig", "_act_ori"])["_viajes"].sum()
                .unstack(fill_value=0).reset_index()
                .rename(columns={"_orig": "cod_muni_ine"})
            )
            act_ori.columns = (
                ["cod_muni_ine"] + [f"trips_outbound_act_{c}" for c in act_ori.columns[1:]]
            )
            sal = sal.merge(act_ori, on="cod_muni_ine", how="left")
    if verbose: t0 = _log("groupby salientes+actividad", t0)

    # ── Internos ──────────────────────────────────────────────────────────────
    internos = pd.DataFrame(columns=["cod_muni_ine"])
    df_int = df[df["_orig"] == df["_dest"]]
    if not df_int.empty:
        internos = (
            df_int.groupby("_dest")["_viajes"].sum().reset_index()
            .rename(columns={"_dest": "cod_muni_ine", "_viajes": "trips_internal"})
        )
    if verbose: t0 = _log("groupby internos", t0)

    # ── Join final ────────────────────────────────────────────────────────────
    result = ent
    if not sal.empty:
        result = result.merge(sal, on="cod_muni_ine", how="outer")
    if not internos.empty:
        result = result.merge(internos, on="cod_muni_ine", how="outer")

    result.insert(0, "date", date_val)
    result["cod_muni_ine"] = result["cod_muni_ine"].astype(str).str.zfill(5)

    for c in result.columns:
        if c not in ("date", "cod_muni_ine") and not c.endswith("_km"):
            result[c] = pd.to_numeric(result[c], errors="coerce").fillna(0).round().astype("Int64")
        elif c.endswith("_km"):
            result[c] = pd.to_numeric(result[c], errors="coerce").fillna(0).round(1)
    if verbose: t0 = _log("join+redondeo final", t0)

    total_dia = time.perf_counter() - t_dia
    if verbose: print(f"      ── TOTAL día: {_s(total_dia)}  ({len(result):,} munis)", flush=True)
    return result

from concurrent.futures import ProcessPoolExecutor, as_completed


def _worker_gz(gz_path_str: str, nombre: str,
               prov_filter: set[str] | None,
               mapa: dict[str, str]) -> tuple[str, object]:
    """
    Función worker ejecutada en proceso hijo.
    Lee un .csv.gz desde disco y devuelve el DataFrame agregado.
    Suprime el logging detallado de agregar_dia para evitar salida mezclada.
    """
    import gzip
    from pathlib import Path
    gz_path = Path(gz_path_str)
    with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
        df = agregar_dia(gz, nombre, prov_filter, mapa, verbose=False)
    return nombre, df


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
        # ── Rama paralela: extractall a temp dir → ProcessPoolExecutor ────────
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)

            # Paso 1: extraer todos los gz de una sola pasada secuencial del tar
            t0 = time.perf_counter()
            print(f"  → extrayendo {len(members)} ficheros a directorio temporal...", flush=True)
            tf.extractall(tmp_dir, members=members, filter="data")
            tf.close()
            t0 = _log("extractall al temp dir", t0)

            # Paso 2: procesar en paralelo desde el temp dir
            gz_infos = [(tmp_dir / m.name, Path(m.name).name) for m in members]

            t_par = time.perf_counter()
            completados = 0
            fallos      = 0
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _worker_gz, str(gz_path), nombre, prov_filter, mapa
                    ): (j + 1, nombre)
                    for j, (gz_path, nombre) in enumerate(gz_infos)
                }
                for fut in as_completed(futures):
                    j, nombre = futures[fut]
                    try:
                        nombre_res, df = fut.result()
                        completados += 1
                        status = f"✓  ({len(df):,} munis)" if df is not None and not df.empty else "⚠️  sin datos"
                        print(f"    [{j:>3}/{len(members)}] {nombre_res}  {status}", flush=True)
                        if df is not None and not df.empty:
                            frames.append(df)
                    except Exception as e:
                        fallos += 1
                        print(f"    [{j:>3}/{len(members)}] {nombre}  ❌ {e}", flush=True)
            _log(f"procesamiento paralelo ({completados}/{len(members)} días, {fallos} fallos)", t_par)

            if fallos > 0:
                print(f"  ❌ {fallos} días fallaron — NO se guarda caché y NO se borra el tar.", flush=True)
                print(f"     Reduce --workers o usa --workers 1 para procesar secuencialmente.", flush=True)
                return False
        # tmp_dir limpiado automáticamente al salir del with
    else:
        # ── Rama secuencial ────────────────────────────────────────────────────
        t_tar = time.perf_counter()
        for j, member in enumerate(members, 1):
            nombre = Path(member.name).name
            t_dia = time.perf_counter()
            print(f"    [{j:>3}/{len(members)}] {nombre}", flush=True)
            try:
                t0 = time.perf_counter()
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

    t0 = time.perf_counter()
    mes = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["date", "cod_muni_ine"])
        .reset_index(drop=True)
    )
    t0 = _log("concat+sort mes", t0, f"{len(mes):,} filas")

    for c in mes.columns:
        if c not in ("date", "cod_muni_ine") and not c.endswith("_km"):
            mes[c] = mes[c].fillna(0)

    mes.to_parquet(cache_path, index=False)
    _log("write parquet", t0)

    elapsed_tar = time.perf_counter() - (t_par if workers > 1 else t_tar)  # noqa
    print(f"  💾 {cache_path.name}  ({len(mes):,} filas, {len(mes.columns)} cols)",
          flush=True)

    if borrar:
        tar_path.unlink()
        print(f"  🗑  {tar_path.name} borrado", flush=True)
    return True


# ── Write per-municipality ────────────────────────────────────────────────────

def escribir_por_municipio(parquets: list[Path], out_dir: Path) -> int:
    """
    Lee los parquets mensuales en orden cronológico y escribe/sobreescribe
    un CSV por municipio en out_dir (sin columna cod_muni_ine).
    Alinea columnas entre meses para que todos los ficheros tengan las mismas.
    Devuelve el número de municipios escritos.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Primera pasada: descubrir la unión de todas las columnas de todos los meses.
    # Apply VIAJES_RENAME so old (Spanish) parquets yield the same col names
    # as newly-generated (English) parquets.
    all_cols: list[str] | None = None
    for pq in parquets:
        raw_cols = pd.read_parquet(pq, columns=None).columns.tolist()
        cols = [VIAJES_RENAME.get(c, c) for c in raw_cols]
        if all_cols is None:
            all_cols = cols
        else:
            for c in cols:
                if c not in all_cols:
                    all_cols.append(c)

    data_cols = [c for c in all_cols if c != "cod_muni_ine"]  # type: ignore[arg-type]

    # Segunda pasada: limpiar ficheros existentes y escribir
    for f in out_dir.glob("*.csv"):
        f.unlink()

    municipios_escritos: set[str] = set()

    for k, pq in enumerate(parquets, 1):
        t_pq = time.perf_counter()
        chunk = pd.read_parquet(pq).rename(columns=VIAJES_RENAME)

        for c in data_cols:
            if c not in chunk.columns:
                chunk[c] = 0
        chunk = chunk[["cod_muni_ine"] + data_cols]
        chunk = chunk.sort_values(["cod_muni_ine", "date"]).reset_index(drop=True)

        for muni, grupo in chunk.groupby("cod_muni_ine", observed=True):
            muni_str  = str(muni).zfill(5)
            muni_path = out_dir / f"{muni_str}.csv"
            header    = muni_str not in municipios_escritos
            grupo.drop(columns=["cod_muni_ine"]).to_csv(
                muni_path, mode="w" if header else "a", header=header, index=False
            )
            municipios_escritos.add(muni_str)

        print(f"  [{k:>3}/{len(parquets)}] {pq.name}  "
              f"({len(chunk):,} filas, {len(municipios_escritos):,} munis)  "
              f"{_s(time.perf_counter() - t_pq)}", flush=True)
        del chunk

    return len(municipios_escritos)


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]
    parser = argparse.ArgumentParser(
        description="Procesa viajes MITMA por municipio destino con desgloses categóricos"
    )
    parser.add_argument("directorio",   nargs="?",
                        default=str(Path(__file__).parent / "downloaded_data" / "viajes"),
                        help="Directorio con los .tar de viajes "
                             "(default: ./downloaded_data/viajes/)")
    parser.add_argument("--out-dir",    default=str(Path(__file__).parent / "data" / "trips"),
                        help="Directorio de salida con un CSV por municipio "
                             "(default: ./data/trips/)")
    parser.add_argument("--cache",      default=None,
                        help="Directorio de caché de parquets mensuales "
                             "(default: ./downloaded_data/viajes/cache/)")
    parser.add_argument("--provincias", nargs="+", type=int, default=None, metavar="CPRO")
    parser.add_argument("--no-borrar",  action="store_true")
    parser.add_argument(
        "--workers", type=int, default=1, metavar="N",
        help="Procesos paralelos para días dentro de cada tar (default: 1 = secuencial). "
             "Recomendado: núcleos físicos / 2 (ej: 4 en un i7 de 8 núcleos)"
    )
    args = parser.parse_args(argv)

    directorio  = Path(args.directorio).resolve()
    out_dir     = Path(args.out_dir)
    cache_dir   = Path(args.cache) if args.cache else Path(__file__).parent / "downloaded_data" / "viajes" / "cache"
    prov_filter = {f"{p:02d}" for p in args.provincias} if args.provincias else None
    borrar      = not args.no_borrar
    workers     = max(1, args.workers)

    if not directorio.exists():
        print(f"❌ No existe: {directorio}"); sys.exit(1)

    cache_dir.mkdir(parents=True, exist_ok=True)

    print("\n📖 Cargando mapa MITMA→INE...", flush=True)
    t0 = time.perf_counter()
    mapa = cargar_mapa_mitma_ine()
    _log("carga mapa total", t0)

    tars = sorted(directorio.rglob("*Viajes*.tar"))
    if not tars:
        tars = sorted(directorio.rglob("*.tar"))

    if tars:
        print(f"\nDirectorio:   {directorio}")
        print(f"Archivos tar: {len(tars)}")
        print(f"Caché:        {cache_dir}")
        if prov_filter:
            print(f"Filtro:       provincias {sorted(prov_filter)}")
        print(f"Salida:       {out_dir}/  |  Borrar: {'sí' if borrar else 'no'}  |  Workers: {workers}")
        print("=" * 60, flush=True)

    nuevos = 0
    t_total = time.perf_counter()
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
        print(f"❌ No hay .tar ni parquets en {cache_dir}"); sys.exit(1)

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
