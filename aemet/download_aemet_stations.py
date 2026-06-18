"""
download_aemet_stations.py
==========================
Descarga climatologías diarias de AEMET para TODAS las estaciones del
inventario (o un subconjunto filtrado), guardando un CSV limpio por estación.

Estructura de salida:
  downloaded_data/
    aemet_stations.csv          ← inventario completo de estaciones
    stations/
      {idema}.csv               ← datos diarios brutos de cada estación

Columnas de cada {idema}.csv (solo las útiles para el pipeline de ML):
  fecha, tmed, tmin, tmax, prec, velmedia, racha, hrMedia, hrMin, hrMax

Columnas que se descartan (no son features del modelo):
  indicativo, nombre, provincia, altitud, horatmin, horatmax, dir,
  horaracha, horaHrMax, horaHrMin, presMax, horaPresMax, presMin,
  horaPresMin, sol, (tambien se descarta wind direction) ...

Idempotencia: si {idema}.csv ya existe, se omite esa estación.

Uso:
  python download_aemet_stations.py                        # todas las estaciones
  python download_aemet_stations.py --provincias MURCIA MADRID  # por nombre
  python download_aemet_stations.py --años 2022 2023       # rango de años
  python download_aemet_stations.py --años 2024 2024       # un solo año
"""

import sys
import time
import math
import argparse
from pathlib import Path
from datetime import date, timedelta

import requests
import pandas as pd
import numpy as np
from dateutil.relativedelta import relativedelta

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from column_names import AEMET_INV_RENAME

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
import os as _os
_api_key = _os.environ.get("AEMET_API_KEY", "")
if not _api_key:
    raise EnvironmentError(
        "AEMET_API_KEY environment variable is not set. "
        "Obtain a free key at https://opendata.aemet.es/centrodedescargas/inicio "
        "and export it before running this script:\n"
        "  export AEMET_API_KEY=<your_key>"
    )
API_KEY      = _api_key
BASE_URL     = "https://opendata.aemet.es/opendata"
FECHA_INICIO = "2022-01-01"
FECHA_FIN    = "2024-12-31"
OUT_DIR      = Path(__file__).resolve().parent / "downloaded_data"

# Columns kept in each station CSV — only the features used by the ML pipeline.
# Everything else (timing columns, pressure, solar radiation, metadata) is dropped.
COLS_KEEP = [
    "tmed", "tmin", "tmax", "prec",
    "velmedia", "racha",
    "hrMedia", "hrMin", "hrMax",
]


# ─────────────────────────────────────────────────────────────────────────────
# Cliente AEMET
# ─────────────────────────────────────────────────────────────────────────────

class AEMETClient:
    MIN_DELAY = 60.0 / 50

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers["Accept"] = "application/json"
        self._t_last = 0.0

    def _wait(self):
        gap = self.MIN_DELAY - (time.time() - self._t_last)
        if gap > 0:
            time.sleep(gap)
        self._t_last = time.time()

    def get(self, url: str) -> requests.Response:
        for attempt in range(4):
            self._wait()
            try:
                r = self.session.get(url, params={"api_key": self.api_key}, timeout=30)
                if r.status_code == 429:
                    wait = 60 * (attempt + 1)
                    print(f"    ⏳ Rate limit → esperando {wait}s", flush=True)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r
            except requests.RequestException as e:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))

    def fetch(self, endpoint: str):
        r1 = self.get(f"{BASE_URL}{endpoint}")
        meta = r1.json()
        estado = meta.get("estado")
        if estado == 404:
            return None
        if estado not in (200, None):
            print(f"    ⚠️  AEMET estado {estado}: {meta.get('descripcion','')}", flush=True)
            return None
        data_url = meta.get("datos")
        if not data_url:
            return None
        # Segunda llamada con reintentos — los 500 de AEMET son puntuales
        for attempt in range(4):
            self._wait()
            try:
                r2 = self.session.get(data_url, timeout=60)
                if r2.status_code == 500:
                    wait = 15 * (attempt + 1)
                    print(f"    ⚠️  500 Server Error en datos → reintento {attempt+1}/4 en {wait}s", flush=True)
                    time.sleep(wait)
                    continue
                r2.raise_for_status()
                try:
                    return r2.json()
                except Exception:
                    return None
            except requests.RequestException as e:
                if attempt == 3:
                    print(f"    ❌ Error tras 4 intentos: {e}", flush=True)
                    return None
                time.sleep(10 * (attempt + 1))
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_dms(coord: str) -> float:
    h = coord[-1]; d = coord[:-1]
    val = int(d[:-4]) + int(d[-4:-2]) / 60 + int(d[-2:]) / 3600
    return -val if h in ("S", "O", "W") else val


def to_float(v) -> float:
    if v is None:
        return np.nan
    s = str(v).strip()
    if s.lower() in ("", "nan", "none", "-"):
        return np.nan
    if s.lower() == "ip":
        return 0.0
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return np.nan


def windows_6m(fecha_ini: str, fecha_fin: str):
    """Genera ventanas de máximo 6 meses (límite de la API AEMET)."""
    cursor = date.fromisoformat(fecha_ini)
    end    = date.fromisoformat(fecha_fin)
    while cursor <= end:
        next_c = cursor + relativedelta(months=6) - timedelta(days=1)
        yield cursor.isoformat(), min(next_c, end).isoformat()
        cursor = min(next_c, end) + timedelta(days=1)


# ─────────────────────────────────────────────────────────────────────────────
# Paso 1 — Inventario de estaciones AEMET
# ─────────────────────────────────────────────────────────────────────────────

def get_inventory(client: AEMETClient, out_dir: Path) -> pd.DataFrame:
    cache = out_dir / "aemet_stations.csv"
    if cache.exists():
        print(f"📂 Inventario cacheado: {cache}", flush=True)
        return pd.read_csv(cache)

    print("🌐 Descargando inventario de estaciones AEMET...", flush=True)
    raw = client.fetch("/api/valores/climatologicos/inventarioestaciones/todasestaciones")
    if not raw:
        raise RuntimeError("No se pudo obtener el inventario AEMET.")

    records = []
    for s in raw:
        try:
            records.append({
                "idema":     s["indicativo"],
                "nombre":    s["nombre"],
                "provincia": s.get("provincia", ""),
                "altitud":   float(s.get("altitud") or 0),
                "lat":       parse_dms(s["latitud"]),
                "lon":       parse_dms(s["longitud"]),
                "latitud":   s["latitud"],    # formato DMS original
                "longitud":  s["longitud"],   # formato DMS original
            })
        except Exception:
            continue

    inv = pd.DataFrame(records)
    inv = inv.rename(columns=AEMET_INV_RENAME)
    inv.to_csv(cache, index=False)
    print(f"  ✅ {len(inv)} estaciones → {cache}", flush=True)
    return inv


# ─────────────────────────────────────────────────────────────────────────────
# Paso 2 — Descarga de datos de una estación
# ─────────────────────────────────────────────────────────────────────────────

def download_station(client: AEMETClient, idema: str,
                     fecha_ini: str, fecha_fin: str,
                     out_dir: Path) -> bool:
    """
    Descarga datos diarios de una estación AEMET para el rango indicado.
    Guarda el resultado en out_dir/stations/{idema}.csv

    Retorna True si hay datos, False si no.
    """
    out_path = out_dir / "stations" / f"{idema}.csv"
    if out_path.exists():
        print(f"    ↩  ya descargado", flush=True)
        return True

    all_records = []
    for v_ini, v_fin in windows_6m(fecha_ini, fecha_fin):
        endpoint = (
            f"/api/valores/climatologicos/diarios/datos"
            f"/fechaini/{v_ini}T00:00:00UTC"
            f"/fechafin/{v_fin}T23:59:59UTC"
            f"/estacion/{idema}"
        )
        try:
            raw = client.fetch(endpoint)
        except Exception as e:
            print(f"    ⚠️  Error en ventana {v_ini}→{v_fin}: {e} — ventana omitida", flush=True)
            raw = None
        if raw and isinstance(raw, list):
            all_records.extend(raw)
        n = len(raw) if raw and isinstance(raw, list) else 0
        print(f"    [{v_ini} → {v_fin}] {n} días", flush=True)

    if not all_records:
        print(f"    ✗  sin datos", flush=True)
        return False

    df = pd.DataFrame(all_records)
    df["fecha"] = pd.to_datetime(df["fecha"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["fecha"]).drop_duplicates("fecha").set_index("fecha").sort_index()

    # Convert numeric columns and keep only the ML-relevant ones
    for col in COLS_KEEP:
        if col in df.columns:
            df[col] = df[col].apply(to_float)

    cols_present = [c for c in COLS_KEEP if c in df.columns]
    df = df[cols_present]

    idx = pd.date_range(fecha_ini, fecha_fin, freq="D", name="fecha")
    df  = df.reindex(idx)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)
    n = df.notna().any(axis=1).sum()
    print(f"    ✓  {n}/{len(df)} días con datos → {out_path.name}", flush=True)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(fecha_ini: str, fecha_fin: str, provincias: list[str] | None, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}", flush=True)
    print(f"  AEMET Station Downloader", flush=True)
    print(f"  Rango: {fecha_ini} → {fecha_fin}", flush=True)
    if provincias:
        print(f"  Provincias: {provincias}", flush=True)
    print(f"  Salida: {out_dir}", flush=True)
    print(f"{'='*60}\n", flush=True)

    client = AEMETClient(API_KEY)

    # 1. Inventario
    inv = get_inventory(client, out_dir)

    # 2. Filtrar por provincia si se especifica
    if provincias:
        provincias_upper = [p.upper() for p in provincias]
        inv = inv[inv["province"].str.upper().isin(provincias_upper)]
        print(f"  Estaciones filtradas por provincia: {len(inv)}", flush=True)

    print(f"\n📡 Estaciones a descargar: {len(inv)}\n", flush=True)

    # 3. Descargar
    ok = fallo = 0
    for i, (_, row) in enumerate(inv.iterrows(), 1):
        idema  = row["idema"]
        nombre = row["name"]
        print(f"[{i:>4}/{len(inv)}] {idema}  —  {nombre}  ({row['province']})", flush=True)
        if download_station(client, idema, fecha_ini, fecha_fin, out_dir):
            ok += 1
        else:
            fallo += 1

    print(f"\n{'='*60}", flush=True)
    print(f"  ✅  Descarga completada", flush=True)
    print(f"      Con datos:  {ok}", flush=True)
    print(f"      Sin datos:  {fallo}", flush=True)
    print(f"      Directorio: {out_dir}/stations/", flush=True)
    print(f"{'='*60}\n", flush=True)


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]

    parser = argparse.ArgumentParser(
        description="Descarga datos diarios AEMET por estación"
    )
    parser.add_argument(
        "--años", nargs="+", type=int, default=None, metavar="AÑO",
        help="Rango de años. 1 valor = ese año. 2 valores = rango. Ej: --años 2022 2024"
    )
    parser.add_argument(
        "--provincias", nargs="*", default=None,
        help="Filtrar por nombre de provincia AEMET, ej: --provincias MURCIA MADRID"
    )
    parser.add_argument(
        "--out-dir", default=str(OUT_DIR),
        help=f"Directorio de salida (default: {OUT_DIR})"
    )
    args = parser.parse_args(argv)

    if args.años is None:
        fecha_ini, fecha_fin = FECHA_INICIO, FECHA_FIN
    elif len(args.años) == 1:
        fecha_ini = f"{args.años[0]}-01-01"
        fecha_fin = f"{args.años[0]}-12-31"
    else:
        a, b = sorted(args.años[:2])
        fecha_ini, fecha_fin = f"{a}-01-01", f"{b}-12-31"

    main(
        fecha_ini  = fecha_ini,
        fecha_fin  = fecha_fin,
        provincias = args.provincias,
        out_dir    = Path(args.out_dir),
    )
