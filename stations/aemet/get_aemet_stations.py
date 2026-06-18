"""
get_aemet_stations.py
=====================
Descarga el inventario completo de estaciones climatológicas de AEMET
y lo guarda en un CSV.

Endpoint usado:
  GET /api/valores/climatologicos/inventarioestaciones/todasestaciones

La API de AEMET funciona en dos pasos:
  1ª llamada → { "datos": "<url>", "metadatos": "<url>", "estado": 200 }
  2ª llamada → JSON real con la lista de estaciones

Uso:
  python get_aemet_stations.py

Salida:
  aemet_stations.csv   ← todas las estaciones con todos sus campos
"""

import time
import json
import requests
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
API_KEY  = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJqYm9uYXN0cmVAdWNhbS5lZHUiLCJqdGkiOiJkNDlmY2Y3MC01ODNjLTQ3ZTUtOWNmMC0xM2Y4ZTE1ODlmZTkiLCJpc3MiOiJBRU1FVCIsImlhdCI6MTcwNjAyNTEzNiwidXNlcklkIjoiZDQ5ZmNmNzAtNTgzYy00N2U1LTljZjAtMTNmOGUxNTg5ZmU5Iiwicm9sZSI6IiJ9.c7pkWvHlqpyBKqUIXL9io05HTO4GpTA2pV7-_2BTgz8"
BASE_URL = "https://opendata.aemet.es/opendata"
OUT_CSV  = "aemet_stations.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_dms(coord: str) -> float:
    """
    Convierte coordenada AEMET en grados decimales.
    Formato: 'GGMMSSN' / 'GGMMSSO' / 'GGMMSSE' / 'GGMMSSS'
    Ejemplo: '394924N' → 39.8233...
    """
    hemis  = coord[-1]
    digits = coord[:-1]
    deg    = int(digits[:-4])
    mins   = int(digits[-4:-2])
    secs   = int(digits[-2:])
    val    = deg + mins / 60 + secs / 3600
    return -val if hemis in ("S", "O", "W") else val


def aemet_fetch(endpoint: str, api_key: str, session: requests.Session):
    """
    Doble llamada AEMET:
      1ª → { "datos": url2, "estado": 200 }
      2ª → datos reales en JSON
    """
    # Primera llamada
    print(f"  → GET {endpoint}", flush=True)
    r1 = session.get(
        f"{BASE_URL}{endpoint}",
        params={"api_key": api_key},
        timeout=30,
    )
    r1.raise_for_status()
    meta = r1.json()

    print(f"  ← estado={meta.get('estado')}  desc={meta.get('descripcion','')!r}", flush=True)

    estado = meta.get("estado")
    if estado == 429:
        raise RuntimeError("Rate limit alcanzado (429). Espera un minuto y reintenta.")
    if estado == 401:
        raise RuntimeError("API Key no válida (401). Revisa tu clave.")
    if estado == 404:
        raise RuntimeError(f"Sin datos (404): {meta.get('descripcion','')}")
    if estado not in (200, None):
        raise RuntimeError(f"Error inesperado {estado}: {meta}")

    data_url = meta.get("datos")
    if not data_url:
        raise RuntimeError(f"La respuesta no contiene URL de datos: {meta}")

    # Segunda llamada (la URL de datos no lleva api_key)
    print(f"  → GET datos desde URL secundaria...", flush=True)
    time.sleep(1.5)   # respetar rate limit entre las dos llamadas
    r2 = session.get(data_url, timeout=60)
    r2.raise_for_status()
    return r2.json()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60, flush=True)
    print("  AEMET — Inventario de estaciones climatológicas", flush=True)
    print("=" * 60, flush=True)

    session = requests.Session()
    session.headers["Accept"] = "application/json"

    # ── 1. Llamada al API ────────────────────────────────────────────────────
    print("\n[1/3] Llamando al API...", flush=True)
    raw = aemet_fetch(
        "/api/valores/climatologicos/inventarioestaciones/todasestaciones",
        API_KEY,
        session,
    )

    print(f"\n[2/3] Respuesta recibida: {len(raw)} estaciones", flush=True)

    # ── 2. Mostrar ejemplo de una estación (raw) ─────────────────────────────
    print("\n--- Ejemplo de 1 estación (campos raw del API) ---", flush=True)
    print(json.dumps(raw[0], indent=2, ensure_ascii=False), flush=True)
    print(f"\nCampos disponibles: {list(raw[0].keys())}", flush=True)

    # ── 3. Construir DataFrame ───────────────────────────────────────────────
    print("\n[3/3] Construyendo CSV...", flush=True)
    records = []
    for s in raw:
        try:
            record = dict(s)   # conservar TODOS los campos originales

            # Añadir lat/lon en grados decimales (además del formato DMS original)
            if "latitud" in s:
                record["lat"] = parse_dms(s["latitud"])
            if "longitud" in s:
                record["lon"] = parse_dms(s["longitud"])

            records.append(record)
        except Exception as e:
            print(f"  ⚠️  Error procesando estación {s.get('indicativo','?')}: {e}", flush=True)

    df = pd.DataFrame(records)

    # ── 4. Guardar CSV ───────────────────────────────────────────────────────
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"\n✅ Guardado: {OUT_CSV}", flush=True)
    print(f"   Estaciones: {len(df)}", flush=True)
    print(f"   Columnas:   {list(df.columns)}", flush=True)
    print(f"\n--- Primeras 5 filas ---", flush=True)
    print(df.head().to_string(), flush=True)


if __name__ == "__main__":
    main()
