"""
match_stations.py
=================
Construye un CSV de pares estacion_airq ↔ estacion_aemet.

Estrategia por orden de prioridad:
  1. Estación AEMET más cercana dentro del umbral de distancia (--umbral, default 50 km)
  2. Si no hay ninguna en el umbral → estación AEMET más cercana en la misma provincia
  3. Si tampoco coincide la provincia → estación AEMET más cercana sin restricción

La columna 'metodo' indica cuál de las tres estrategias se usó.

Uso:
    python match_stations.py
    python match_stations.py --airq airq_stations.csv --aemet aemet_stations.csv
    python match_stations.py --umbral 75 --output pares.csv

Argumentos:
    --airq      CSV de estaciones de calidad del aire (default: airq_stations.csv)
    --aemet     CSV de estaciones AEMET              (default: aemet_stations.csv)
    --umbral    Distancia máxima en km para match directo (default: 50)
    --output    CSV de salida                        (default: aemet_station_pairs.csv)
"""

import argparse
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from column_names import STATION_PAIRS_RENAME


# ─────────────────────────────────────────────────────────────────────────────
# Geometría
# ─────────────────────────────────────────────────────────────────────────────

def haversine_km(lat1, lon1, lat2, lon2):
    """Distancia en km entre dos puntos (o arrays) usando la fórmula de Haversine."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


# ─────────────────────────────────────────────────────────────────────────────
# Normalización de texto para comparar provincias
# ─────────────────────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """Minúsculas, sin tildes, sin espacios extra."""
    if not isinstance(text, str):
        return ""
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_ = nfkd.encode("ascii", "ignore").decode("ascii")
    return ascii_.lower().strip()


# ─────────────────────────────────────────────────────────────────────────────
# Match
# ─────────────────────────────────────────────────────────────────────────────

def match(airq: pd.DataFrame, aemet: pd.DataFrame, umbral_km: float) -> pd.DataFrame:
    # Arrays de coordenadas AEMET para cálculo vectorizado
    aemet_lats = aemet["lat"].values
    aemet_lons = aemet["lon"].values
    # Support both old ("provincia") and new ("province") column name
    prov_col = "province" if "province" in aemet.columns else "provincia"
    aemet_provs = aemet[prov_col].map(normalize).values

    records = []

    for _, airq_row in airq.iterrows():
        # Support both old and new airq_stations column names
        cod  = airq_row.get("station_id", airq_row.get("COD_LOCAL"))
        lat  = airq_row.get("lat", airq_row.get("LATITUD_G"))
        lon  = airq_row.get("lon", airq_row.get("LONGITUD_G"))
        prov = normalize(
            airq_row.get("province_name",
            airq_row.get("N_PROVINCIA",
            airq_row.get("province_code",
            airq_row.get("PROVINCIA", ""))))
        )

        # Distancias a todas las estaciones AEMET
        dists = haversine_km(lat, lon, aemet_lats, aemet_lons)
        idx_nearest = int(np.argmin(dists))

        # ── Estrategia 1: más cercana dentro del umbral ──────────────────────
        within = dists <= umbral_km
        if within.any():
            idx = int(np.argmin(np.where(within, dists, np.inf)))
            metodo = "distancia"

        # ── Estrategia 2: más cercana en la misma provincia ──────────────────
        else:
            same_prov = aemet_provs == prov
            if same_prov.any():
                idx = int(np.argmin(np.where(same_prov, dists, np.inf)))
                metodo = "provincia"

            # ── Estrategia 3: más cercana sin restricción ─────────────────────
            else:
                idx = idx_nearest
                metodo = "fallback_absoluto"

        aemet_row = aemet.iloc[idx]
        records.append({
            # AirQ station
            "cod_local":        cod,
            "airq_lat":         lat,
            "airq_lon":         lon,
            "airq_province":    airq_row.get("province_name", airq_row.get("N_PROVINCIA",
                                airq_row.get("province_code", airq_row.get("PROVINCIA", "")))),
            "airq_municipality": airq_row.get("municipality_name", airq_row.get("N_MUNICIPIO",
                                 airq_row.get("municipality_code", airq_row.get("MUNICIPIO", "")))),
            "airq_name":        airq_row.get("name", airq_row.get("NOMBRE", "")),
            # AEMET station assigned
            "idema":            aemet_row["idema"],
            "aemet_name":       aemet_row.get("name", aemet_row.get("nombre", "")),
            "aemet_province":   aemet_row.get("province", aemet_row.get("provincia", "")),
            "aemet_lat":        aemet_row["lat"],
            "aemet_lon":        aemet_row["lon"],
            "aemet_altitude":   aemet_row.get("altitude", aemet_row.get("altitud", "")),
            # Match quality
            "distance_km":      round(float(dists[idx]), 2),
            "method":           metodo,
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Empareja estaciones de calidad del aire con estaciones AEMET."
    )
    parser.add_argument("--airq",      type=Path, default=HERE / "airq_stations.csv")
    parser.add_argument("--aemet",     type=Path, default=HERE / "aemet_stations.csv")
    parser.add_argument("--airq-dir",  type=Path,
                        default=HERE / ".." / "airq" / "data" / "stations",
                        help="Directorio con los ficheros de datos AirQ (.csv por COD_LOCAL). "
                             "Solo se usan estaciones cuyo fichero existe aquí.")
    parser.add_argument("--aemet-dir", type=Path,
                        default=HERE / ".." / "aemet" / "data" / "stations",
                        help="Directorio con los ficheros de datos AEMET (.csv por idema). "
                             "Solo se usan estaciones cuyo fichero existe aquí.")
    parser.add_argument("--umbral",    type=float, default=50.0,
                        help="Umbral de distancia en km para match directo (default: 50)")
    parser.add_argument("--output",    type=Path, default=HERE / "aemet_station_pairs.csv")
    args = parser.parse_args()

    for p in (args.airq, args.aemet):
        if not p.is_file():
            print(f"❌  No existe el archivo: {p}", file=sys.stderr)
            sys.exit(1)

    print(f"📄  Estaciones airq:  {args.airq}")
    print(f"📄  Estaciones AEMET: {args.aemet}")
    print(f"📏  Umbral:           {args.umbral} km")
    print(f"💾  Salida:           {args.output}\n")

    airq  = pd.read_csv(args.airq)
    aemet = pd.read_csv(args.aemet)

    # Sanidad mínima — accept both old (Spanish) and new (English) column names
    lat_col_airq = "lat" if "lat" in airq.columns else "LATITUD_G"
    lon_col_airq = "lon" if "lon" in airq.columns else "LONGITUD_G"
    for col in (lat_col_airq, lon_col_airq):
        if col not in airq.columns:
            print(f"❌  Columna '{col}' no encontrada en {args.airq}", file=sys.stderr)
            sys.exit(1)
    prov_col_aemet = "province" if "province" in aemet.columns else "provincia"
    for col in ("lat", "lon", "idema", prov_col_aemet):
        if col not in aemet.columns:
            print(f"❌  Columna '{col}' no encontrada en {args.aemet}", file=sys.stderr)
            sys.exit(1)

    airq  = airq.dropna(subset=[lat_col_airq, lon_col_airq])
    aemet = aemet.dropna(subset=["lat", "lon"]).reset_index(drop=True)

    # ── Filter AirQ stations that have no actual data file ────────────────────
    airq_dir = args.airq_dir.resolve()
    id_col = "station_id" if "station_id" in airq.columns else "COD_LOCAL"
    if airq_dir.exists():
        before = len(airq)
        has_file = airq[id_col].astype(str).apply(
            lambda cod: (airq_dir / f"{cod}.csv").exists()
        )
        airq = airq[has_file].reset_index(drop=True)
        dropped = before - len(airq)
        print(f"  Estaciones AirQ  con fichero: {len(airq):>4} "
              f"(descartadas {dropped:>3} sin datos en {airq_dir})")
    else:
        print(f"  ⚠️  Directorio AirQ no encontrado: {airq_dir}")
        print(f"      Usa --airq-dir para especificarlo. Se usarán todas las estaciones.")

    # ── Filter AEMET stations that have no actual data file ───────────────────
    aemet_dir = args.aemet_dir.resolve()
    if aemet_dir.exists():
        before = len(aemet)
        has_file = aemet["idema"].astype(str).apply(
            lambda idema: (aemet_dir / f"{idema}.csv").exists()
        )
        aemet = aemet[has_file].reset_index(drop=True)
        dropped = before - len(aemet)
        print(f"  Estaciones AEMET con fichero: {len(aemet):>4} "
              f"(descartadas {dropped:>3} sin datos en {aemet_dir})")
    else:
        print(f"  ⚠️  Directorio AEMET no encontrado: {aemet_dir}")
        print(f"      Usa --aemet-dir para especificarlo. Se usarán todas las estaciones.")

    print(f"\n  Estaciones AirQ  válidas: {len(airq)}")
    print(f"  Estaciones AEMET válidas: {len(aemet)}\n")

    pairs = match(airq, aemet, args.umbral)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output, index=False)

    # Resumen
    resumen = pairs["method"].value_counts()
    print(f"{'='*50}")
    print(f"  Pares generados: {len(pairs)}")
    for metodo, n in resumen.items():
        print(f"    {metodo:<22} {n:>4} estaciones")
    print(f"  Distancia media: {pairs['distance_km'].mean():.1f} km")
    print(f"  Distancia máx:   {pairs['distance_km'].max():.1f} km")
    print(f"  Archivo creado:  {args.output}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
