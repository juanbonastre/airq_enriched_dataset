"""
generar_festivos.py
===================
Genera un CSV con todos los festivos oficiales de España para un rango de años,
usando la librería `holidays`.

Cobertura:
  - Festivos nacionales (aplican a toda España)
  - Festivos de cada CCAA (19 comunidades autónomas + Ceuta + Melilla)

La librería NO tiene granularidad provincial — el nivel más fino disponible es CCAA.

Columnas del CSV:
  fecha         YYYY-MM-DD
  año           entero
  nombre        nombre del festivo en español
  ambito        "nacional" o "ccaa"
  ccaa_codigo   código de la CCAA (ej: "AN") — vacío si es nacional
  ccaa_nombre   nombre completo (ej: "Andalucía") — vacío si es nacional
  es_nacional   True si es festivo nacional, False si es exclusivo de la CCAA

Uso:
  python generar_festivos.py
  python generar_festivos.py --años 2022 2023 2024
  python generar_festivos.py --años 2022 2024 --out holidays_spain.csv
"""

import sys
import argparse
from pathlib import Path

import pandas as pd
import holidays

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from column_names import FESTIVOS_RENAME


# Mapeo código CCAA → nombre completo
CCAAS = {
    "AN": "Andalucía",
    "AR": "Aragón",
    "AS": "Principado de Asturias",
    "CB": "Cantabria",
    "CE": "Ceuta",
    "CL": "Castilla y León",
    "CM": "Castilla-La Mancha",
    "CN": "Canarias",
    "CT": "Cataluña",
    "EX": "Extremadura",
    "GA": "Galicia",
    "IB": "Illes Balears",
    "MC": "Región de Murcia",
    "MD": "Comunidad de Madrid",
    "ML": "Melilla",
    "NC": "Comunidad Foral de Navarra",
    "PV": "País Vasco",
    "RI": "La Rioja",
    "VC": "Comunitat Valenciana",
}

# Mapeo código CCAA → codauto INE (2 chars, zero-padded)
CCAA_CODAUTO = {
    "AN": "01", "AR": "02", "AS": "03", "IB": "04", "CN": "05",
    "CB": "06", "CL": "07", "CM": "08", "CT": "09", "VC": "10",
    "EX": "11", "GA": "12", "MD": "13", "MC": "14", "NC": "15",
    "PV": "16", "RI": "17", "CE": "18", "ML": "19",
}

# Mapeo código CCAA → códigos de provincia INE (2 chars, zero-padded)
CCAA_PROVINCIAS = {
    "AN": ["04", "11", "14", "18", "21", "23", "29", "41"],  # Almería, Cádiz, Córdoba, Granada, Huelva, Jaén, Málaga, Sevilla
    "AR": ["22", "44", "50"],                                  # Huesca, Teruel, Zaragoza
    "AS": ["33"],                                              # Asturias
    "CB": ["39"],                                              # Cantabria
    "CE": ["51"],                                              # Ceuta
    "CL": ["05", "09", "24", "34", "37", "40", "42", "47", "49"],  # Ávila, Burgos, León, Palencia, Salamanca, Segovia, Soria, Valladolid, Zamora
    "CM": ["02", "13", "16", "19", "45"],                     # Albacete, Ciudad Real, Cuenca, Guadalajara, Toledo
    "CN": ["35", "38"],                                        # Las Palmas, Santa Cruz de Tenerife
    "CT": ["08", "17", "25", "43"],                            # Barcelona, Girona, Lleida, Tarragona
    "EX": ["06", "10"],                                        # Badajoz, Cáceres
    "GA": ["15", "27", "32", "36"],                            # A Coruña, Lugo, Ourense, Pontevedra
    "IB": ["07"],                                              # Illes Balears
    "MC": ["30"],                                              # Murcia
    "MD": ["28"],                                              # Madrid
    "ML": ["52"],                                              # Melilla
    "NC": ["31"],                                              # Navarra
    "PV": ["01", "20", "48"],                                  # Álava, Gipuzkoa, Vizcaya
    "RI": ["26"],                                              # La Rioja
    "VC": ["03", "12", "46"],                                  # Alicante, Castellón, Valencia
}


def generar_festivos(años: list[int]) -> pd.DataFrame:
    filas = []

    for año in años:
        print(f"  Procesando {año}...", flush=True)

        # ── Festivos nacionales ───────────────────────────────────────────────
        nacionales = holidays.ES(years=año)
        festivos_nacionales = {str(fecha): nombre for fecha, nombre in nacionales.items()}

        for fecha_str, nombre in sorted(festivos_nacionales.items()):
            filas.append({
                "fecha":       fecha_str,
                "año":         año,
                "nombre":      nombre,
                "ambito":      "nacional",
                "ccaa_codigo": "",
                "ccaa_nombre": "",
                "codauto":     "",
                "es_nacional": True,
            })

        # ── Festivos por CCAA ─────────────────────────────────────────────────
        for codigo, nombre_ccaa in CCAAS.items():
            festivos_ccaa = holidays.ES(subdiv=codigo, years=año)
            codauto       = CCAA_CODAUTO.get(codigo, "")

            for fecha, nombre_festivo in sorted(festivos_ccaa.items()):
                fecha_str = str(fecha)
                es_nacional = fecha_str in festivos_nacionales
                if not es_nacional:
                    filas.append({
                        "fecha":       fecha_str,
                        "año":         año,
                        "nombre":      nombre_festivo,
                        "ambito":      "ccaa",
                        "ccaa_codigo": codigo,
                        "ccaa_nombre": nombre_ccaa,
                        "codauto":     codauto,
                        "es_nacional": False,
                    })

        n_nac  = len(festivos_nacionales)
        n_ccaa = sum(1 for f in filas if f["año"] == año and not f["es_nacional"])
        print(f"    {n_nac} nacionales + {n_ccaa} exclusivos de CCAA", flush=True)

    df = pd.DataFrame(filas)
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values(["fecha", "ccaa_codigo"]).reset_index(drop=True)
    df = df.rename(columns=FESTIVOS_RENAME)
    return df


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--f=")]
    parser = argparse.ArgumentParser(
        description="Genera CSV de festivos oficiales de España (nacional + CCAA)"
    )
    parser.add_argument(
        "--años", nargs="+", type=int, default=[2022, 2023, 2024],
        help="Años a incluir (default: 2022 2023 2024)"
    )
    parser.add_argument(
        "--out", default="holidays_spain.csv",
        help="Ruta del CSV de salida (default: holidays_spain.csv)"
    )
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    print(f"\nGenerando festivos para {args.años}...", flush=True)

    df = generar_festivos(args.años)
    df.to_csv(out_path, index=False, date_format="%Y-%m-%d")

    # Resumen
    print(f"\n{'='*50}")
    print(f"  ✅ {out_path}  ({len(df):,} filas)")
    print(f"  Años:      {args.años}")
    print(f"  Nacionales: {df['is_national'].sum():,} entradas")
    print(f"  CCAA:       {(~df['is_national']).sum():,} entradas")
    print(f"\n  Festivos exclusivos por CCAA:")
    por_ccaa = (
        df[~df["is_national"]]
        .groupby(["ccaa_code", "ccaa_name"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
    )
    for _, row in por_ccaa.iterrows():
        print(f"    {row['ccaa_code']}  {row['ccaa_name']:<35} {row['n']:>3}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
