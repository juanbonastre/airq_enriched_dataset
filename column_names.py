"""
column_names.py
===============
Central Spanish → English column-name translation dictionaries for the entire
airq_esp data pipeline.

Every script that writes a CSV or parquet should import the relevant dict from
here and call ``df.rename(columns=DICT)`` (or equivalent) before saving.

Time-index convention
---------------------
All output files use ``date`` as the index / time-column name, regardless of
whether the data are hourly or daily.  The ``datetime`` index used in earlier
versions of the airq hourly CSVs is also mapped here for clarity.
"""

# ── AirQ station inventory (airq_stations.csv) ────────────────────────────────
# Source: MITECO Excel files (ANNO, MES, DIA, COD_LOCAL, PROVINCIA, …)
AIRQ_INV_RENAME: dict[str, str] = {
    "COD_LOCAL":   "station_id",
    "PROVINCIA":   "province_code",
    "MUNICIPIO":   "municipality_code",
    "ESTACION":    "station_number",
    "NOMBRE":      "name",
    "N_PROVINCIA": "province_name",
    "N_MUNICIPIO": "municipality_name",
    "LATITUD_G":   "lat",
    "LONGITUD_G":  "lon",
    "TIPO_AREA":   "area_type",
    "FECHA_INI":   "start_date",
    "FECHA_FIN":   "end_date",
}

# ── AirQ station time-series index ───────────────────────────────────────────
# Old name was "datetime"; new standard is "date".
AIRQ_INDEX_RENAME: dict[str, str] = {
    "datetime": "date",
}

# ── AEMET station inventory (aemet_stations.csv) ──────────────────────────────
AEMET_INV_RENAME: dict[str, str] = {
    "nombre":   "name",
    "provincia": "province",
    "altitud":  "altitude",
    "latitud":  "lat_dms",   # original DMS string kept separately from numeric lat
    "longitud": "lon_dms",
}

# ── AEMET meteorological variables (station CSVs) ────────────────────────────
AEMET_METEO_RENAME: dict[str, str] = {
    "fecha":    "date",       # time index
    "tmed":     "temp_mean",
    "tmin":     "temp_min",
    "tmax":     "temp_max",
    "prec":     "precip",
    "velmedia": "wind_speed",
    "racha":    "wind_gust",
    "hrMedia":  "humidity_mean",
    "hrMin":    "humidity_min",
    "hrMax":    "humidity_max",
}

# ── AEMET station-pairs (aemet_station_pairs.csv) ────────────────────────────
STATION_PAIRS_RENAME: dict[str, str] = {
    "airq_provincia":  "airq_province",
    "airq_municipio":  "airq_municipality",
    "airq_nombre":     "airq_name",
    "aemet_nombre":    "aemet_name",
    "aemet_provincia": "aemet_province",
    "aemet_altitud":   "aemet_altitude",
    "distancia_km":    "distance_km",
    "metodo":          "method",
}

# ── Festivos (holidays_spain.csv) ───────────────────────────────────────────
FESTIVOS_RENAME: dict[str, str] = {
    "fecha":       "date",
    "año":         "year",
    "nombre":      "name",
    "ambito":      "scope",
    "ccaa_codigo": "ccaa_code",
    "ccaa_nombre": "ccaa_name",
    "es_nacional": "is_national",
    # codauto is kept as-is (INE administrative code used by build_dataset.py)
}

# ── MITMA pernoctaciones ──────────────────────────────────────────────────────
PERNOC_RENAME: dict[str, str] = {
    "pernoc_total":            "stays_total",
    "pernoc_visitantes":       "stays_visitors",
    "pernoc_residentes":       "stays_residents",
    "pernoc_ratio_visitantes": "stays_visitor_ratio",
}

# ── MITMA personas ────────────────────────────────────────────────────────────
PERSONAS_RENAME: dict[str, str] = {
    "pers_edad_0_25":   "pop_age_0_25",
    "pers_edad_25_45":  "pop_age_25_45",
    "pers_edad_45_65":  "pop_age_45_65",
    "pers_edad_65_100": "pop_age_65_100",
    "pers_viajes_0":    "pop_trips_0",
    "pers_viajes_1":    "pop_trips_1",
    "pers_viajes_2":    "pop_trips_2",
    "pers_viajes_2plus": "pop_trips_2plus",
    "pers_ratio_moviles": "pop_mobile_ratio",
}

# ── MITMA viajes ──────────────────────────────────────────────────────────────
VIAJES_RENAME: dict[str, str] = {
    "viajes_entrantes":               "trips_inbound",
    "viajes_km_entrantes":            "trips_inbound_km",
    "viajes_ent_act_casa":            "trips_inbound_act_home",
    "viajes_ent_act_trabajo_estudio": "trips_inbound_act_work_study",
    "viajes_ent_act_frecuente":       "trips_inbound_act_frequent",
    "viajes_ent_act_no_frecuente":    "trips_inbound_act_infrequent",
    "viajes_ent_renta_alta":          "trips_inbound_income_high",
    "viajes_ent_renta_baja":          "trips_inbound_income_low",
    "viajes_ent_renta_media":         "trips_inbound_income_mid",
    "viajes_ent_edad_0_25":           "trips_inbound_age_0_25",
    "viajes_ent_edad_25_45":          "trips_inbound_age_25_45",
    "viajes_ent_edad_45_65":          "trips_inbound_age_45_65",
    "viajes_ent_edad_65_100":         "trips_inbound_age_65_100",
    "viajes_ent_edad_na":             "trips_inbound_age_na",
    "viajes_ent_residentes":          "trips_inbound_residents",
    "viajes_ent_externos":            "trips_inbound_nonresidents",
    "viajes_salientes":               "trips_outbound",
    "viajes_km_salientes":            "trips_outbound_km",
    "viajes_sal_act_casa":            "trips_outbound_act_home",
    "viajes_sal_act_trabajo_estudio": "trips_outbound_act_work_study",
    "viajes_sal_act_frecuente":       "trips_outbound_act_frequent",
    "viajes_sal_act_no_frecuente":    "trips_outbound_act_infrequent",
    "viajes_internos":                "trips_internal",
}

# ── Merged-dataset extra columns ──────────────────────────────────────────────
MERGED_EXTRA_RENAME: dict[str, str] = {
    "fiesta_nacional": "national_holiday",
    "fiesta_ccaa":     "regional_holiday",
    "tipo_area":       "area_type",
}

# ── Convenience: full flat mapping used for documentation / validation ─────────
ALL_RENAMES: dict[str, str] = {
    **AIRQ_INV_RENAME,
    **AIRQ_INDEX_RENAME,
    **AEMET_INV_RENAME,
    **AEMET_METEO_RENAME,
    **STATION_PAIRS_RENAME,
    **FESTIVOS_RENAME,
    **PERNOC_RENAME,
    **PERSONAS_RENAME,
    **VIAJES_RENAME,
    **MERGED_EXTRA_RENAME,
}
