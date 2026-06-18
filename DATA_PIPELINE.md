# Data Pipeline — `airq_esp/data/`

This document describes the full data acquisition and processing pipeline that produces the per-station merged datasets consumed by the experiment pipeline (`exp/`). The pipeline involves four independent data sources — air quality measurements, meteorological observations, human mobility indicators, and public holiday calendars — which are acquired, processed, and spatially joined before being concatenated into a single per-station file for model training.

> **Column naming convention:** All output CSV and Parquet files use **English column names**. The translation from the original Spanish API/source names is defined centrally in `column_names.py`. The time index column is standardised to `date` in all generated files.

---

## Overview

```
MITECO (CSV bulk download)
  └─ airq/process_airq_stations.py
       └─ airq/data/stations/{station_id}.csv          [hourly, 2022–2024]
                │
                └─ airq/transform_to_daily.py          [optional daily aggregation]
                         └─ airq/data_daily/stations/{station_id}.csv  [daily, 2022–2024]

AEMET Open Data API (programmatic download)
  ├─ aemet/download_aemet_stations.py   ← raw Spanish column names kept on disk
  ├─ aemet/process_aemet.py             ← renames to English, writes clean files
  └─ aemet/data/stations/{idema}.csv                   [daily, 2022–2024]

aemet_station_pairs/aemet_match_stations.py
  └─ aemet_station_pairs/aemet_station_pairs.csv  [AirQ ↔ AEMET pairs]

MITMA Mobility (manual bulk download, .tar files)
  ├─ mitma_movility/process_pernoctaciones.py
  ├─ mitma_movility/process_personas.py
  ├─ mitma_movility/process_viajes.py
  └─ mitma_movility/data/{pernoctaciones,personas,viajes}/{muni_ine}.csv  [daily]

holidays/generar_festivos.py
  └─ holidays/holidays_spain.csv                       [national + regional holidays]

column_names.py                                         [central Spanish→English mapping]

                    ▼
            build_dataset.py
           /                  \
          ▼                    ▼ (--daily-airq)
stations_merged/            stations_merged_daily/
{station_id}.parquet        {station_id}.parquet
[hourly, all sources]       [daily, all sources]
```

---

## 0. Column Name Translation — `column_names.py`

All Spanish→English rename dictionaries are defined in a single module, `column_names.py`, located at the root of the `data/` directory. Each processing script imports the relevant sub-dictionary from this module and applies it before writing output files. This ensures a single source of truth for all name mappings.

Key dictionaries exported:

| Dictionary | Maps |
|------------|------|
| `AIRQ_INV_RENAME` | AirQ station inventory columns |
| `AEMET_METEO_RENAME` | AEMET meteorological measurement columns + `fecha→date` |
| `AEMET_INV_RENAME` | AEMET station inventory columns |
| `STATION_PAIRS_RENAME` | AirQ↔AEMET pair table columns |
| `FESTIVOS_RENAME` | Holiday calendar columns |
| `PERNOC_RENAME` | Overnight stays columns (`pernoc_*→stays_*`) |
| `PERSONAS_RENAME` | Daily population columns (`pers_*→pop_*`) |
| `VIAJES_RENAME` | Trip flow columns (`viajes_*→trips_*`) |
| `MERGED_EXTRA_RENAME` | Final dataset metadata columns |
| `ALL_RENAMES` | Union of all the above (for documentation/validation) |

---

## 1. Air Quality Data (MITECO)

### Source

Air quality measurements are provided by the **Spanish Ministry for Ecological Transition and the Demographic Challenge (MITECO)** through its national air quality network (*Red Nacional de Vigilancia y Previsión de la Contaminación Atmosférica*, RVVCCA). Data are distributed as annual bulk CSV files, one per pollutant per year, covering all monitoring stations in Spain.

The data are **downloaded manually** from the MITECO open data portal. Files follow the naming convention `{CONTAMINANTE}_HH_{AÑO}.csv` and are placed in `airq/downloaded_data/{AÑO}/`. The study period covers 2022, 2023, and 2024.

Station metadata (coordinates, municipality codes, station type) is provided through separate Excel files per year (`Metainformacion{AÑO}.xlsx`), also downloaded manually from the same portal.

### Processing — `airq/process_airq_stations.py`

**Step 1 — Station inventory.** The script reads the three annual Excel files and deduplicates by `station_id` (unique station identifier, source field `COD_LOCAL`), keeping the most recent year's metadata. Each station is identified by three numeric codes: `province_code` (PROVINCIA), `municipality_code` (MUNICIPIO), and `station_number` (ESTACION). The result is saved to `airq/data/airq_stations.csv`.

**Station inventory columns (`airq_stations.csv`):**

| Column | Description |
|--------|-------------|
| `station_id` | Unique numeric station identifier |
| `province_code` | 2-digit province code |
| `municipality_code` | 3-digit municipality code |
| `station_number` | Local station number within municipality |
| `name` | Station name |
| `province_name` | Province name |
| `municipality_name` | Municipality name |
| `lat` | Latitude (decimal degrees) |
| `lon` | Longitude (decimal degrees) |
| `area_type` | Station area classification (e.g. URBANA, SUBURBANA, RURAL) |
| `start_date` | Date the station became operational |
| `end_date` | Date the station closed (NaT if still active) |

**Step 2 — Per-pollutant extraction.** For each pollutant and year, the corresponding CSV is loaded. Each row in the source file represents one station-day and contains 24 hourly columns (`H01`–`H24`). The script:
- Filters rows to the target station using the three-part code (`province_code` + `municipality_code` + `station_number`).
- Parses the date from the ANNO/MES/DIA columns.
- Reshapes the wide hourly format to a long time series indexed by `date`.
- If multiple sensor rows exist for the same station-day (duplicate sensors), their readings are averaged.

**Step 3 — Station assembly.** For each station all eight pollutant series are concatenated column-wise. The resulting DataFrame is reindexed to a continuous hourly DatetimeIndex (gaps filled with NaN). The output is written to `airq/data/stations/{station_id}.csv`.

**Pollutants extracted:**

| Column | Substance | Units |
|--------|-----------|-------|
| `NO2` | Nitrogen dioxide | µg/m³ |
| `NOx` | Nitrogen oxides | µg/m³ |
| `PM10` | Particulate matter (≤10 µm) | µg/m³ |
| `PM25` | Particulate matter (≤2.5 µm) | µg/m³ |
| `O3` | Ozone | µg/m³ |
| `CO` | Carbon monoxide | mg/m³ |
| `SO2` | Sulfur dioxide | µg/m³ |
| `C6H6` | Benzene | µg/m³ |

**Coverage note:** PM25, CO, C6H6, and partially NOx have low sensor coverage (present in fewer than 50% of stations) and are excluded at the experiment preprocessing stage. They are retained in the raw station files to preserve the original data.

---

## 1b. Air Quality Daily Aggregation (optional) — `airq/transform_to_daily.py`

This optional step converts the hourly per-station CSVs produced by `process_airq_stations.py` into daily aggregates, following the same statistical summary format used by AEMET (mean, minimum, maximum per variable). The resulting daily files are required when running `build_dataset.py --daily-airq` (see Section 6).

### Motivation

The meteorological and mobility features that enrich the air quality dataset are natively at daily resolution. Aligning the air quality data to the same resolution eliminates the temporal granularity mismatch that arises when daily context features are combined with an hourly target, and allows the model to operate on a uniform daily grid where all feature blocks carry information at the same timescale.

### Processing — `airq/transform_to_daily.py`

For each station CSV in `airq/data/stations/`, the script:

**Step 1 — Load and group.** The hourly CSV is read (index column: `date`) and its datetime index is truncated to calendar date, forming the grouping key.

**Step 2 — Coverage check.** For each (date, pollutant) pair, the number of valid (non-NaN) hourly readings is counted. If this count falls below the `--min-hours` threshold (default: **18 hours**, the 75% coverage rule used by EU air quality directives for valid daily aggregates), all three daily statistics for that pollutant on that day are set to NaN. Days with sufficient coverage are aggregated normally.

**Step 3 — Aggregation.** For each pollutant column present in the source, three output columns are computed: the arithmetic mean (`{pollutant}_mean`), the daily minimum (`{pollutant}_min`), and the daily maximum (`{pollutant}_max`) of the valid hourly readings.

**Step 4 — Continuity and output.** The daily index is reindexed to a continuous date range (calendar gaps filled with NaN). The result is written to `airq/data_daily/stations/{station_id}.csv` with `date` as the index column.

The script is **idempotent**: existing output files are skipped unless `--force` is passed.

**Output columns (for each pollutant present in the source):**

| Column pattern | Description |
|----------------|-------------|
| `{pollutant}_mean` | Arithmetic mean of valid hourly readings |
| `{pollutant}_min` | Minimum hourly reading of the day |
| `{pollutant}_max` | Maximum hourly reading of the day |

For eight input pollutants, the output has up to 24 feature columns plus the `date` index.

**CLI options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--data-dir` | `./data` | Root directory with `stations/*.csv` (hourly input) |
| `--out-dir` | `./data_daily` | Root directory for daily output |
| `--min-hours` | `18` | Minimum valid hours per day for a non-NaN aggregate |
| `--solo station_id` | — | Process a single station (debug) |
| `--force` | — | Overwrite existing output files |

**Usage:**

```bash
cd airq_esp/data/airq
python transform_to_daily.py                   # all stations, default threshold
python transform_to_daily.py --min-hours 12    # more permissive threshold
python transform_to_daily.py --solo 1022001    # single station for testing
```

---

## 2. Meteorological Data (AEMET)

### Source

Meteorological data are obtained from the **State Meteorological Agency of Spain (AEMET)** through its Open Data REST API (`https://opendata.aemet.es`). Data are at **daily** resolution and cover all operational climatological stations in Spain. Access requires a free API key.

The AEMET API imposes a rate limit of approximately 50 requests per minute and a maximum query window of 6 months per request.

### Download — `aemet/download_aemet_stations.py`

**Step 1 — Station inventory.** A single API call to `/api/valores/climatologicos/inventarioestaciones/todasestaciones` retrieves metadata for all AEMET stations. The inventory is renamed to English column names (`AEMET_INV_RENAME`) before being cached to `aemet/downloaded_data/aemet_stations.csv`.

**AEMET station inventory columns (`aemet_stations.csv`):**

| Column | Description |
|--------|-------------|
| `idema` | AEMET station identifier |
| `name` | Station name |
| `province` | Province name |
| `lat` | Latitude (decimal degrees) |
| `lon` | Longitude (decimal degrees) |
| `altitude` | Altitude (metres) |

**Step 2 — Daily climatological data.** For each station, the script requests daily climatological data across the study period (2022-01-01 to 2024-12-31), splitting into 6-month windows to comply with the API limit. The client implements retry logic for rate-limit (HTTP 429) and server errors (HTTP 500). Raw data is saved per station to `aemet/downloaded_data/stations/{idema}.csv` **using the original Spanish column names from the API** (e.g. `fecha`, `tmed`, `prec`). Column renaming is deferred to `process_aemet.py` so that re-processing does not require a full re-download.

Only the nine meteorological variables used as model features are retained; all other columns (pressure, solar radiation, timing metadata) are discarded at download time.

### Processing — `aemet/process_aemet.py`

This script re-reads the raw downloaded files, drops any remaining non-feature columns, applies `AEMET_METEO_RENAME` to translate all column names to English (including `fecha → date`), ensures the date column is sorted, and writes clean per-station CSVs to `aemet/data/stations/{idema}.csv`.

**Output columns after processing:**

| Column | Source field | Variable |
|--------|-------------|----------|
| `date` | `fecha` | Observation date |
| `temp_mean` | `tmed` | Mean daily temperature (°C) |
| `temp_min` | `tmin` | Minimum daily temperature (°C) |
| `temp_max` | `tmax` | Maximum daily temperature (°C) |
| `precip` | `prec` | Daily precipitation (mm) |
| `wind_speed` | `velmedia` | Mean wind speed (m/s) |
| `wind_gust` | `racha` | Maximum wind gust (m/s) |
| `humidity_mean` | `hrMedia` | Mean relative humidity (%) |
| `humidity_min` | `hrMin` | Minimum relative humidity (%) |
| `humidity_max` | `hrMax` | Maximum relative humidity (%) |

The Spanish convention "Ip" (indicios de precipitación, trace amounts) is converted to 0.0.

This step is **idempotent** and can be re-run with `--force` to overwrite existing output.

---

## 3. Spatial Pairing of AirQ and AEMET Stations

### Rationale

Air quality monitoring stations and meteorological stations belong to independent networks operated by different agencies (MITECO and AEMET respectively), with no shared identifiers. The meteorological conditions at an air quality monitoring site must therefore be approximated using the nearest available AEMET station. This pairing is computed once and stored as a lookup table used by `build_dataset.py`.

### Method — `aemet_station_pairs/aemet_match_stations.py`

The script implements a three-priority matching strategy for each air quality station:

**Priority 1 — Nearest within threshold (default 50 km).**  
Geodesic distances from the AirQ station to all AEMET stations with available data files are computed using the **Haversine formula**. If any AEMET station falls within the distance threshold, the closest one is assigned. Method label: `distance`.

**Priority 2 — Nearest within same province.**  
If no AEMET station lies within the threshold, the closest AEMET station in the same province (matched by normalised name, accent-stripped) is assigned. Method label: `province`.

**Priority 3 — Unconditional nearest.**  
If no same-province station exists, the globally nearest AEMET station is assigned regardless of distance. Method label: `fallback_absolute`.

Both station lists are pre-filtered to only include stations that have an actual data file on disk, preventing assignments to stations with no usable data.

**Output:** `aemet_station_pairs/aemet_station_pairs.csv`

| Column | Description |
|--------|-------------|
| `station_id` | AirQ station identifier |
| `idema` | Assigned AEMET station identifier |
| `distance_km` | Geodesic distance between the pair (km) |
| `method` | Matching method used (`distance`, `province`, `fallback_absolute`) |
| `airq_lat` / `airq_lon` | Coordinates of the AirQ station |
| `aemet_lat` / `aemet_lon` / `aemet_altitude` | Coordinates and altitude of the AEMET station |
| `airq_province` | Province name of the AirQ station |
| `aemet_province` | Province name of the AEMET station |

---

## 4. Mobility Data (MITMA)

### Source

Human mobility indicators are sourced from the **Ministry of Transport and Sustainable Mobility of Spain (MITMA)**, from its *Estudio de Movilidad con Tarjetas de Transporte* dataset. This dataset is derived from anonymised mobile phone positioning data and covers daily human mobility patterns at the municipality level.

Data are distributed as monthly `.tar` archives containing compressed `.csv.gz` files, one per day. They are **downloaded manually** from the [MITMA open data portal](https://www.transportes.gob.es/ministerio/proyectos-singulares/estudios-de-movilidad-con-big-data/opendata-movilidad) and placed in separate directories per dataset type (`downloaded_data/overnight_stays/`, `downloaded_data/personas/`, `downloaded_data/trips/`).

A mapping file `relacion_ine_zonificacionMitma.csv` is used to translate MITMA internal zone codes to standard INE municipality codes (`cod_muni_ine`, a 5-digit string combining province code + municipality code).

**Caching:** Each script maintains a monthly **parquet cache** (`downloaded_data/{type}/cache/*.parquet`). The rename dictionaries (`PERNOC_RENAME`, `PERSONAS_RENAME`, `VIAJES_RENAME`) are applied when reading from cached parquets in `escribir_por_municipio`, so the English column names are produced from the cache without reprocessing the raw tars.

The three MITMA sub-datasets are:

### 4a. Overnight stays — `process_pernoctaciones.py`

Counts of people who spent the night in each municipality, broken down by residence (visitor vs. resident).

| Output column | Source field | Description |
|--------------|-------------|-------------|
| `stays_total` | `pernoc_total` | Total overnight stays |
| `stays_visitors` | `pernoc_visitantes` | Stays by visitors from outside the municipality |
| `stays_residents` | `pernoc_residentes` | Stays by local residents |
| `stays_visitor_ratio` | `pernoc_ratio_visitantes` | Ratio of visitors to total (0–1) |

### 4b. Daily population — `process_personas.py`

Counts of people present in each municipality per day, disaggregated by age group and by number of trips made.

| Output column | Source field | Description |
|--------------|-------------|-------------|
| `pop_age_0_25` | `pers_edad_0_25` | People aged 0–25 |
| `pop_age_25_45` | `pers_edad_25_45` | People aged 25–45 |
| `pop_age_45_65` | `pers_edad_45_65` | People aged 45–65 |
| `pop_age_65_100` | `pers_edad_65_100` | People aged 65–100 |
| `pop_trips_0` | `pers_viajes_0` | People who made no trips |
| `pop_trips_1` | `pers_viajes_1` | People who made exactly 1 trip |
| `pop_trips_2` | `pers_viajes_2` | People who made exactly 2 trips |
| `pop_trips_2plus` | `pers_viajes_2plus` | People who made 2 or more trips |
| `pop_mobile_ratio` | `pers_ratio_moviles` | Fraction of population that made ≥1 trip (0–1) |

### 4c. Trip flows — `process_viajes.py`

Counts of trips entering, leaving, and internal to each municipality, disaggregated by activity type at destination/origin, household income bracket, traveller age, and traveller residence type.

| Output column group | Source field group | Description |
|--------------------|-------------------|-------------|
| `trips_inbound`, `trips_inbound_km` | `viajes_entrantes`, `viajes_km_entrantes` | Inbound trips and total km |
| `trips_outbound`, `trips_outbound_km` | `viajes_salientes`, `viajes_km_salientes` | Outbound trips and total km |
| `trips_internal` | `viajes_internos` | Trips with both origin and destination inside the municipality |
| `trips_inbound_act_{home,frequent,infrequent,work_study}` | `viajes_ent_act_{casa,frecuente,no_frecuente,trabajo_estudio}` | Inbound by destination activity type |
| `trips_outbound_act_{home,frequent,infrequent,work_study}` | `viajes_sal_act_{casa,frecuente,no_frecuente,trabajo_estudio}` | Outbound by origin activity type |
| `trips_inbound_income_{low,mid,high}` | `viajes_ent_renta_{baja,media,alta}` | Inbound by traveller income bracket |
| `trips_inbound_age_{0_25,25_45,45_65,65_100,na}` | `viajes_ent_edad_{0_25,25_45,45_65,65_100,na}` | Inbound by traveller age group |
| `trips_inbound_residents`, `trips_inbound_nonresidents` | `viajes_ent_residentes`, `viajes_ent_externos` | Inbound by traveller residence (same vs. other province) |

**Processing logic (common to all three scripts):**  
Each monthly `.tar` is extracted in a temporary directory. Each daily `.csv.gz` inside is decompressed and its rows are filtered to Spanish municipalities. MITMA zone codes are translated to INE 5-digit codes via the mapping file. The filtered daily slices are accumulated into a monthly in-memory parquet cache. After all months are processed, the data are split by municipality, writing one CSV per municipality to `data/{tipo}/{cod_muni_ine}.csv`. All processing is idempotent via the monthly parquet cache.

---

## 5. Public Holiday Calendar

### Source and processing — `holidays/generar_festivos.py`

Spanish public holidays are generated programmatically using the `holidays` Python library, which encodes the official Spanish holiday calendar. The script covers:

- **National holidays:** dates applicable to all of Spain (e.g., Día de la Hispanidad, Navidad), sourced from `holidays.ES(years=año)`.
- **Regional (CCAA) holidays:** dates applicable only to a specific autonomous community, sourced from `holidays.ES(subdiv=codigo_ccaa, years=año)`. National holidays are excluded from this set to avoid duplication.

Coverage spans 19 autonomous communities plus Ceuta and Melilla. The output includes the INE `ccaa_code` for each autonomous community, enabling `build_dataset.py` to assign region-specific holidays to each monitoring station based on its province.

**Output:** `holidays/holidays_spain.csv`

| Column | Source field | Description |
|--------|-------------|-------------|
| `date` | `fecha` | Date (YYYY-MM-DD) |
| `name` | `nombre` | Holiday name |
| `scope` | `ambito` | `national` or `ccaa` |
| `year` | `año` | Year (integer) |
| `ccaa_code` | `ccaa_codigo` | INE autonomous community code (2-digit, zero-padded) |
| `ccaa_name` | `ccaa_nombre` | Autonomous community name |
| `codauto` | `codauto` | INE codauto (numeric, 2-digit) |
| `is_national` | `es_nacional` | Boolean: True if national, False if regional only |

---

## 6. Per-station Dataset Assembly — `build_dataset.py`

This script is the final step before the experiment pipeline. It joins all four data sources for each air quality monitoring station and produces a self-contained parquet file. It supports two operating modes, selected via a CLI flag.

### Modes

| Mode | Flag | AirQ source | External features | Output index | Output directory |
|------|------|-------------|-------------------|--------------|-----------------|
| Hourly (default) | *(none)* | `airq/data/stations/` | AEMET + MITMA at **d-1** | `date` (hourly) | `stations_merged/` |
| Daily | `--daily-airq` | `airq/data_daily/stations/` | AEMET + MITMA at **d** (no lag) | `date` (daily) | `stations_merged_daily/` |

The daily mode requires the daily AirQ files to have been generated first by `airq/transform_to_daily.py`.

**Rationale for the lag difference:** In hourly mode the model may run intra-day, so the full weather/mobility summary for the current day is not yet available — lag d-1 prevents leakage. In daily mode all features refer to the same closed day, so no lag is needed or appropriate.

### Input (both modes)

- `airq/data/stations/{station_id}.csv` — hourly pollutant readings *(hourly mode)*
- `airq/data_daily/stations/{station_id}.csv` — daily aggregates *(daily mode)*
- `airq/data/airq_stations.csv` — station metadata (province, municipality, coordinates, `area_type`)
- `aemet_station_pairs/aemet_station_pairs.csv` — AirQ ↔ AEMET assignment
- `aemet/data/stations/{idema}.csv` — daily meteorological data
- `mitma_movility/data/overnight_stays/{muni_ine}.csv` — daily overnight stays
- `mitma_movility/data/personas/{muni_ine}.csv` — daily population counts
- `mitma_movility/data/trips/{muni_ine}.csv` — daily trip flows
- `holidays/holidays_spain.csv` — public holiday calendar

Column names in input files are normalised to English via the rename dictionaries.

### Processing steps — hourly mode (default)

**Step 1 — AirQ base.** The hourly CSV for the station is loaded and reindexed to a continuous hourly DatetimeIndex (gaps filled with NaN). Any pollutant columns absent from the source file are added as all-NaN columns to ensure a uniform schema.

**Step 2 — Station metadata.** Province (`province_code`, 2-digit zero-padded) and municipality (`municipality_code`, 3-digit zero-padded) codes are read from the station inventory. The 5-digit INE municipality code is constructed as the concatenation of both (`muni_ine = province_code + municipality_code`). The `area_type` column is appended as a constant column.

**Step 3 — Meteorological features (daily → lag d-1 → hourly).** The AEMET station assigned to this AirQ station is identified from the pairs table (`station_id` → `idema`). The daily meteorological CSV is read, shifted forward by one day (lag d-1) so that the weather value available at forecast time corresponds to the previous day's observations, then **expanded to hourly resolution** by repeating each daily value 24 times across the corresponding hours. This temporal shift ensures no future information leaks into the model.

**Step 4 — Mobility features (daily → lag d-1 → hourly).** The same lag-and-expand procedure is applied to the three MITMA datasets (pernoctaciones, personas, viajes) for the municipality of the station. If no mobility file exists for a municipality (e.g., very small municipalities), the corresponding columns are filled with NaN.

**Step 5 — Holiday features (no lag).** For each hour, two binary indicators are computed:
- `national_holiday`: 1 if the calendar date is a Spanish national holiday, 0 otherwise.
- `regional_holiday`: 1 if the calendar date is a regional holiday in the autonomous community of the station's province, 0 otherwise.

Holiday features are assigned at time *t* without lag, as they represent a publicly known calendar fact available at the time of the forecast.

**Step 6 — First day removal.** The first calendar day is discarded from the output, since mobility data for that day would require a lag from the day before the series starts (all NaN by construction of the lag).

**Step 7 — Column ordering and output.** Columns are reordered following a canonical schema and the DataFrame is written to `stations_merged/{station_id}.parquet`.

### Processing steps — daily mode (`--daily-airq`)

Steps 2, 5, and 6 are identical to the hourly mode. The key differences are:

**Step 1 — AirQ base (daily).** The daily aggregate CSV from `airq/data_daily/stations/` is loaded and reindexed to a continuous daily DatetimeIndex. All 24 `{pollutant}_{mean,min,max}` columns are retained; absent columns are filled with NaN.

**Step 3 — Meteorological features (daily, day D, no lag, no expansion).** The AEMET daily CSV is read and merged directly on the same calendar date as the AirQ row — **no lag is applied**. In daily mode the full day's weather is already known when the day closes, so using d-1 would unnecessarily discard one day's information.

**Step 4 — Mobility features (daily, day D, no lag, no expansion).** Same rationale as Step 3: MITMA datasets are merged at day D without any temporal shift.

**No first-day removal.** Because there is no lag, there are no all-NaN rows at the start of the series, so no rows need to be discarded.

**Output:** `stations_merged_daily/{station_id}.parquet` with a daily DatetimeIndex.

### Output schemas

**Hourly mode** — each parquet has a `date` index at hourly resolution:

| Group | Columns |
|-------|---------|
| **AirQ** | `NO2`, `NOx`, `PM10`, `PM25`, `O3`, `CO`, `SO2`, `C6H6` |
| **AEMET** (d-1, repeated hourly) | `temp_mean`, `precip`, `temp_min`, `temp_max`, `wind_speed`, `wind_gust`, `humidity_mean`, `humidity_min`, `humidity_max` |
| **Overnight stays** (d-1, repeated hourly) | `stays_total`, `stays_visitors`, `stays_residents`, `stays_visitor_ratio` |
| **Population** (d-1, repeated hourly) | `pop_age_0_25`, `pop_age_25_45`, `pop_age_45_65`, `pop_age_65_100`, `pop_trips_0`, `pop_trips_1`, `pop_trips_2`, `pop_trips_2plus`, `pop_mobile_ratio` |
| **Trips** (d-1, repeated hourly) | `trips_inbound`, `trips_inbound_km`, `trips_inbound_act_{home/frequent/infrequent/work_study}`, `trips_inbound_income_{low/mid/high}`, `trips_inbound_age_{0_25/25_45/45_65/65_100/na}`, `trips_inbound_{residents/nonresidents}`, `trips_outbound`, `trips_outbound_km`, `trips_outbound_act_{home/frequent/infrequent/work_study}`, `trips_internal` |
| **Holidays** | `national_holiday`, `regional_holiday` |
| **Metadata** | `area_type` |

**Daily mode** — each parquet has a `date` index at daily resolution:

| Group | Columns |
|-------|---------|
| **AirQ** (daily aggregates, day d) | `NO2_mean`, `NO2_min`, `NO2_max`, `NOx_mean`, `NOx_min`, `NOx_max`, `PM10_mean`, `PM10_min`, `PM10_max`, `O3_mean`, `O3_min`, `O3_max`, `CO_mean`, `CO_min`, `CO_max`, `SO2_mean`, `SO2_min`, `SO2_max`, `C6H6_mean`, `C6H6_min`, `C6H6_max`, `PM25_mean`, `PM25_min`, `PM25_max` |
| **AEMET** (**day d**, no lag) | same 9 columns as hourly mode |
| **Overnight stays / Population / Trips** (**day d**, no lag) | same columns as hourly mode |
| **Holidays** (day d) | `national_holiday`, `regional_holiday` |
| **Metadata** | `area_type` |

### CLI options

| Option | Description |
|--------|-------------|
| `--daily-airq` | Build at daily granularity using `data_daily/` as the AirQ source |
| `--solo station_id` | Process only one station (useful for debugging) |
| `--no-borrar-existentes` | Skip stations whose output parquet already exists |
| `--csv` | Also write a `.csv` copy alongside each parquet |

**Usage:**

```bash
# Hourly mode (default)
python build_dataset.py

# Daily mode (requires transform_to_daily.py to have run first)
python build_dataset.py --daily-airq

# Debug a single station in daily mode
python build_dataset.py --daily-airq --solo 1022001
```

The `stations_merged/` and `stations_merged_daily/` directories are the handoff points to the experiment pipeline.

---

## Key design decisions

**Lag d-1 for external features (hourly mode only).** In hourly mode, AEMET and MITMA features are shifted one day forward before being aligned to the AirQ index. This models the real forecasting constraint: at the time of an intra-day prediction, the complete weather and mobility summary for the current day is not yet available, so only the previous day's closed observation is used. In daily mode all features refer to the same closed calendar day and no lag is applied — the full day's information is available by definition once the day ends. AirQ features are never lagged in either mode.

**75% hourly coverage rule for daily AirQ aggregates.** When producing daily aggregates in `transform_to_daily.py`, days with fewer than 18 valid hourly readings (< 75% coverage) are treated as missing for that pollutant. This matches the EU Air Quality Directive standard for valid daily averages and prevents under-sampled days from biasing the aggregates.

**One-to-one AirQ–AEMET assignment.** Rather than averaging multiple nearby AEMET stations, each AirQ station is assigned exactly one AEMET station. This keeps the feature space fixed across stations and avoids sparse missing patterns that would arise if different stations used different AEMET sources.

**Municipality-level mobility.** MITMA data are aggregated at the municipality level, not at the station level. All air quality stations within the same municipality share identical mobility features. This is a known approximation; intra-municipality spatial variation in mobility is not captured.

**No expansion in daily mode.** In the daily pipeline, AEMET and MITMA features are merged directly at daily grain without being repeated 24 times. This eliminates the information redundancy introduced by the hourly expansion and ensures that all feature blocks operate at the same temporal resolution as the AirQ aggregates.

**Centralised column name translation.** All Spanish→English column renames are defined in `column_names.py`. Processing scripts import and apply the relevant sub-dictionary; reading scripts (e.g. `build_dataset.py`) apply the same dictionaries so that input files are consumed with consistent English names. Raw downloaded files (e.g. `aemet/downloaded_data/stations/`) retain the original source column names, so renaming is applied during processing rather than at download time.

**No normalisation at this stage.** Both `stations_merged/` and `stations_merged_daily/` parquets store raw physical values. All normalisation and clipping is applied downstream in the experiment pipeline, where train/val/test splits are known and bounds can be computed solely on training data.

---

## 7. Dataset Analysis Scripts

Two standalone scripts consume the outputs of this pipeline to produce descriptive statistics and publication-quality figures for the paper. They operate on the **original per-source CSV directories** produced by Steps 1–5, before any merging, and are useful for characterising each data source independently.

| Script | Input | Output |
|--------|-------|--------|
| `generate_segregated_dataset_stats.py` | `airq/data/stations/`, `aemet/data/stations/`, `mitma_movility/data/*/`, `holidays/holidays_spain.csv` | `dataset_statistics.csv` |
| `generate_segregated_dataset_plots.py` | Same as above | `figures/*.png` + companion CSVs |

**Limitations of segregated stats:**  
- Missing-data percentages (`pct_missing`) are computed from the rows present in each station or municipality file, not from the full network. A sensor that only reports PM25 for 200 of 588 stations will show a much lower apparent missingness than the network-wide rate.  
- The `pct_missing_of_expected` field partially corrects for this by using `n_stations × n_expected_days` as the denominator, but the denominator is derived from the same source-level file set, not the merged network.

**Usage:**

```bash
# From airq_esp/data/
python generate_segregated_dataset_stats.py
python generate_segregated_dataset_plots.py
```
