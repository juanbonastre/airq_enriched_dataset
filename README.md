# airq_enriched_dataset

A reproducible pipeline that downloads, processes, and merges four independent open-data sources into a unified per-station dataset for air quality research in Spain. The output covers **588 monitoring stations** operated by MITECO across the country, enriched with meteorological observations, human mobility indicators, and public holiday calendars at hourly and daily resolution, spanning the period **2022–2024**.

This dataset was built to support machine learning experiments for NO₂ and PM10 forecasting as part of ongoing research at UCAM Universidad Católica de Murcia.

---

## Data sources

| Source | Provider | Access | Temporal resolution | Coverage |
|--------|----------|--------|---------------------|----------|
| Air quality measurements (NO₂, NOx, PM10, PM2.5, O₃, CO, SO₂, C₆H₆) | [MITECO](https://www.miteco.gob.es/es/calidad-y-evaluacion-ambiental/temas/atmosfera-y-calidad-del-aire/evaluacion-y-datos-de-calidad-del-aire/datos/datos-historicos.html) | Manual bulk download | Hourly | National |
| Meteorological observations (temperature, precipitation, wind, humidity) | [AEMET Open Data API](https://opendata.aemet.es/centrodedescargas/inicio) | REST API (free key) | Daily | National |
| Human mobility indicators (overnight stays, daily population, trip flows) | [MITMA](https://www.transportes.gob.es/ministerio/proyectos-singulares/estudios-de-movilidad-con-big-data/opendata-movilidad) | Manual bulk download | Daily | Municipality-level |
| Public holiday calendar (national + regional) | [`holidays` Python library](https://github.com/vacanza/holidays/) | Programmatic | Daily | National + 19 CCAA |

---

## Repository structure

```
airq_enriched_dataset/
│
├── airq/                          # Air quality data (MITECO)
│   ├── process_airq_stations.py   # Extracts per-station hourly CSVs from bulk downloads
│   ├── transform_to_daily.py      # Aggregates hourly CSVs to daily (optional)
│   ├── downloaded_data/           # Manual download target (not tracked)
│   └── data/stations/             # Processed per-station CSVs (not tracked)
│
├── aemet/                         # Meteorological data (AEMET)
│   ├── download_aemet_stations.py # Downloads daily observations via the AEMET API
│   ├── process_aemet.py           # Cleans and renames columns
│   ├── downloaded_data/           # Raw API responses (not tracked)
│   └── data/stations/             # Processed per-station CSVs (not tracked)
│
├── mitma_movility/                # Human mobility data (MITMA)
│   ├── process_pernoctaciones.py  # Overnight stays
│   ├── process_personas.py        # Daily population counts
│   ├── process_viajes.py          # Trip flow counts
│   ├── relacion_ine_zonificacionMitma.csv  # MITMA zone → INE municipality mapping
│   └── data/
│       ├── overnight_stays/       # Processed per-municipality CSVs (not tracked)
│       ├── people/
│       └── trips/
│
├── aemet_station_pairs/           # AirQ ↔ AEMET spatial matching
│   ├── aemet_match_stations.py    # Computes nearest-AEMET-station pairs
│   ├── airq_stations.csv          # AirQ station inventory snapshot
│   ├── aemet_stations.csv         # AEMET station inventory snapshot
│   └── plot_station_pairs_map.py  # Visualises the paired station network
│
├── holidays/
│   └── generar_festivos.py        # Generates Spanish holiday calendar CSV
│
├── build_dataset.py               # Final merge step → per-station parquet files
├── column_names.py                # Central Spanish→English column name mappings
│
├── generate_segregated_dataset_stats.py   # Descriptive stats on raw source files
├── generate_segregated_dataset_plots.py   # Figures from raw source files
├── generate_merged_dataset_stats.py       # Descriptive stats on merged parquets
├── generate_merged_dataset_plots.py       # Publication figures from merged parquets
│
├── stations_merged/               # Output: hourly per-station parquets (not tracked)
├── stations_merged_daily/         # Output: daily per-station parquets (not tracked)
│
├── DATA_PIPELINE.md               # Detailed pipeline documentation
├── requirements.txt
└── README.md
```

---

## Prerequisites

- Python 3.10 or later
- An AEMET Open Data API key — register for free at [opendata.aemet.es](https://opendata.aemet.es/centrodedescargas/inicio)

Install dependencies:

```bash
pip install -r requirements.txt
```

Export your AEMET API key:

```bash
export AEMET_API_KEY=<your_key>
```

---

## Running the pipeline

The pipeline has six steps. Steps 1, 3, and 4 require manual data downloads; the rest are fully automated.

### Step 1 — Download MITECO air quality data (manual)

Download the annual bulk CSV files and station metadata Excel files for 2022, 2023, and 2024 from the [MITECO historical data portal](https://www.miteco.gob.es/es/calidad-y-evaluacion-ambiental/temas/atmosfera-y-calidad-del-aire/evaluacion-y-datos-de-calidad-del-aire/datos/datos-historicos.html).

Place the files under `airq/downloaded_data/{year}/`:
- Pollutant files: `{CONTAMINANTE}_HH_{AÑO}.csv`
- Metadata file: `Metainformacion{AÑO}.xlsx`

Then process:

```bash
cd airq
python process_airq_stations.py
```

Output: `airq/data/stations/{station_id}.csv` — one hourly CSV per station.

#### Optional: aggregate to daily resolution

```bash
python transform_to_daily.py          # all stations, 18-hour coverage threshold
python transform_to_daily.py --min-hours 12   # more permissive threshold
```

Output: `airq/data_daily/stations/{station_id}.csv`

### Step 2 — Download AEMET meteorological data (automated)

```bash
cd aemet
python download_aemet_stations.py
python process_aemet.py
```

This downloads daily climatological observations for all AEMET stations across the study period (2022–2024), splitting requests into 6-month windows to respect the API rate limit. Processing renames columns to English and writes clean CSVs to `aemet/data/stations/{idema}.csv`.

### Step 3 — Download MITMA mobility data (manual)

Download the monthly `.tar` archives for overnight stays, daily population, and trip flows from the [MITMA open data portal](https://www.transportes.gob.es/ministerio/proyectos-singulares/estudios-de-movilidad-con-big-data/opendata-movilidad). MITMA labels these datasets *pernoctaciones*, *personas*, and *viajes* — place the archives in the matching directories:

```
mitma_movility/downloaded_data/pernoctaciones/
mitma_movility/downloaded_data/personas/
mitma_movility/downloaded_data/viajes/
```

Then process (all three scripts follow the same pattern):

```bash
cd mitma_movility
python process_pernoctaciones.py
python process_personas.py
python process_viajes.py
```

Output (English column names, see `column_names.py`):

```
mitma_movility/data/overnight_stays/{muni_ine}.csv
mitma_movility/data/people/{muni_ine}.csv
mitma_movility/data/trips/{muni_ine}.csv
```

Each file is indexed by `date` and uses the column names defined in `PERNOC_RENAME`, `PERSONAS_RENAME`, and `VIAJES_RENAME` in `column_names.py` (e.g. `stays_total`, `pop_age_0_25`, `trips_inbound`).

### Step 4 — Generate the public holiday calendar

```bash
cd holidays
python generar_festivos.py
```

Output: `holidays/holidays_spain.csv` — columns `date`, `year`, `name`, `scope`, `ccaa_code`, `ccaa_name`, `is_national`, `codauto`.

### Step 5 — Compute AirQ ↔ AEMET station pairs

```bash
cd aemet_station_pairs
python aemet_match_stations.py
```

Each air quality station is assigned to its nearest AEMET station using a three-priority strategy (distance threshold → same province → unconditional nearest). Output: `aemet_station_pairs/aemet_station_pairs.csv` (English column names via `STATION_PAIRS_RENAME` in `column_names.py`).

### Step 6 — Build the final merged dataset

Run from the repository root:

```bash
# Hourly mode (default) — AirQ features at hourly resolution, external features at d-1
python build_dataset.py

# Daily mode — all features at daily resolution, no temporal lag
python build_dataset.py --daily-airq

# Process a single station (useful for testing)
python build_dataset.py --solo 1022001
python build_dataset.py --daily-airq --solo 1022001
```

Output:
- `stations_merged/{station_id}.parquet` — hourly mode
- `stations_merged_daily/{station_id}.parquet` — daily mode

---

## Output format

Each output file is a [Parquet](https://parquet.apache.org/) file indexed by `date` (a `DatetimeIndex`). Every station file has a **continuous index** — time gaps in the source data are preserved as `NaN` rows, never silently dropped. All column names are in English; see `column_names.py` for the full Spanish→English mapping used across the pipeline.

### Hourly parquet columns

| Group | Columns |
|-------|---------|
| **Air quality** (hourly, day *d*) | `NO2`, `NOx`, `PM10`, `PM25`, `O3`, `CO`, `SO2`, `C6H6` |
| **Meteorological** (daily, day *d-1*, repeated hourly) | `temp_mean`, `temp_min`, `temp_max`, `precip`, `wind_speed`, `wind_gust`, `humidity_mean`, `humidity_min`, `humidity_max` |
| **Overnight stays** (daily, day *d-1*, repeated hourly) | `stays_total`, `stays_visitors`, `stays_residents`, `stays_visitor_ratio` |
| **Daily population** (daily, day *d-1*, repeated hourly) | `pop_age_0_25`, `pop_age_25_45`, `pop_age_45_65`, `pop_age_65_100`, `pop_trips_0`, `pop_trips_1`, `pop_trips_2`, `pop_trips_2plus`, `pop_mobile_ratio` |
| **Trip flows** (daily, day *d-1*, repeated hourly) | `trips_inbound`, `trips_inbound_km`, `trips_outbound`, `trips_outbound_km`, `trips_internal`, plus inbound/outbound disaggregations: `trips_*_act_{home,frequent,infrequent,work_study}`, `trips_inbound_income_{low,mid,high}`, `trips_inbound_age_{0_25,25_45,45_65,65_100,na}`, `trips_inbound_{residents,nonresidents}` |
| **Holidays** (day *d*, no lag) | `national_holiday`, `regional_holiday` |
| **Metadata** | `area_type` |

### Daily parquet columns

Same structure but with `{pollutant}_mean`, `{pollutant}_min`, `{pollutant}_max` for each air quality variable, and external features at day *d* (no lag).

> **Coverage note:** PM2.5, CO, C6H6, and partially NOx have low sensor coverage (fewer than 50 % of stations report them) and appear as `NaN`-heavy columns. They are retained in the output to preserve the original data.

> **Mobility coverage:** MITMA data are available at municipality level. Stations in very small municipalities may have no MITMA file, in which case the corresponding columns are `NaN` for all rows of that station.

---

## Dataset analysis scripts

Four scripts consume the pipeline outputs to produce descriptive statistics and figures:

| Script | Input | Output |
|--------|-------|--------|
| `generate_segregated_dataset_stats.py` | Raw per-source CSVs | `dataset_statistics.csv` |
| `generate_segregated_dataset_plots.py` | Raw per-source CSVs | `figures/*.png` |
| `generate_merged_dataset_stats.py` | Merged parquets | `merged_dataset_stats_{hourly,daily}.csv` |
| `generate_merged_dataset_plots.py` | Merged parquets | `figures_merged/*.png` |

```bash
# From the repository root

# Raw source files
python generate_segregated_dataset_stats.py
python generate_segregated_dataset_plots.py

# Merged dataset (requires build_dataset.py to have run first)
python generate_merged_dataset_stats.py
python generate_merged_dataset_plots.py
```

---

## Design decisions and caveats

- **Lag d-1 (hourly mode only).** In hourly mode, meteorological and mobility features are shifted one day forward before alignment. This models the real forecasting constraint: when making an intra-day prediction, the complete weather and mobility summary for the current day is not yet available. No lag is applied in daily mode.
- **75 % hourly coverage rule.** Daily aggregates in `transform_to_daily.py` are set to `NaN` for any (station, day) pair where fewer than 18 of the 24 hourly readings are valid. This follows the EU Air Quality Directive standard for valid daily averages.
- **One-to-one AirQ–AEMET assignment.** Each air quality station is paired with exactly one AEMET station (nearest available). This keeps the feature schema uniform across all stations.
- **Municipality-level mobility.** All air quality stations within the same municipality share identical MITMA mobility features.
- **No normalisation.** Parquet files store raw physical values. All normalisation is applied downstream, where train/validation/test splits are known.

---

## Detailed documentation

See [DATA_PIPELINE.md](DATA_PIPELINE.md) for a full description of every processing step, all column schemas, CLI options, and the rationale behind key design choices.

---

## License

The pipeline code in this repository is released under the [MIT License](LICENSE).

The underlying data are subject to the terms of their respective providers:
- **MITECO air quality data** — [open data licence (CC BY 4.0)](https://www.miteco.gob.es)
- **AEMET meteorological data** — [AEMET Open Data terms of use](https://opendata.aemet.es/centrodedescargas/terminos)
- **MITMA mobility data** — [open data licence (CC BY 4.0)](https://www.transportes.gob.es)

---

## Citation

If you use this dataset or pipeline in your research, please cite:

```
@misc{airq_enriched_dataset,
  author  = {Bonastre, Juan},
  title   = {airq\_enriched\_dataset: A Multi-Source Air Quality Dataset for Spain (2022--2024)},
  year    = {2025},
  url     = {https://github.com/juanbonastre/airq_enriched_dataset}
}
```
