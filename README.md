# When the Lights Go Out: Night Lights and Conflict in East Africa

[![Tests](https://github.com/landontownsend/igad-nightlights-conflict/actions/workflows/tests.yml/badge.svg)](https://github.com/landontownsend/igad-nightlights-conflict/actions/workflows/tests.yml)
[![Open the app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://igad-nightlights-conflict.streamlit.app/)

**Live app: [igad-nightlights-conflict.streamlit.app](https://igad-nightlights-conflict.streamlit.app/)**

This project uses NASA night-light satellite data for 911 localities in the seven IGAD states in the study (Sudan, South Sudan, Ethiopia, Somalia, Kenya, Uganda and Djibouti), matched month by month with every battle that UCDP recorded from 2015 to 2025. It asks two questions about the same data:

1. **Predict.** Does a fall in a locality's night lights warn that a new armed conflict will break out there in the next few months?
2. **Assess.** Once a new conflict breaks out, how much light (a stand-in for local economic activity) is lost, and does it come back?

The short answer: **night lights are a weak early warning but a strong damage assessment.** The light falls after the fighting starts, not before it, so it adds very little warning. After the fighting starts, it shows from space how much activity was lost and that heavily hit places mostly stay dark for at least two years.

![The Assess view of the app](docs/img/assess_overview.png)

## Results

### Assess: what conflict costs, seen from space

Each new outbreak (at least 25 battle deaths after 12 quiet months) is compared with quiet localities in the same country over the same months, so that national trends such as power cuts, inflation or a bad rainy season cancel out. Each locality is also measured against its own usual light for that time of year.

| Measure | Result |
|---|---|
| Outbreaks assessed | 143 |
| Light in the 12 months before the outbreak | +4.9% against quiet localities (no warning sign) |
| Average light over the 24 months after | **−19.7%** (95% interval −30.9% to −8.2%) |
| Outbreaks that left clear damage in the first year | **23 of 143 (16.1%)**, against 5% expected by chance |
| Of those with a second year observed, still clearly damaged | **13 of 18**, median −87.4% in year two |

The damage grows with the size of the fighting:

| Battle deaths in the first year | Outbreaks | Median first-year change | Share clearly damaged |
|---|---|---|---|
| 25 to 99 | 93 | +10.3% | 6.5% |
| 100 to 499 | 43 | −25.7% | 27.9% |
| 500 or more | 7 | **−60.8%** | **71.4%** |

The worst-hit places are mostly in Sudan's 2023 war: Al Qurashi and Al Kamlin (−95% in the first year), Ad Du'ayn (−94%), Al Fasher (−91%), Medani Al Kubra and Khartoum (−89%). Outside Sudan, Central Tigray (−83%, 2020) and North Wollo (−81%, 2021) show the same pattern. North Wollo is one of the few that recovered partly (−33% in year two).

![Light around a new outbreak, and damage by size of fighting](docs/img/assess_charts.png)

**How "clearly damaged" is defined.** Small, rural outbreaks are noisy, so a single drop means little. To set a fair cutoff, the same measure was run on 1,000 made-up outbreaks placed in localities that stayed quiet (random seed 735). Only 5% of those fell below −53.7% in their first year, so an outbreak counts as clearly damaged only if it fell further than that. By chance, about 5% of real outbreaks would pass that cutoff; 16.1% did.

![Khartoum: light against its usual level, with battle deaths](docs/img/assess_khartoum.png)

### Predict: does falling light warn of new conflict?

The models were trained on 2015 to 2021 and tested on 2022 to 2025, which they never saw. The ranking score (ROC-AUC) is 0.50 for a coin flip and 1.00 for a perfect ranking. The last column shows how many of the outbreaks in the test years fell in each month's riskiest 10% of localities (10% by chance).

| Signal (3-month window) | Model | Ranking score | Outbreaks in the riskiest 10% |
|---|---|---|---|
| Night-light changes alone | Gradient boosting | 0.60 | 16.8% |
| Night-light changes alone | Logistic regression | 0.52 | 16.2% |
| Light changes plus usual brightness | Logistic regression | 0.61 | 26.5% |
| Past violence nearby (reference) | Logistic regression | **0.85** | **53.0%** |
| Past violence plus light changes | Logistic regression | 0.85 | 51.4% |

Light changes alone do only a little better than chance, and adding them to past violence does not improve it. The assessment results explain why: across the 143 outbreaks, light was slightly *above* normal in the year before the fighting and fell only after it began.

![The Predict view of the app](docs/img/predict_overview.png)

### Limits

- Night light measures electricity use that a satellite can see. It misses activity that happens in daylight or without power, so it understates losses in poor rural places and is most useful for towns and cities.
- All 143 outbreaks are in Sudan, South Sudan, Ethiopia and Somalia. Kenya, Uganda and Djibouti had none that met the definition.
- Somalia had 33 outbreaks but only one was clearly damaged. Many Somali localities are so dim that a fall is hard to see.
- Sudan supplies 13 of the 23 clearly damaged cases, so the strongest results come mostly from one war.
- Fires and gas flares are not yet removed (see below), though the median-based measures limit their effect.

## The app

The [Streamlit app](https://igad-nightlights-conflict.streamlit.app/) has a switch at the top between the two questions.

- **Assess** shows the damage map, the most damaged localities, the average light curve around an outbreak, damage by size of fighting, and a locality explorer that plots any locality's light against its usual level with its battle deaths.
- **Predict** shows each month's risk map for 2022 to 2025 with the outbreaks that followed, a top-12 watch list, and the scorecard above. You can choose the signal and the month.

The app reads only the small files in `app/data/` (about 3 MB), so it does not need the full dataset. To run it locally:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

## Repository layout

```
pipeline/      builds the locality-month dataset (boundaries, lights, conflict, rain, population, build)
notebooks/     Colab notebook for the large night-light and rainfall downloads
analysis/      models.py (Predict), checks.py (model checks), assessment.py (Assess)
results/       model metrics and predictions; results/assessment/ for the damage results
app/           Streamlit app, and build_app_data.py, which makes its data files
docs/          codebook and images
tests/         tests of the pipeline on made-up data
```

To rebuild the results and the app data from the dataset (from the repository root):

```bash
python -m analysis.models          # Predict: trains and tests the models, writes results/
python -m analysis.checks          # checks on the model results
python -m analysis.assessment      # Assess: event study and placebo test, writes results/assessment/
python app/build_app_data.py       # copies and trims the results into app/data/
```

## The dataset

### At a glance

| Group | Columns |
|---|---|
| Identifiers | `country`, `locality_id`, `locality_name`, `year`, `month` |
| Outcome (DV) | `new_outbreak`, plus `at_risk` and `battle_deaths`, which it is built from |
| Night-light predictors | `light_change_3m`, `light_change_6m`, `sudden_drop`, `months_declining` |
| Baseline predictors | `months_since_violence`, `nearby_deaths_3m`, `national_deaths_3m` |
| Controls | `population`, `prewar_light`, `rain_anomaly`, `clear_nights` |

Every predictor is measured from earlier months only. Full definitions are in [docs/codebook.md](docs/codebook.md).

### How it is built

```
geoBoundaries ──► localities + neighbors ─┐
NASA Black Marble (monthly tiles) ────────┤
UCDP events (GED + Candidate) ────────────┼──► one row per locality per month ──► checks ──► data/processed/
CHIRPS rainfall ──────────────────────────┤
WorldPop population ──────────────────────┘
```

| Stage | Script | Output in `data/interim/` |
|---|---|---|
| Boundaries | `pipeline/boundaries.py` | `localities.gpkg`, `localities.csv`, `neighbors.csv` |
| Night lights | `pipeline/lights.py` | `lights/lights_<year>_<month>.csv` (one file per month, 2012 to 2025) |
| Conflict | `pipeline/conflict.py` | `conflict_events.csv`, `conflict_sources.json` |
| Rainfall | `pipeline/rain.py` | `rain/rain_<year>.csv` (1991 to 2025) |
| Population | `pipeline/population.py` | `population.csv` |
| Build | `pipeline/build.py` | `data/processed/igad_locality_month.csv` (and `.parquet`, `summary.json`) |

All settings, including every variable definition, are in `config.yaml`.

### Running it

The night-light tiles are tens of gigabytes, so the two large stages run in Google Colab, not on GitHub Actions: open [notebooks/process_lights_colab.ipynb](https://colab.research.google.com/github/landontownsend/igad-nightlights-conflict/blob/main/notebooks/process_lights_colab.ipynb), add a free [NASA Earthdata](https://urs.earthdata.nasa.gov) token as the Colab secret `NASA_EARTHDATA_TOKEN`, and click *Run all*. It saves each month to Google Drive, so a disconnect loses nothing, and it takes about two to three hours. Its results go in `data/interim/lights/` and `data/interim/rain/`.

The other stages are small and run anywhere. The **Build dataset** workflow on GitHub Actions only builds the dataset from the saved results and runs the tests (about one minute).

To run a stage locally (from the repository root):

```bash
pip install -r requirements.txt
python -m pipeline.boundaries
BLACKMARBLE_TOKEN=<your token> python -m pipeline.lights --year 2023
python -m pipeline.conflict
python -m pipeline.rain
python -m pipeline.population
python -m pipeline.build
pytest                      # tests on made-up data, no internet needed
```

### Decisions worth knowing

- **Filled-in pixels are removed.** Black Marble's monthly product fills cloudy pixels with values from earlier years (quality flag 2). Those would hide the very declines this project looks for, so they are dropped, and a month counts only if at least half of a locality had a clear reading.
- **Light changes use medians and log ratios.** In rural East Africa, fires, lightning and thin cloud can light up a dark locality for a single month. A plain percent change turned those months into changes of thousands of percent, so the light measures compare medians (which one unusual month cannot move) and use a log ratio with a small constant, which keeps small changes in dark localities close to zero.
- **Battle deaths exclude one-sided violence.** The outcome uses UCDP's state-based and non-state violence (types 1 and 2). One-sided violence against civilians still counts toward `months_since_violence`.
- **New outbreaks only.** A month is an outbreak if it has at least 25 battle deaths and the previous 12 months had none. Rows that follow fighting are kept but marked `at_risk = 0`, and the models use only `at_risk = 1` rows.
- **Population after 2020** reuses WorldPop's 2020 estimate, the last year of its consistent series.

### Not yet included in the dataset

- Displacement (IOM Displacement Tracking Matrix). Its survey rounds differ by country and are not monthly, so it will be added once a consistent rule for carrying values forward is settled.
- Removing light from fires and gas flares (NASA FIRMS). The medians above limit the effect of a single month of fire light; removing the fires themselves is a planned refinement.

## Data sources

- Román, M. O., et al. (2018). NASA's Black Marble nighttime lights product suite. *Remote Sensing of Environment*, 210, 113-143. Product VNP46A3, Collection 2, accessed with [blackmarblepy](https://github.com/worldbank/blackmarblepy).
- Sundberg, R., and Melander, E. (2013). Introducing the UCDP Georeferenced Event Dataset. *Journal of Peace Research*, 50(4), 523-532.
- Funk, C., et al. (2015). The climate hazards infrared precipitation with stations (CHIRPS). *Scientific Data*, 2, 150066.
- WorldPop. Global 1 km population estimates, 2000 to 2020.
- Runfola, D., et al. (2020). geoBoundaries: A global database of political administrative boundaries. *PLoS ONE*, 15(4), e0231866.

Each data source keeps its own license and citation requirements. The code is released under the MIT License.

## Author

Landon Townsend, M.S. Applied Political Analytics, University of Maryland.
