# Brooklyn Rent-Stabilized Building Distress: An Early-Warning Model

NYU Stern Data Bootcamp, Fall 2026 final project.

**Streamlit app:** https://brooklyn-building-risk.streamlit.app/ (or run locally with `streamlit run app/streamlit_app.py`)

**Notebooks:**
[![01 Build data](https://img.shields.io/badge/01-build_data-lightgrey)](notebooks/01_build_data.ipynb)
[![Open 02 EDA in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thiergavin-spec/brooklyn-building-risk/blob/main/notebooks/02_eda.ipynb)
[![Open 03 Modeling in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thiergavin-spec/brooklyn-building-risk/blob/main/notebooks/03_modeling.ipynb)

---

## 1. Introduction

### The problem
Brooklyn has thousands of older apartment buildings of the kind that are typically rent-stabilized. Some of them
develop serious housing-code problems (heat and hot water failures, leaks, pests, unsafe conditions) that the city
records as Class B ("hazardous") and Class C ("immediately hazardous") violations. Can we use public data to predict
**which buildings will land among the worst for serious violations next year**, early enough for an inspector to look first?

### Why it matters
- After the Rent Guidelines Board froze rents on stabilized leases for 2026, the Real Estate Board of New York argued that older stabilized buildings are struggling under rising operating costs ([amNY](https://www.amny.com/housing/rent-guidelines-board-approves-rent-freeze/)). Whether and where buildings are actually in distress is an empirical question that public data can speak to.
- HPD inspectors cannot visit every building. A ranked list of where problems are most likely next year helps decide where to look first.
- In our data, violations per unit do **not** rise in a straight line with building age (see `notebooks/02_eda.ipynb`): buildings 100-119 years old average 0.48 violations per unit per year and buildings 80-99 years old 0.44, while the oldest group (120+ years) averages 0.22. Age is mixed up with size, location and ownership, so this is a description, not a causal finding.

### Summary of findings
- **If inspectors checked the model's top 10% riskiest buildings, they would catch about half (50%) of next year's distressed buildings.** That is about **5 times better than picking at random** (lift 5.0). It is only **modestly better** than the simple rule "flag the buildings with the most violations per unit this year", which catches 46% (lift 4.6).
- **Spotting first-time distress is still hard.** 54% of the buildings that land in next year's top 10% were *not* in this year's top 10%. The simple rule catches none of them. Adding HPD complaint data raises the share of these first-time entrants the random forest catches from 12% to 15% (17% in the 2025 -> 2026 check), where random flagging would catch about 10%. **Most first-time entrants (about 85%) are still missed.**
- Only 45-49% of a year's top-10% buildings are in the top 10% again the following year, so the list changes a lot from year to year.
- The model is best understood as a refined version of "last year's worst buildings", with complaints and building characteristics adding a small but consistent improvement. A pre-trained TabPFN-3 model (run on Colab) is about the same (lift 5.06, entrant recall 16.3%).

Scores in the app are **model estimates from public data, not inspection results**, and say nothing about any owner's conduct.

---

## 2. Data Description

### Sources (NYC Open Data)
| Data | Link | What we use |
|---|---|---|
| HPD Housing Maintenance Code Violations | https://data.cityofnewyork.us/d/wvxf-dwi5 | Class B and C violations in Brooklyn, counted per building and inspection year |
| PLUTO (tax-lot data), release 26v3 | https://data.cityofnewyork.us/d/64uk-42ks | Units, floors, year built, assessed value, building class, location |
| HPD Housing Maintenance Code Complaints and Problems | https://data.cityofnewyork.us/d/ygpa-z7cr | Tenant complaints in Brooklyn, counted per building and year (total, and heat/hot water) |

**Background reading (context only; not used as data):**
- NYC Independent Budget Office, rent stabilization series, May 2026: https://www.ibo.nyc.gov/assets/ibo/downloads/pdf/press-releases/2026/2026-may-rent-stabilization-series.pdf
- NYC Independent Budget Office, "Demystifying Distress", May 2026: https://www.ibo.nyc.gov/assets/ibo/downloads/pdf/housing-and-buildings/2026/2026-may-demysifying-distress.pdf

We never download the full violations or complaints files. Notebook 01 uses the Socrata SoQL API with
**server-side aggregation** (`group by bbl`, one query per year, paged with `$limit`/`$offset`) and reads the results
with `pd.read_csv(url)`. Field names were checked against each dataset's `columns.json` first. Data was pulled on **December 15, 2026**.

### Unit of observation
One row = one building (BBL, the borough-block-lot tax identifier) in one year *t*. The dataset
`data/brooklyn_buildings.csv` has **145,232 rows**: 18,154 buildings x 8 feature years (2019-2026).
Positive rate of the target in every labelled year is 10.0% by construction (see Section 3).

### Population: a proxy for rent-stabilized buildings
Rent stabilization generally applies to buildings with **6 or more residential units built before 1974**.
We use that rule on PLUTO as a **proxy**. It is **not** the official registered list of stabilized buildings.

| Step | Lots left | Removed |
|---|---:|---:|
| All Brooklyn PLUTO lots | 276,050 | |
| 6 or more residential units | 26,235 | 249,815 |
| Built 1800-1973 | 20,310 | 5,925 |
| Minus NYCHA lots (owner name contains "HOUSING AUTHORITY") | 20,193 | 117 |
| Minus condos (building class starts with `R`) | 19,562 | 631 |
| Minus co-ops (building class C6, C8, D4) | **18,154** | 1,408 |

NYCHA lots are excluded because their violations live in a separate HPD dataset and would show false zeros.
Condos and co-ops are excluded because they are not rented under a single landlord.

### Data cleaning
- **Sentinel values.** PLUTO uses `0` for unknown in several fields. Across all Brooklyn lots, `yearbuilt` is 0 for 10,077 lots, `unitsres` is 0 for 26,298, and `assesstot` is 0 for 822. The population filter removes those for year built and units. Remaining zero floors or assessed values are set to missing.
- **Missing values** in the final table are tiny: 72 rows lack coordinates, 32 lack floors, 8 lack assessed value per unit. They are filled with the median inside the modeling pipeline, using training rows only.
- **Buildings with no violations (or complaints) in a year are absent from the API result.** We merge onto a full building x year grid and fill those counts with 0. 64.9% of building-years have zero violations and 55% have zero complaints.
- **Unmatched records.** Violation rows with a placeholder BBL of 0 (134 of about 1.59 million) and complaint rows with BBL 0 (339 of about 1.14 million) are dropped. About 55% of violation rows and 45% of complaint rows belong to buildings in our population; the rest are other building types.

### Limitations
- **Proxy population.** The 6+ units, pre-1974 rule is an approximation. Some included buildings may not be stabilized, and some stabilized buildings are excluded.
- **PLUTO is a single snapshot.** All PLUTO attributes, including **assessed value**, come from one release (26v3) and are applied to every year. Assessed value is therefore partly measured *after* the years being predicted, and building characteristics could have changed over time.
- **Live API data shifts slightly between pulls.** Violations and complaints are added and corrected after the fact. Re-running notebook 01 on another day gives slightly different counts (a re-pull during this project changed 77 building-year rows). The numbers in this README are from the December 15, 2026 pull.
- **2026 is annualized.** Violations run through mid-December 2026 (multiplied by 1.049 = 365/348 days) and complaints through December 15 (multiplied by 1.046 = 365/349 days). Late-entered records and seasonal patterns (for example heat season) make this an approximation. The most recent weeks may still be filling in.
- **Violations measure inspection activity as well as conditions.** A violation exists only if someone inspected. Complaints lead to inspections, so complaints and violations are linked by how the system works, not only by building conditions. The 2020 dip (about 101,000 violations versus about 128,000 in 2019) is consistent with fewer inspections during COVID; the target ranks buildings within each year to reduce this effect.
- **Model chosen on the test years.** We compared two candidate random forests (with and without complaint features) and kept the one with the higher lift at 10% on the test years. With only two candidates the bias is small, but the test-year numbers are slightly optimistic for the chosen model.
- **TabPFN numbers come from a separate Colab run.** They are not reproducible from the stored notebook outputs in this repo (the local run skips TabPFN), and the Colab run's other models differ from the local run only in the third decimal. TabPFN's license is non-commercial.
- **One implausible value.** One lot shows 1,490 complaints in 2026 on 6 recorded residential units (248 complaints per unit), likely a unit count that does not match the real building. We did not cap or remove it.
- **No causal claims.** Everything here is predictive and descriptive.

---

## 3. Models and Methods

### Target
`distress_next_year` = 1 if the building's Class B+C violations **per residential unit** in year *t+1* are in the **top 10% of that year's buildings**, else 0.
Ranking inside each year handles swings in inspection volume (for example the 2020 COVID drop).
Per-unit counts stop large buildings from dominating the list.

### Features (all measured in year *t*; nothing from *t+1*)
| Feature | Meaning |
|---|---|
| `viol_t`, `viol_t1`, `viol_change` | B+C violations in t, in t-1, and the change |
| `viol_per_unit` | B+C violations in t divided by residential units |
| `complaints_t`, `complaints_per_unit` | HPD complaints received in t, and per unit |
| `heat_t` | Heat / hot water complaints in t |
| `complaints_change` | Complaints in t minus complaints in t-1 |
| `units`, `floors` | Building size |
| `building_age` | Year t minus year built |
| `assess_per_unit` | Assessed value per unit (single 26v3 snapshot) |
| `bldgclass` | PLUTO building class (one-hot encoded; classes with fewer than 30 training rows are grouped as "infrequent") |

Complaints are counted as distinct complaint IDs (one complaint can list several problems).
Heat/hot water uses the `HEAT/HOT WATER` category, the only heat label used since 2018.

### Time-based split (never random)
| Set | Feature year *t* | Target year *t+1* | Rows |
|---|---|---|---:|
| Train | 2019-2021 | 2020-2022 | 54,462 |
| Test | 2022-2024 | 2023-2025 | 54,462 |
| Extra check | 2025 | 2026 (almost complete) | 18,154 |
| Live scoring for the app | 2026 (annualized) | 2027 | 18,154 |

### Models (notebook 03)
1. **Dummy baseline**: `DummyClassifier` (always predicts the majority class). For the top-10% comparison we use random scores.
2. **Persistence rule baseline**: rank buildings by violations per unit in year *t* and flag the top 10%. No learning. **Every model is judged against this rule.**
3. **Logistic regression** in a `Pipeline` with `make_column_transformer` (median imputation, `StandardScaler`, `OneHotEncoder`).
4. **Decision tree**, `max_depth` tuned with `GridSearchCV` (depths 2, 3, 4, 6, 8; ROC-AUC; folds hold out a whole year with `GroupKFold`). Best depth: 6.
5. **Random forest**: 200 trees, `min_samples_leaf=20`. The forest also powers the app.
6. **Random forest without complaint features**, kept as a comparison.
7. **TabPFN-3 (stretch)**: a pre-trained model for tables, in its own section of notebook 03. It was run by the team on **Google Colab (T4 GPU, `tabpfn` 10.4.0, TabPFN-3, full training set)** on the same train/test split. The notebook pins the TabPFN-3 version, and the section skips itself when there is no GPU token, so the stored outputs in this repo come from a local run without it. Its license is non-commercial, so the app uses the random forest, not TabPFN.

### How we evaluate
Because the target is "top 10%", every model is scored by **flagging its top 10% of predicted probabilities inside each test year**. That makes precision, recall and lift directly comparable.
- **Lift at 10%**: "if inspectors checked our top 10% riskiest buildings, they would catch X% of next year's distressed buildings", divided by the 10% you would catch at random.
- Because we flag exactly 10% of buildings and exactly 10% are positive, **precision and recall are (nearly) equal** in the tables below: the number of false positives equals the number of missed cases.
- **ROC-AUC** uses the full predicted probabilities. We also report the default 0.5-threshold results, but the top-10% flag is the main comparison.
- **Repeat vs first-time entrant recall.** We split positives into *repeat* (already top 10% in year *t*) and *first-time entrants* (not top 10% in year *t*) and report recall within each group.

### Live scoring and "top factors"
The final random forest is trained on all labelled rows (feature years 2019-2025) and scores every building from its annualized 2026 features to produce next-year (2027) risk. For each building the app lists up to 3 **top factors**: we replace one feature at a time with the typical (median) value and keep the features whose removal lowers the building's risk by at least 1 percentage point. These are associations the model uses, not causes.

---

## 4. Results and Interpretation

### Main results: test years (target years 2023-2025)
| Model | ROC-AUC | Precision (top 10%) | Recall (top 10%) | Lift at 10% | Flagged at 0.5 | Precision at 0.5 | Recall at 0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (random scores) | 0.503 | 0.102 | 0.102 | 1.02 | 0 | n/a | 0.000 |
| **Persistence rule** (baseline) | 0.803 | 0.464 | 0.463 | 4.63 | n/a | n/a | n/a |
| Logistic regression | 0.850 | 0.499 | 0.498 | 4.98 | 2,431 | 0.645 | 0.287 |
| Decision tree (depth 6) | 0.850 | 0.489 | 0.488 | 4.88 | 2,621 | 0.634 | 0.305 |
| **Random forest** | **0.861** | **0.504** | **0.503** | **5.03** | 2,548 | 0.655 | 0.306 |
| Random forest, no complaints | 0.846 | 0.493 | 0.492 | 4.92 | 2,315 | 0.650 | 0.276 |
| TabPFN-3 (Colab run) | 0.867 | 0.507 | 0.506 | 5.06 | n/a | n/a | n/a |

The TabPFN-3 row comes from the team's **Google Colab run** (T4 GPU, `tabpfn` 10.4.0, full training set). The other models' numbers in that Colab run differ from the local-run numbers shown here only in the third decimal. TabPFN is slightly ahead of the random forest on ROC-AUC and lift (0.867 vs 0.861, 5.06 vs 5.03), a difference small enough that we would not call it a clear win. It was not part of the model choice that powers the app, which uses the random forest (TabPFN's license is non-commercial).

**Lift at 10%.** Flagging the random forest's top 10% catches **50.3%** of next year's top-10% buildings, versus 46.3% for the persistence rule and about 10% at random. The learned models beat the persistence rule by about 3-4 percentage points of recall (TabPFN-3: 4.3): most of the predictive signal is already in this year's violations per unit.
At the default 0.5 threshold the models flag only 2,300-2,600 of 54,462 building-years and catch under a third of true cases, which is why the top-10% flag is the fairer comparison.

### With vs without complaint features (random forest)
| | ROC-AUC | Lift at 10% | Recall (top 10%) | Repeat recall | **First-time entrant recall** |
|---|---:|---:|---:|---:|---:|
| Without complaints | 0.846 | 4.92 | 49.2% | 92.1% | **12.2%** |
| With complaints | 0.861 | 5.03 | 50.3% | 91.2% | **15.1%** |

Complaints help a little, and the same direction holds in the 2026 check below. The gain is **modest**: complaints per unit and violations per unit are about equally related to next year's violations (rank correlations 0.57 and 0.56), so complaints largely repeat information the violations already carry. Because complaints lead to inspections, they are also not a fully independent early signal.
Among buildings that were *not* in the top 10% this year, the share entering the top 10% next year rises from about 3% with no complaints to 29% at 1 or more complaints per unit (a small group of about 1,900 building-years), so the signal is real, just not large enough to find most entrants.

### Repeat vs first-time entrants (test years)
Of 5,454 next-year top-10% buildings in the test years, **2,527 (46%) were repeats** and **2,927 (54%) were first-time entrants**.

| Model | Repeat recall | First-time entrant recall |
|---|---:|---:|
| Dummy (random scores) | 10.5% | 9.9% |
| Persistence rule | 100.0% | 0.0% |
| Logistic regression | 89.0% | 16.0% |
| Decision tree | 85.8% | 16.9% |
| Random forest | 91.2% | 15.1% |
| Random forest, no complaints | 92.1% | 12.2% |
| TabPFN-3 (Colab run) | 90.3% | 16.3% |

The forest's edge over the persistence rule (roughly 215 more buildings over three years) comes from entrants it picks up with the slots it does not spend on repeats (about 440 entrants caught, about 220 repeats given up).
**But more than 80% of first-time entrants are still missed** (about 85% for the random forest, about 84% for TabPFN-3). The models do better than chance on this group (15-17% versus about 10%), and not nearly well enough to call this an early-warning system for buildings that have not yet shown trouble.

### Extra check: 2025 features -> 2026 outcomes
Every model is retrained on feature years 2019-2024 (targets through 2025) and scored on what actually happened in 2026. 2026 is nearly but not fully complete, so treat this as a sanity check, not an independent final result.

| Model | ROC-AUC | Precision (top 10%) | Recall (top 10%) | Lift at 10% | First-time entrant recall |
|---|---:|---:|---:|---:|---:|
| Dummy (random scores) | 0.496 | 0.103 | 0.103 | 1.03 | n/a |
| **Persistence rule** | 0.807 | 0.453 | 0.452 | 4.52 | 0.0% |
| Logistic regression | 0.848 | 0.489 | 0.487 | 4.88 | not computed |
| Decision tree | 0.858 | 0.500 | 0.499 | 4.99 | not computed |
| **Random forest** | **0.865** | **0.501** | **0.500** | **5.00** | **17.4%** |
| Random forest, no complaints | 0.849 | 0.482 | 0.481 | 4.81 | 13.6% |

TabPFN-3 was not run on this check. The ranking of the other models matches the test years. In the app, the "2026 check" toggle shows these predictions against what happened.

### What drives risk (plain language; associations, not causes)
- **Random forest importance.** Violations per unit (0.24) and complaints per unit (0.18) lead, followed by violations this year (0.14), violations last year (0.10), complaints this year (0.08) and the change in violations (0.07). The four complaint features together carry about a third of the importance. Size and assessed value matter less (about 0.035 each).
- **Logistic regression** (standardized coefficients). More complaints (+0.66 this year, +0.52 per unit) and more violations per unit (+0.46) go with higher next-year risk. More units has the largest negative coefficient (-1.07): holding per-unit measures fixed, larger buildings are *less* likely to be flagged. Heat/hot water complaints are a subset of total complaints, so their negative coefficient (-0.61) should be read together with total complaints, not on its own.
- **Decision tree.** The first split is on violations per unit; in both branches the next split is on complaints per unit. The only leaves leaning toward "top 10% next year" have high violations per unit *and* high complaints per unit.
- **Live scores for 2027.** The average predicted risk is 0.112, a little above the 0.10 target rate, because 2026 complaint volume in our buildings is up about 16% on 2025 and sits above what the model trained on. Risk *percentiles*, which the app shows, are unaffected.

---

## 5. Conclusion and Next Steps

**Conclusion.** Public violation and complaint data can rank Brooklyn's older multifamily buildings well enough that checking the top 10% would find about half of next year's most distressed buildings, 5 times better than chance and a few points better than "last year's worst buildings". The honest limit is early warning: more than half of next year's distressed buildings are new to the top 10%, and even with complaint data our models miss about 85% of them. The 2026 check agrees with the test-year results. The data cannot say *why* buildings fall into distress, and nothing here speaks to any owner's conduct.

**Next steps**
1. **Use the official building list.** Replace the 6+ units, pre-1974 proxy with the official registered rent-stabilized building list (Rent Guidelines Board / DHCR data) to fix the population.
2. **Add features aimed at first-time entrants.** ACRIS records (sales and refinancing) and owner portfolio size (how many buildings an owner holds) could signal change before violations appear.
3. **TabPFN-4** once its open weights are released.
4. **Citywide expansion.** Extend from Brooklyn to all five boroughs.

---

## How to run

### Set up
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**macOS note (SSL certificates).** With a python.org Python on macOS you may see `CERTIFICATE_VERIFY_FAILED` when reading from NYC Open Data or GitHub. Either run the "Install Certificates.command" file that comes with your Python, or point Python at the `certifi` bundle (installed by `requirements.txt`) before starting Jupyter or Streamlit:
```bash
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
```

### Notebooks
```bash
jupyter notebook
```
- `notebooks/01_build_data.ipynb` pulls the NYC Open Data APIs and writes `data/brooklyn_buildings.csv`. **It takes about 20 minutes** because the aggregation queries are slow on the server, and it only needs to be run once. Re-running it gives slightly different numbers (see Limitations).
- `notebooks/02_eda.ipynb` and `notebooks/03_modeling.ipynb` read the saved CSV from its raw GitHub URL and run in well under a minute each. They also work in Colab (badges above). When 03 is run from a clone of this repo it rewrites `data/predictions_latest.csv` and `data/predictions_2026_check.csv`; on Colab it skips saving.
- TabPFN-3 (section 7 of notebook 03) was run on a Colab T4 GPU. To reproduce it: use a Colab GPU runtime, add the secret `TABPFN_TOKEN`, and run `pip install tabpfn`. Never paste the token into the notebook or commit it. Locally the section skips itself.

### App
```bash
streamlit run app/streamlit_app.py
```
The app reads `data/predictions_latest.csv` (and `data/predictions_2026_check.csv` only when the "2026 check" toggle is on). It can be deployed on Streamlit Community Cloud with `app/streamlit_app.py` as the main file.

### Repository contents
```
data/brooklyn_buildings.csv       one row per building-year (built by notebook 01)
data/predictions_latest.csv       2027 risk scores used by the app
data/predictions_2026_check.csv   2025 -> 2026 predictions vs what happened
notebooks/01_build_data.ipynb     pulls the APIs and builds the CSV (run once)
notebooks/02_eda.ipynb            exploratory analysis
notebooks/03_modeling.ipynb       models, evaluation, predictions
app/streamlit_app.py              Streamlit + pydeck map
requirements.txt
```
