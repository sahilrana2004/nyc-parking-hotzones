# NYC Parking Hotzones

Machine learning and geospatial analysis of NYC parking violations, built on live NYC Open Data.

Two deliverables:

1. **Violation-type classifier** — predicts which of 13 violation types a ticket is (street cleaning, fire hydrant, expired meter, etc.) from when/where/what features: hour of day, weekday, precinct, county, vehicle make/body/age, plate type, issuing agency. **58.9% accuracy / 0.47 macro F1** on a held-out test set, against a 19.9% majority-class baseline.
2. **Hot/cold zone heatmap** — interactive choropleth of NYC police precincts colored by ticketing intensity, with per-precinct tooltips showing ticket volume, most common violation, and peak enforcement hour.

## Data

All pulled at runtime from [NYC Open Data](https://opendata.cityofnewyork.us/) (no API key required):

- [Parking Violations Issued — Fiscal Year 2026](https://data.cityofnewyork.us/City-Government/Parking-Violations-Issued-Fiscal-Year-2026/pvqr-7yc4) (`pvqr-7yc4`) — 200k rows sampled via the Socrata API
- [DOF Parking Violation Codes](https://data.cityofnewyork.us/Transportation/DOF-Parking-Violation-Codes/ncbg-6agr) (`ncbg-6agr`) — official code → description lookup
- [Police Precincts](https://data.cityofnewyork.us/Public-Safety/Police-Precincts/y76i-bdw7) (`y76i-bdw7`) — precinct boundary polygons (GeoJSON)

## Run it

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python fetch_data.py    # downloads 200k violations -> data/violations.csv
.venv\Scripts\python train.py         # trains classifier, prints metrics, saves plots/
.venv\Scripts\python heatmap.py       # builds parking_heatmap.html
```

## How it works

**`train.py`** — feature engineering on raw strings (parses `0723A`-style ticket times into hours, derives vehicle age, buckets high-cardinality makes/body-types into top-N + other), then trains a `HistGradientBoostingClassifier` using scikit-learn's native pandas categorical support. Evaluated against a majority-class `DummyClassifier`; outputs a classification report, row-normalized confusion matrix, and permutation feature importance.

**`heatmap.py`** — aggregates tickets per precinct, joins onto precinct boundary GeoJSON, and renders a folium (Leaflet) choropleth on a percentile color scale (blue = cold, red = hot).

## Findings

- Precinct 19 (Upper East Side) is the hottest zone (~3k tickets in the sample, peaking 9am, dominated by meter-receipt violations); Precinct 22 (Central Park) is the coldest with 4.
- Camera violations (school-zone speed, red light, bus lane) are the easiest classes to predict — they're issued by specific agencies at fixed locations. The no-standing/no-parking variants are hardest to separate without street-level location features.
- Data-quality handling that mattered: ~2/3 of tickets are camera violations carrying `violation_precinct = 0` (no precinct attribution), and the raw data contains precinct codes that don't exist — both filtered against the authoritative boundary file before mapping.
