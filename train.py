from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent / "data" / "violations.csv"
CODES = Path(__file__).parent / "data" / "violation_codes.csv"
PLOTS = Path(__file__).parent / "plots"

# DOF Parking Violation Codes lookup (code -> definition)
CODES_URL = "https://data.cityofnewyork.us/resource/ncbg-6agr.json?$limit=200"
TOP_CLASSES = 12  # everything else becomes "other"
TOP_MAKES = 25


def parse_time(t):
    # Format is like "0723A" / "1145P"; 12A -> 0, 12P -> 12
    t = str(t)
    if len(t) < 5 or not t[:2].isdigit():
        return np.nan
    hour, ampm = int(t[:2]), t[4].upper()
    if hour == 12:
        hour = 0
    if ampm == "P":
        hour += 12
    return hour if 0 <= hour <= 23 else np.nan


def code_names():
    if not CODES.exists():
        import requests

        codes = pd.DataFrame(requests.get(CODES_URL, timeout=60).json())
        codes.to_csv(CODES, index=False)
    codes = pd.read_csv(CODES, dtype=str)
    return dict(zip(codes["code"], codes["definition"].str.lower()))


def load_features():
    df = pd.read_csv(DATA, dtype=str)
    print(f"loaded {len(df):,} rows")

    issued = pd.to_datetime(df["issue_date"], errors="coerce")
    vehicle_year = pd.to_numeric(df["vehicle_year"], errors="coerce")
    vehicle_age = (issued.dt.year - vehicle_year).clip(0, 50)
    vehicle_age[(vehicle_year == 0) | vehicle_year.isna()] = np.nan

    names = code_names()
    code = df["violation_code"].str.lstrip("0")
    label = code.map(lambda c: names.get(c, f"code {c}"))
    top = label.value_counts().head(TOP_CLASSES).index
    label = label.where(label.isin(top), "other")

    make = df["vehicle_make"].str.strip().str.upper()
    top_makes = make.value_counts().head(TOP_MAKES).index
    make = make.where(make.isin(top_makes), "OTHER")

    body = df["vehicle_body_type"].str.strip().str.upper()
    top_bodies = body.value_counts().head(30).index
    body = body.where(body.isin(top_bodies), "OTHER")

    X = pd.DataFrame(
        {
            "hour": df["violation_time"].map(parse_time),
            "weekday": issued.dt.day_name().astype("category"),
            "month": issued.dt.month,
            "county": df["violation_county"].fillna("NA").astype("category"),
            "precinct": df["violation_precinct"].fillna("NA").astype("category"),
            "body_type": body.fillna("NA").astype("category"),
            "make": make.fillna("OTHER").astype("category"),
            "plate_type": df["plate_type"].fillna("NA").astype("category"),
            "reg_state": df["registration_state"].fillna("NA").astype("category"),
            "agency": df["issuing_agency"].fillna("NA").astype("category"),
            "vehicle_age": vehicle_age,
        }
    )
    return X, label


def eda(X, y):
    PLOTS.mkdir(exist_ok=True)
    print("\n--- class distribution ---")
    print(y.value_counts(normalize=True).round(3).to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    y.value_counts().plot.barh(ax=ax)
    ax.set_title("Violation type distribution")
    fig.tight_layout()
    fig.savefig(PLOTS / "class_distribution.png", dpi=120)

    fig, ax = plt.subplots(figsize=(9, 4))
    X["hour"].value_counts().sort_index().plot.bar(ax=ax)
    ax.set_title("Tickets by hour of day")
    fig.tight_layout()
    fig.savefig(PLOTS / "tickets_by_hour.png", dpi=120)
    plt.close("all")


def main():
    X, y = load_features()
    eda(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    base_acc = accuracy_score(y_test, dummy.predict(X_test))
    print(f"\nbaseline (majority class) accuracy: {base_acc:.3f}")

    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        max_iter=300,
        learning_rate=0.1,
        early_stopping=True,
        random_state=42,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"model accuracy: {accuracy_score(y_test, pred):.3f}")
    print(f"model macro F1: {f1_score(y_test, pred, average='macro'):.3f}")
    print("\n--- classification report ---")
    print(classification_report(y_test, pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, ax=ax, xticks_rotation=60, normalize="true", values_format=".2f"
    )
    ax.set_title("Confusion matrix (row-normalized)")
    fig.tight_layout()
    fig.savefig(PLOTS / "confusion_matrix.png", dpi=120)

    sample = np.random.RandomState(0).choice(len(X_test), 5000, replace=False)
    imp = permutation_importance(
        model, X_test.iloc[sample], y_test.iloc[sample], n_repeats=3, random_state=0
    )
    order = imp.importances_mean.argsort()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(X.columns[order], imp.importances_mean[order])
    ax.set_title("Permutation importance (accuracy drop)")
    fig.tight_layout()
    fig.savefig(PLOTS / "feature_importance.png", dpi=120)
    plt.close("all")
    print(f"\nplots saved to {PLOTS}")


if __name__ == "__main__":
    main()
