import json
from pathlib import Path

import branca.colormap as cm
import folium
import pandas as pd

from train import DATA, code_names, parse_time

PRECINCTS = Path(__file__).parent / "data" / "precincts.geojson"
PRECINCTS_URL = "https://data.cityofnewyork.us/resource/y76i-bdw7.geojson?$limit=100"
OUT = Path(__file__).parent / "parking_heatmap.html"


def load_precinct_geojson():
    if not PRECINCTS.exists():
        import requests

        PRECINCTS.write_text(
            requests.get(PRECINCTS_URL, timeout=120).text, encoding="utf-8"
        )
    return json.loads(PRECINCTS.read_text(encoding="utf-8"))


def precinct_stats(valid_precincts):
    names = code_names()
    df = pd.read_csv(DATA, dtype=str)
    df["precinct"] = pd.to_numeric(df["violation_precinct"], errors="coerce")
    df["hour"] = df["violation_time"].map(parse_time)
    df["violation"] = df["violation_code"].str.lstrip("0").map(
        lambda c: names.get(c, f"code {c}")
    )

    # Precinct 0 = camera/automated violations (speed, red light, bus lane) with
    # no precinct attribution; a handful of rows carry precinct codes that don't exist
    df = df[df["precinct"].isin(valid_precincts)]
    print(f"{len(df):,} of 200,000 tickets mapped to real precincts (rest are mostly camera violations)")

    stats = df.groupby("precinct").agg(
        tickets=("violation", "size"),
        top_violation=("violation", lambda s: s.mode().iloc[0]),
        peak_hour=("hour", lambda s: int(s.mode().iloc[0])),
    )
    stats["percentile"] = stats["tickets"].rank(pct=True).mul(100).round(0)
    return stats


def main():
    geo = load_precinct_geojson()
    valid = {float(f["properties"]["precinct"]) for f in geo["features"]}
    stats = precinct_stats(valid)

    for feat in geo["features"]:
        p = feat["properties"]
        pid = float(p["precinct"])
        if pid in stats.index:
            s = stats.loc[pid]
            p.update(
                tickets=int(s["tickets"]),
                top_violation=s["top_violation"],
                peak_hour=f"{int(s['peak_hour']):02d}:00",
                percentile=int(s["percentile"]),
            )
        else:
            p.update(tickets=0, top_violation="n/a", peak_hour="n/a", percentile=0)
        p["label"] = f"Precinct {p['precinct']}"

    colormap = cm.LinearColormap(
        ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"],
        vmin=0,
        vmax=100,
        caption="Ticket volume percentile (blue = cold, red = hot)",
    )

    m = folium.Map(location=[40.71, -73.94], zoom_start=11, tiles="cartodbpositron")
    folium.GeoJson(
        geo,
        style_function=lambda f: {
            "fillColor": colormap(f["properties"]["percentile"]),
            "fillOpacity": 0.65,
            "color": "#555",
            "weight": 1,
        },
        highlight_function=lambda f: {"weight": 3, "color": "#000"},
        tooltip=folium.GeoJsonTooltip(
            fields=["label", "tickets", "top_violation", "peak_hour", "percentile"],
            aliases=["", "Tickets", "Top violation", "Peak hour", "Percentile"],
        ),
    ).add_to(m)
    colormap.add_to(m)
    m.save(OUT)

    hot = stats.nlargest(5, "tickets")
    cold = stats.nsmallest(5, "tickets")
    print("\nhottest precincts:")
    print(hot.to_string())
    print("\ncoldest precincts:")
    print(cold.to_string())
    print(f"\nmap -> {OUT}")


if __name__ == "__main__":
    main()
