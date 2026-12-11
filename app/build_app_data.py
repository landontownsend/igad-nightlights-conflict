"""
Builds the small data files the Streamlit app reads, from the full results.
Run from the repository root after the pipeline and analyses:

    python -m pipeline.build
    python -m analysis.models
    python -m analysis.assessment
    python app/build_app_data.py

Writes app/data/ (a few MB, committed so the app needs no geospatial libraries):
  localities.geojson   simplified locality outlines
  lights.parquet       monthly light, usual level and fighting for every locality
  predictions.parquet  out-of-sample risk scores, 2022 to 2025, for three signals
  scorecard.csv        test-year scores for each signal
  assessment/          copies of the damage and recovery results
"""

import glob
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

OUT = Path("app/data")
SIGNALS = {  # app label: (model, version) from analysis/models.py
    "Night lights": ("gradient_boosting", "lights_only"),
    "Lights + usual brightness": ("logistic", "lights_plus_level"),
    "Past violence (reference)": ("logistic", "baseline"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Outlines, simplified to about 1 km so the map loads quickly
    loc = gpd.read_file("data/interim/localities.gpkg")[["locality_id", "locality_name", "country", "geometry"]]
    loc["locality_name"] = loc["locality_name"].str.strip()
    # A few names are stored in capitals (e.g. "GEDWEIN"); show them as "Gedwein"
    caps = loc["locality_name"].str.isupper()
    loc.loc[caps, "locality_name"] = loc.loc[caps, "locality_name"].str.title()

    # One point inside each locality, used for the outbreak dots and the name lookup
    inside = loc.geometry.representative_point()
    pts = loc[["locality_id", "locality_name", "country"]].assign(lon=inside.x.round(4), lat=inside.y.round(4))
    pts.to_csv(OUT / "points.csv", index=False)

    loc["geometry"] = loc.geometry.simplify(0.01, preserve_topology=True)
    loc.to_file(OUT / "localities.geojson", driver="GeoJSON", COORDINATE_PRECISION=3)

    # Monthly light against its usual level (median of the same month in the previous 3 years)
    lights = pd.concat([pd.read_csv(f) for f in glob.glob("data/interim/lights/lights_*.csv")], ignore_index=True)
    share = lights["valid_px"] / lights["land_px"]
    lights["light"] = np.where(share >= 0.5, lights["lit_sum"] / share, np.nan)
    lights = lights.sort_values(["locality_id", "year", "month"])
    usual = []
    for _, g in lights.groupby("locality_id"):
        s = g.set_index(["year", "month"])["light"]
        u = [np.nanmedian([s.get((y - k, m), np.nan) for k in (1, 2, 3)]) if any(
            np.isfinite(s.get((y - k, m), np.nan)) for k in (1, 2, 3)) else np.nan for y, m in s.index]
        usual.extend(u)
    lights["usual"] = usual
    d = pd.read_parquet("data/processed/igad_locality_month.parquet")[
        ["locality_id", "year", "month", "battle_deaths", "new_outbreak"]]
    lights = lights.merge(d, on=["locality_id", "year", "month"], how="left")
    lights["date"] = pd.to_datetime(dict(year=lights["year"], month=lights["month"], day=1))
    lights[["locality_id", "date", "light", "usual", "battle_deaths", "new_outbreak"]].round(1).to_parquet(
        OUT / "lights.parquet", index=False)

    # Out-of-sample risk scores for the three signals (3-month window, test years)
    p = pd.read_parquet("results/predictions.parquet")
    p = p[(p["test"] == "2022-2025") & (p["window"] == 3)]
    keep = []
    for label, (model, version) in SIGNALS.items():
        q = p[(p["model"] == model) & (p["version"] == version)].copy()
        q["signal"] = label
        q["rank_pct"] = q.groupby(["year", "month"])["risk"].rank(pct=True, ascending=False)
        keep.append(q[["signal", "locality_id", "year", "month", "risk", "rank_pct", "y"]])
    pd.concat(keep).to_parquet(OUT / "predictions.parquet", index=False)

    m = pd.read_csv("results/metrics.csv")
    m = m[(m["test"] == "2022-2025") & (m["window"] == 3)]
    rows = []
    for label, (model, version) in SIGNALS.items():
        r = m[(m["model"] == model) & (m["version"] == version)].iloc[0]
        rows.append({"signal": label, "roc_auc": r["roc_auc"], "recall_top10": r["recall_top10"]})
    pd.DataFrame(rows).round(3).to_csv(OUT / "scorecard.csv", index=False)

    dest = OUT / "assessment"
    dest.mkdir(exist_ok=True)
    for f in ["event_curve.csv", "events.csv", "damage_by_size.csv", "localities.csv", "summary.json"]:
        shutil.copy(Path("results/assessment") / f, dest / f)
    for f in OUT.rglob("*"):
        if f.is_file():
            print(f"{f}: {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
