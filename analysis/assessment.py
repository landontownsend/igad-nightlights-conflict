"""
Assessment: how much local economic activity, seen as night light, is lost after a
new armed conflict breaks out, and how long it takes to come back.

The predictive models asked whether lights warn BEFORE fighting. This asks what
lights show AFTER it starts, using the same 143 new outbreaks.

Method (an event study with a comparison group):
1. For each outbreak in locality i at month t0, compare each month's light with the
   locality's own usual level: the median of the same calendar month in the 3 years
   before t0 (before the fighting), as a log ratio with a constant of 10.
2. Smooth it with a centred 3-month median, so one month of fire or cloud cannot drive it.
3. Do the same for comparison localities: same country, no battle deaths from 12 months
   before to 24 months after t0, and measured against their own usual level before t0.
4. Damage = the outbreak locality's change minus the median change of its comparison
   group, month by month from 12 months before to 24 months after.

Writes results/assessment/:
  event_curve.csv     average damage by month around the outbreak, with 95% intervals
  events.csv          one row per outbreak: first- and second-year damage, and whether
                      the loss is larger than quiet places show by chance
  placebo.csv         the same measure for 1,000 made-up outbreaks in quiet places
  damage_by_size.csv  damage by how deadly the fighting was
  localities.csv      one row per locality: worst damage after any outbreak (for the map)
  summary.json        the headline numbers

Run from the repository root:  python -m analysis.assessment
"""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

LIGHTS = "data/interim/lights/lights_*.csv"
DATA = Path("data/processed/igad_locality_month.parquet")
OUT = Path("results/assessment")
C = 10                      # constant added before the log ratio, as in the dataset
PRE, POST = 12, 24          # months shown before and after each outbreak
SEED = 735
PLACEBO_DRAWS = 1000


def month_index(year, month):
    return (np.asarray(year) - 2012) * 12 + np.asarray(month) - 1


def light_grid():
    """Monthly light for every locality, 2012 to 2025 (missing where clouds hid it)."""
    lights = pd.concat([pd.read_csv(f) for f in glob.glob(LIGHTS)], ignore_index=True)
    share = lights["valid_px"] / lights["land_px"]
    lights["light"] = np.where(share >= 0.5, lights["lit_sum"] / share, np.nan)
    lights["t"] = month_index(lights["year"], lights["month"])
    grid = lights.pivot_table(index="locality_id", columns="t", values="light")
    return grid.reindex(columns=range(14 * 12))


def change_vs_usual(values, t0):
    """
    Log ratio of each month's light to the usual level for that calendar month,
    where usual = median of the same month in the 3 years before t0. values: (n, months).
    Then a centred 3-month median. Returns (n, PRE + POST + 1) for months t0-PRE..t0+POST.
    """
    n, months = values.shape
    usual = np.full((n, 12), np.nan)
    for m in range(12):
        past = [t0 - 12 * y + ((m - t0) % 12) - 12 for y in range(0, 3)]
        past = [t for t in past if 0 <= t < t0]
        if past:
            with np.errstate(all="ignore"):
                usual[:, m] = np.nanmedian(values[:, past], axis=1)
    ratio = np.full((n, months), np.nan)
    for t in range(months):
        with np.errstate(all="ignore"):
            ratio[:, t] = np.log((values[:, t] + C) / (usual[:, t % 12] + C))
    smooth = np.full_like(ratio, np.nan)
    for t in range(1, months - 1):
        with np.errstate(all="ignore"):
            smooth[:, t] = np.nanmedian(ratio[:, t - 1:t + 2], axis=1)
    cols = range(t0 - PRE, t0 + POST + 1)
    out = np.full((n, len(cols)), np.nan)
    for j, t in enumerate(cols):
        if 1 <= t < months - 1:
            out[:, j] = smooth[:, t]
    return out


def year_means(effect):
    """Average damage in the first year (months 0 to 11) and second year (12 to 23)."""
    after = effect[PRE:]
    y1 = np.nanmean(after[:12]) if np.isfinite(after[:12]).sum() >= 6 else np.nan
    y2 = np.nanmean(after[12:24]) if np.isfinite(after[12:24]).sum() >= 6 else np.nan
    return y1, y2


def pct(x):
    return (np.exp(x) - 1) * 100


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid = light_grid()
    d = pd.read_parquet(DATA)
    d["t"] = month_index(d["year"], d["month"])
    deaths = d.pivot_table(index="locality_id", columns="t", values="battle_deaths").reindex(
        index=grid.index, columns=grid.columns).fillna(0).to_numpy()
    info = d.drop_duplicates("locality_id").set_index("locality_id")[["locality_name", "country"]]
    ids = grid.index.to_numpy()
    values = grid.to_numpy()
    country = info.loc[ids, "country"].to_numpy()
    last_t = grid.columns.max()
    offsets = np.arange(-PRE, POST + 1)

    def quiet_places(t0, iso):
        lo, hi = max(t0 - PRE, 0), min(t0 + POST, last_t)
        return (deaths[:, lo:hi + 1].sum(axis=1) == 0) & (country == iso)

    def effect_for(i, t0, quiet):
        quiet = quiet.copy()
        quiet[i] = False
        own = change_vs_usual(values[[i]], t0)[0]
        with np.errstate(all="ignore"):
            return own - np.nanmedian(change_vs_usual(values[quiet], t0), axis=0)

    outbreaks = d[d["new_outbreak"] == 1]

    # Placebo: made-up outbreaks in quiet places, at the dates and in the countries of
    # real ones. Their spread shows how much light moves by chance.
    rng = np.random.default_rng(SEED)
    placebo = []
    while len(placebo) < PLACEBO_DRAWS:
        ev = outbreaks.iloc[rng.integers(len(outbreaks))]
        t0 = int(ev["t"])
        quiet = quiet_places(t0, ev["country"])
        if quiet.sum() < 4:
            continue
        i = int(rng.choice(np.flatnonzero(quiet)))
        y1, y2 = year_means(effect_for(i, t0, quiet))
        placebo.append({"locality_id": ids[i], "t0": t0, "year1": y1, "year2": y2})
    placebo = pd.DataFrame(placebo)
    placebo.round(4).to_csv(OUT / "placebo.csv", index=False)
    cut_y1 = np.nanpercentile(placebo["year1"], 5)     # a loss quiet places show only 5% of the time
    cut_y2 = np.nanpercentile(placebo["year2"], 5)

    events, curves = [], []
    for _, ev in outbreaks.iterrows():
        t0 = int(ev["t"])
        i = int(np.flatnonzero(ids == ev["locality_id"])[0])
        quiet = quiet_places(t0, ev["country"])
        if quiet.sum() < 3:
            continue
        effect = effect_for(i, t0, quiet)
        curves.append(effect)
        y1, y2 = year_means(effect)
        events.append({
            "locality_id": ev["locality_id"], "locality_name": str(ev["locality_name"]).strip(),
            "country": ev["country"], "year": int(ev["year"]), "month": int(ev["month"]),
            "battle_deaths_first_month": int(ev["battle_deaths"]),
            "battle_deaths_first_year": int(deaths[i, t0:t0 + 12].sum()),
            "comparison_localities": int(quiet.sum()) - 1,
            "damage_year1_pct": pct(y1), "damage_year2_pct": pct(y2),
            "clearly_damaged": bool(np.isfinite(y1) and y1 < cut_y1),
            "still_clearly_damaged_year2": bool(np.isfinite(y2) and y2 < cut_y2),
            "year2_observed": bool(np.isfinite(y2)),
        })
    curves = np.array(curves)
    ev = pd.DataFrame(events)
    ev.round(2).to_csv(OUT / "events.csv", index=False)

    # Average damage by month, with a bootstrap over outbreaks
    boot = []
    for _ in range(2000):
        pick = rng.integers(0, len(curves), len(curves))
        with np.errstate(all="ignore"):
            boot.append(np.nanmean(curves[pick], axis=0))
    boot = np.array(boot)
    with np.errstate(all="ignore"):
        curve = pd.DataFrame({
            "month_from_outbreak": offsets,
            "mean_change_pct": pct(np.nanmean(curves, axis=0)),
            "low_pct": pct(np.nanpercentile(boot, 2.5, axis=0)),
            "high_pct": pct(np.nanpercentile(boot, 97.5, axis=0)),
            "outbreaks_measured": np.isfinite(curves).sum(axis=0)})
    curve.round(2).to_csv(OUT / "event_curve.csv", index=False)

    bins = [25, 100, 500, np.inf]
    ev["size"] = pd.cut(ev["battle_deaths_first_year"], bins, right=False,
                        labels=["25 to 99 deaths", "100 to 499 deaths", "500 or more deaths"])
    by_size = ev.groupby("size", observed=True).agg(
        outbreaks=("damage_year1_pct", "size"),
        median_damage_year1_pct=("damage_year1_pct", "median"),
        clearly_damaged=("clearly_damaged", "sum")).reset_index()
    by_size["share_clearly_damaged"] = by_size["clearly_damaged"] / by_size["outbreaks"]
    by_size.round(3).to_csv(OUT / "damage_by_size.csv", index=False)

    worst = ev.sort_values("damage_year1_pct").drop_duplicates("locality_id")
    worst[["locality_id", "locality_name", "country", "year", "month", "battle_deaths_first_year",
           "damage_year1_pct", "damage_year2_pct", "clearly_damaged", "still_clearly_damaged_year2"]].round(2).to_csv(
        OUT / "localities.csv", index=False)

    with np.errstate(all="ignore"):
        pre = pct(np.nanmean(curves[:, :PRE]))
        post = pct(np.nanmean(curves[:, PRE:PRE + 24]))
        boot_post = [pct(np.nanmean(curves[rng.integers(0, len(curves), len(curves))][:, PRE:PRE + 24]))
                     for _ in range(2000)]
    damaged = ev[ev["clearly_damaged"]]
    seen2 = damaged[damaged["year2_observed"]]
    summary = {
        "outbreaks_assessed": int(len(ev)),
        "comparison": "same-country localities with no battle deaths from 12 months before to 24 after",
        "average_change_pct_12_months_before": round(float(pre), 1),
        "average_change_pct_24_months_after": round(float(post), 1),
        "average_change_pct_24_months_after_95pct_interval": [round(float(np.percentile(boot_post, 2.5)), 1),
                                                              round(float(np.percentile(boot_post, 97.5)), 1)],
        "median_damage_year1_pct": round(float(ev["damage_year1_pct"].median()), 1),
        "placebo_year1_cutoff_pct": round(float(pct(cut_y1)), 1),
        "clearly_damaged": int(damaged.shape[0]),
        "clearly_damaged_share": round(float(ev["clearly_damaged"].mean()), 3),
        "clearly_damaged_share_expected_by_chance": 0.05,
        "clearly_damaged_with_year2_observed": int(len(seen2)),
        "still_clearly_damaged_in_year2": int(seen2["still_clearly_damaged_year2"].sum()),
        "median_year2_damage_pct_of_clearly_damaged": round(float(seen2["damage_year2_pct"].median()), 1) if len(seen2) else None,
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(by_size.round(3).to_string(index=False))
    print(ev.sort_values("damage_year1_pct").head(15)[
        ["locality_name", "country", "year", "month", "battle_deaths_first_year",
         "damage_year1_pct", "damage_year2_pct", "clearly_damaged", "still_clearly_damaged_year2"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
