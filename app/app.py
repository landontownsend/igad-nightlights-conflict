"""
When the Lights Go Out: night lights and armed conflict in East Africa.

Two views of the same data:
  Predict  can falling night lights warn where new conflict will break out?
  Assess   how much light, and economic life, is lost after it does?

Run from the repository root:  streamlit run app/app.py
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import pydeck as pdk
import numpy as np
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
COUNTRIES = {"SDN": "Sudan", "SSD": "South Sudan", "ETH": "Ethiopia", "SOM": "Somalia",
             "KEN": "Kenya", "UGA": "Uganda", "DJI": "Djibouti"}
AMBER, BLUE, INK, MUTED, PANEL, BG = "#F2B13C", "#6C9BE8", "#E9EDF3", "#93A1B5", "#141E31", "#0B1220"
REPO = "https://github.com/landontownsend/igad-nightlights-conflict"

st.set_page_config(page_title="When the Lights Go Out", page_icon="🌍", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3, .big {{ font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 4rem; max-width: 1320px; }}
.eyebrow {{ color: {AMBER}; font-size: 0.8rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 0.2rem; }}
.hero {{ font-family: 'Space Grotesk', sans-serif !important; font-size: 3.2rem !important; font-weight: 700; line-height: 1.05; color: {INK}; margin: 0; }}
.sub {{ color: {MUTED}; font-size: 1.08rem; max-width: 900px; margin-top: 0.6rem; }}
.card {{ background: {PANEL}; border: 1px solid #22304A; border-radius: 14px; padding: 18px 20px; height: 100%; }}
.card .n {{ font-family: 'Space Grotesk', sans-serif; font-size: 2.3rem; font-weight: 700; color: {AMBER}; line-height: 1; }}
.card .l {{ color: {INK}; font-size: 0.95rem; margin-top: 0.45rem; }}
.card .s {{ color: {MUTED}; font-size: 0.82rem; margin-top: 0.25rem; }}
.verdict {{ border-left: 4px solid {AMBER}; background: {PANEL}; padding: 14px 18px; border-radius: 0 12px 12px 0; color: {INK}; margin: 0.6rem 0 1rem; }}
.foot {{ color: {MUTED}; font-size: 0.82rem; border-top: 1px solid #22304A; padding-top: 14px; margin-top: 28px; }}
a {{ color: {AMBER} !important; }}
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

@st.cache_data
def load():
    geo = json.loads((DATA / "localities.geojson").read_text())
    points = pd.read_csv(DATA / "points.csv")
    points["country_name"] = points["country"].map(COUNTRIES)
    lights = pd.read_parquet(DATA / "lights.parquet")
    preds = pd.read_parquet(DATA / "predictions.parquet")
    preds["date"] = pd.to_datetime(dict(year=preds["year"], month=preds["month"], day=1))
    score = pd.read_csv(DATA / "scorecard.csv")
    a = DATA / "assessment"
    curve = pd.read_csv(a / "event_curve.csv")
    events = pd.read_csv(a / "events.csv")
    by_size = pd.read_csv(a / "damage_by_size.csv")
    worst = pd.read_csv(a / "localities.csv")
    summary = json.loads((a / "summary.json").read_text())
    return geo, points, lights, preds, score, curve, events, by_size, worst, summary


geo, points, lights, preds, score, curve, events, by_size, worst, summary = load()


def card(col, number, label, note=""):
    col.markdown(f'<div class="card"><div class="n">{number}</div><div class="l">{label}</div>'
                 f'<div class="s">{note}</div></div>', unsafe_allow_html=True)


def style(fig, height=420):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      font=dict(family="Inter, sans-serif", color=INK, size=13),
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(gridcolor="#1E2A40", zerolinecolor="#2A3A57")
    fig.update_yaxes(gridcolor="#1E2A40", zerolinecolor="#2A3A57")
    return fig


def hex_rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def colour(v, stops):
    """Interpolate a colour for value v from [(value, hex), ...] stops."""
    if pd.isna(v):
        return [0, 0, 0, 0]
    vals = [a for a, _ in stops]
    v = min(max(v, vals[0]), vals[-1])
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if a <= v <= b:
            t = 0 if b == a else (v - a) / (b - a)
            return [round(x + (y - x) * t) for x, y in zip(hex_rgb(ca), hex_rgb(cb))] + [230]
    return hex_rgb(stops[-1][1]) + [230]


def district_map(values, stops, label, fmt, dots=None):
    """
    A district map drawn with deck.gl from the outlines alone (no map tiles).
    values: a Series of numbers indexed by locality_id; districts without a value stay dark.
    """
    names = points.set_index("locality_id")
    features = []
    for f in geo["features"]:
        lid = f["properties"]["locality_id"]
        v = values.get(lid, np.nan)
        text = f"{label}: {fmt(v)}" if pd.notna(v) else "No value this view"
        props = {"locality_name": names.at[lid, "locality_name"], "country": names.at[lid, "country_name"],
                 "label": text, "fill": colour(v, stops) if pd.notna(v) else [22, 32, 52, 255]}
        features.append({"type": "Feature", "geometry": f["geometry"], "properties": props, **props})
    layers = [pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": features}, pickable=True,
                        stroked=True, filled=True, get_fill_color="properties.fill",
                        get_line_color=[11, 18, 32, 255], line_width_min_pixels=0.4)]
    if dots is not None and len(dots):
        d = dots.assign(label="New outbreak in the next 3 months", country=dots["country_name"])
        layers.append(pdk.Layer("ScatterplotLayer", d, get_position=["lon", "lat"], get_radius=14000,
                                radius_min_pixels=4, get_fill_color=[255, 90, 95, 240], get_line_color=[11, 18, 32],
                                stroked=True, line_width_min_pixels=1, pickable=True))
    deck = pdk.Deck(layers=layers, map_style=None, initial_view_state=pdk.ViewState(latitude=8.8, longitude=36.8, zoom=3.6),
                    tooltip={"html": "<b>{locality_name}</b> · {country}<br/>{label}",
                             "style": {"backgroundColor": "#141E31", "color": "#E9EDF3", "fontSize": "13px"}})
    st.pydeck_chart(deck, height=560)


def legend(stops, left, right):
    grad = ", ".join(f"rgb({','.join(map(str, hex_rgb(c)))}) {i / (len(stops) - 1) * 100:.0f}%" for i, (_, c) in enumerate(stops))
    st.markdown(f'<div style="display:flex;align-items:center;gap:10px;color:{MUTED};font-size:0.82rem;">'
                f'<span>{left}</span><div style="flex:0 0 260px;height:10px;border-radius:5px;background:linear-gradient(90deg,{grad});"></div>'
                f'<span>{right}</span></div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------

st.markdown('<div class="eyebrow">IGAD region · 911 localities · 2015 to 2025</div>', unsafe_allow_html=True)
st.markdown('<div class="hero">When the Lights Go Out</div>', unsafe_allow_html=True)
st.markdown('<p class="sub">NASA night-light satellite data for every district in Sudan, South Sudan, Ethiopia, '
            'Somalia, Kenya, Uganda and Djibouti, matched with every recorded battle. Two questions: can falling '
            'lights <b>predict</b> where new conflict breaks out, and can they <b>assess</b> the damage once it does?</p>',
            unsafe_allow_html=True)
mode = st.segmented_control("View", ["Predict", "Assess"], default="Assess", label_visibility="collapsed")
st.write("")

# -----------------------------------------------------------------------------
# Predict
# -----------------------------------------------------------------------------

if mode == "Predict":
    lights_row = score[score["signal"] == "Night lights"].iloc[0]
    past_row = score[score["signal"] == "Past violence (reference)"].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    card(c1, f"{lights_row['roc_auc']:.2f}", "Ranking score with night lights alone", "0.50 is a coin flip, 1.00 is perfect")
    card(c2, f"{past_row['roc_auc']:.2f}", "Ranking score with past violence", "the yardstick lights must beat")
    card(c3, f"{lights_row['recall_top10']:.0%}", "Outbreak months caught in the riskiest 10%", "by chance: 10%")
    card(c4, "69", "New outbreaks in the test years", "2022 to 2025, never seen by the models")
    st.markdown('<div class="verdict"><b>Verdict:</b> changes in night lights barely beat chance at warning where new '
                'conflict will break out. The light falls <i>after</i> the fighting starts, not before it.</div>',
                unsafe_allow_html=True)

    left, right = st.columns([2.1, 1])
    with left:
        a, b = st.columns([1.3, 2])
        signal = a.selectbox("Signal", list(score["signal"]), index=0)
        months = sorted(preds["date"].unique())
        month = b.select_slider("Month", months, value=months[-12], format_func=lambda d: pd.Timestamp(d).strftime("%b %Y"))
        p = preds[(preds["signal"] == signal) & (preds["date"] == month)].merge(points, on="locality_id")
        p["risk_pct"] = (1 - p["rank_pct"]) * 100
        risk_stops = [(0, "#1E2C47"), (50, "#3E5C8A"), (80, "#C9A24A"), (100, AMBER)]
        district_map(p.set_index("locality_id")["risk_pct"], risk_stops, "Risk percentile", lambda v: f"{v:.0f}",
                     dots=p[p["y"] == 1])
        legend(risk_stops, "lower risk", "higher risk")
        st.caption("Shaded: each quiet locality’s risk that month, as a percentile (100 = riskiest). Red dots: localities "
                   "where a new outbreak followed within 3 months. Localities already fighting are left blank.")
    with right:
        st.markdown(f"#### Watch list, {pd.Timestamp(month).strftime('%B %Y')}")
        top = p.sort_values("risk", ascending=False).head(12)
        top = top.assign(Followed=top["y"].map({1: "Outbreak", 0: "Stayed quiet"}))[["locality_name", "country_name", "Followed"]]
        top.columns = ["Locality", "Country", "Next 3 months"]
        st.dataframe(top, hide_index=True, use_container_width=True, height=460)
        caught = p.loc[p["rank_pct"] <= 0.10, "y"].sum()
        st.caption(f"{int(caught)} of {int(p['y'].sum())} localities with an outbreak in the next 3 months "
                   f"were in this month’s riskiest 10%.")

    st.markdown("#### How each signal did across all test months")
    sc = score.copy()
    fig = go.Figure()
    fig.add_bar(y=sc["signal"], x=sc["roc_auc"] - 0.5, base=0.5, orientation="h", marker_color=[AMBER, "#C9A24A", "#4A5B78"],
                text=[f"{v:.2f}" for v in sc["roc_auc"]], textposition="outside")
    fig.add_vline(x=0.5, line_dash="dot", line_color=MUTED, annotation_text="coin flip", annotation_position="top")
    fig.update_xaxes(range=[0.45, 0.95], title="Ranking score (ROC-AUC)")
    st.plotly_chart(style(fig, 260), use_container_width=True)

# -----------------------------------------------------------------------------
# Assess
# -----------------------------------------------------------------------------

else:
    c1, c2, c3, c4 = st.columns(4)
    card(c1, f"{summary['average_change_pct_24_months_after']:.0f}%", "Average light, 2 years after an outbreak",
         "against quiet localities in the same country")
    card(c2, f"{summary['clearly_damaged']}", "Outbreaks that left clear damage",
         f"{summary['clearly_damaged_share']:.0%} of 143; 5% expected by chance")
    big = by_size[by_size["size"] == "500 or more deaths"].iloc[0]
    card(c3, f"{big['median_damage_year1_pct']:.0f}%", "Typical first-year loss after 500+ battle deaths",
         "small clashes barely show")
    card(c4, f"{summary['still_clearly_damaged_in_year2']} of {summary['clearly_damaged_with_year2_observed']}",
         "Badly hit places still dark a year later", "recovery is rare")
    st.markdown('<div class="verdict"><b>Verdict:</b> night lights are a strong <i>assessment</i> tool. After heavy '
                'fighting, they show from space how much economic life was lost, and that most places do not come back '
                'within two years.</div>', unsafe_allow_html=True)

    left, right = st.columns([2.1, 1])
    with left:
        dmg_stops = [(-100, "#E8590C"), (-50, AMBER), (0, "#2A3550"), (50, "#3E6FB0"), (100, BLUE)]
        district_map(worst.set_index("locality_id")["damage_year1_pct"].clip(-100, 100), dmg_stops,
                     "First-year light change", lambda v: f"{v:+.0f}%")
        legend(dmg_stops, "light lost", "light gained")
        st.caption("Each locality that had a new outbreak, coloured by its light in the first year after, against quiet "
                   "localities in the same country. Orange = light lost. Blank = no new outbreak.")
    with right:
        st.markdown("#### Most damaged")
        t = worst.sort_values("damage_year1_pct").head(12)
        t = t.assign(**{"Year 1": t["damage_year1_pct"].map("{:.0f}%".format),
                        "Year 2": t["damage_year2_pct"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.0f}%"),
                        "Since": t["year"].astype(str)})
        st.dataframe(t[["locality_name", "Since", "Year 1", "Year 2"]].rename(columns={"locality_name": "Locality"}),
                     hide_index=True, use_container_width=True, height=460)

    a, b = st.columns([1.6, 1])
    with a:
        st.markdown("#### Light around a new outbreak")
        fig = go.Figure()
        fig.add_scatter(x=curve["month_from_outbreak"], y=curve["high_pct"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=curve["month_from_outbreak"], y=curve["low_pct"], fill="tonexty", fillcolor="rgba(242,177,60,0.18)",
                        line=dict(width=0), name="95% interval", hoverinfo="skip")
        fig.add_scatter(x=curve["month_from_outbreak"], y=curve["mean_change_pct"], line=dict(color=AMBER, width=3),
                        name="Average across 143 outbreaks")
        fig.add_vline(x=0, line_dash="dot", line_color=MUTED, annotation_text="fighting starts")
        fig.add_hline(y=0, line_color="#2A3A57")
        fig.update_xaxes(title="Months from the outbreak")
        fig.update_yaxes(title="Light vs. quiet localities (%)")
        st.plotly_chart(style(fig, 380), use_container_width=True)
    with b:
        st.markdown("#### Bigger battles, bigger losses")
        fig = go.Figure(go.Bar(x=by_size["size"], y=by_size["median_damage_year1_pct"],
                               marker_color=["#4A5B78", "#C9A24A", "#E8590C"],
                               text=[f"{v:.0f}%" for v in by_size["median_damage_year1_pct"]], textposition="outside"))
        fig.update_yaxes(title="Median first-year light change (%)", range=[-80, 25])
        fig.update_xaxes(title="Battle deaths in the first year")
        st.plotly_chart(style(fig, 380), use_container_width=True)

    st.markdown("#### Explore a locality")
    names = points.sort_values("locality_name")
    options = (names["locality_name"] + " (" + names["country_name"] + ")").tolist()
    default = options.index("Khartoum (Sudan)") if "Khartoum (Sudan)" in options else 0
    choice = st.selectbox("Locality", options, index=default, label_visibility="collapsed")
    lid = names.iloc[options.index(choice)]["locality_id"]
    s = lights[lights["locality_id"] == lid]
    fig = go.Figure()
    fig.add_bar(x=s["date"], y=s["battle_deaths"].astype(float).fillna(0), name="Battle deaths", marker_color="#E8590C", opacity=0.55, yaxis="y2")
    fig.add_scatter(x=s["date"], y=s["usual"], name="Usual level", line=dict(color=MUTED, dash="dot"))
    fig.add_scatter(x=s["date"], y=s["light"], name="Night light", line=dict(color=AMBER, width=2.5))
    for d in s.loc[s["new_outbreak"] == 1, "date"]:
        fig.add_vline(x=d, line_color="#FF5A5F", line_dash="dash")
    fig.update_layout(yaxis=dict(title="Light (sum of lit pixels)"),
                      yaxis2=dict(title="Battle deaths", overlaying="y", side="right", showgrid=False,
                                  rangemode="tozero", tickmode="auto", nticks=6, tickformat=",d"))
    st.plotly_chart(style(fig, 400), use_container_width=True)
    st.caption("Night light each month against its usual level for that month (the median of the same month in the "
               "previous 3 years). Dashed red lines mark new outbreaks.")

# -----------------------------------------------------------------------------
# Method and footer
# -----------------------------------------------------------------------------

with st.expander("How this works"):
    st.markdown(f"""
**Data.** NASA Black Marble monthly night lights (VNP46A3), UCDP battle events (GED 26.1), geoBoundaries district maps
and WorldPop population, combined into one row per district per month: 120,252 rows. A **new outbreak** is a month with
25 or more battle deaths after 12 months with none (143 in total).

**Predict.** Logistic regression and gradient boosting, trained on 2015 to 2021 and scored on 2022 to 2025, years the
models never saw. Every predictor uses only earlier months.

**Assess.** For each outbreak, light is compared with the locality’s own usual level before the fighting, minus the same
change in quiet localities in the same country. A placebo test with 1,000 made-up outbreaks in quiet places sets how
large a loss must be to count as clear damage (first-year light more than 54% below normal).

Code, data and full write-up: [{REPO.replace('https://', '')}]({REPO})
""")

st.markdown(f'<div class="foot">Built by Landon Townsend · M.S. Applied Political Analytics, University of Maryland · '
            f'<a href="{REPO}">GitHub</a></div>', unsafe_allow_html=True)
