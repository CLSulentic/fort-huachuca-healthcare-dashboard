"""app.py - Streamlit dashboard: military-civilian healthcare accessibility, Fort Huachuca region.

Reads the files that prepare.py writes to ./data and displays an interactive map, charts,
tables, and a referral scenario calculator.
Run locally:  python -m streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"
FORT_HUACHUCA = {"lat": 31.5547, "lon": -110.3447}    # approximate main-post location
REQUIRED = ["tracts.geojson", "metrics.csv", "providers.csv", "query_audit.csv"]
LAYERS = {
    "nearest_miles": "Distance to nearest listed provider (miles)",
    "providers_30mi": "Listed providers within 30 miles",
    "demand": "People in tract (selected group)",
}
STATUS_COLORS = {"Flagged": "#c0392b", "Not flagged": "#7f8c8d", "Unknown distance": "#e1b12c"}

st.set_page_config(page_title="Regional Healthcare Access", layout="wide")
st.title("Military-Civilian Healthcare Accessibility")
st.caption("Fort Huachuca regional pilot | Cochise, Pima, and Santa Cruz Counties, Arizona | "
           "Data: U.S. Census Bureau ACS 2020-2024 5-year estimates; CMS NPI Registry")

if not all((DATA / name).exists() for name in REQUIRED):
    st.error("The data folder is missing. Run `python prepare.py` (or the Task 1 notebook cells) "
             "and include the generated `data` folder when you deploy.")
    st.stop()


@st.cache_data
def load_data():
    """Read the prepared files once and keep them in memory between interactions."""
    metrics = pd.read_csv(DATA / "metrics.csv", dtype={"GEOID": str})
    providers = pd.read_csv(DATA / "providers.csv", dtype={"npi": str, "zip": str})
    tracts = json.loads((DATA / "tracts.geojson").read_text())
    audit = pd.read_csv(DATA / "query_audit.csv")
    return metrics, providers, tracts, audit


metrics, providers, tracts, audit = load_data()

# ------------------------------ Sidebar filters ------------------------------
with st.sidebar:
    st.header("Filters")
    category = st.selectbox("Healthcare category", sorted(metrics.category.unique()), key="category")
    group = st.radio("Population group", ["Recommended for category", "Total population", "Children under 18"],
                     key="group", help="'Recommended' uses children for Pediatrics and total population otherwise.")
    all_counties = sorted(metrics.county.unique())
    counties = st.multiselect("Counties", all_counties, default=all_counties, key="counties")
    threshold = st.slider("Distance threshold (straight-line miles)", 1, 100, 30, key="threshold",
                          help="Tracts farther than this from the nearest listed provider are flagged.")
    minimum = st.number_input("Minimum people in tract", 0, 100_000, 100, step=50, key="minimum",
                              help="Tracts with fewer people than this in the selected group are not flagged.")
    layer = st.selectbox("Map color layer", list(LAYERS), format_func=LAYERS.get, key="layer")
    show_providers = st.checkbox("Show provider locations", True, key="show_providers")
    st.divider()
    st.caption("Distances are straight-line screening measures, not drive times. Provider listings "
               "do not confirm appointment availability or TRICARE participation.")

if not counties:
    st.warning("Select at least one county in the sidebar.")
    st.stop()

# ------------------------- Calculated fields for this selection -------------------------
use_children = group == "Children under 18" or (group == "Recommended for category" and category == "Pediatrics")
group_label = "Children" if use_children else "Residents"
view = metrics[(metrics.category == category) & metrics.county.isin(counties)].copy()
view["demand"] = view["children"] if use_children else view["population"]
view["flagged"] = (view.nearest_miles > threshold) & (view.demand >= minimum)
view["status"] = np.select([view.nearest_miles.isna(), view.flagged],
                           ["Unknown distance", "Flagged"], "Not flagged")
view["label"] = view.tract_name + ", " + view.county
flagged = view[view.flagged]
category_records = providers[providers.category == category]
located = category_records.dropna(subset=["lat", "lon"])
total_people = view.demand.sum()
share_within = (view.loc[view.nearest_miles <= threshold, "demand"].sum() / total_people * 100
                if total_people else 0.0)

# ------------------------------ Summary metrics ------------------------------
k = st.columns(4)
k[0].metric("Geocoded clinicians", f"{located.npi.nunique():,}")
k[1].metric("Flagged tracts", f"{len(flagged):,}")
k[2].metric(f"{group_label} in flagged tracts", f"{flagged.demand.sum():,.0f}")
k[3].metric(f"{group_label} within {threshold} mi", f"{share_within:.1f}%")

with st.expander("How to use this dashboard"):
    st.markdown(
        "1. **Choose a healthcare category** and population group in the sidebar.\n"
        "2. **Set the distance threshold.** Census tracts whose center is farther than this from the nearest "
        "listed provider, and that have at least the minimum number of people, are *flagged*.\n"
        "3. **Explore the map.** Drag to pan, scroll or pinch to zoom, and hover over a tract for details. "
        "Black dots are listed practice locations; the blue marker is Fort Huachuca.\n"
        "4. **Use the chart tabs** to rank flagged tracts, view coverage across all distances, and compare counties.\n"
        "5. **Open the data tables** to check any number or download it as a CSV file.\n\n"
        "A flagged tract is a place to *investigate*, not proof of a shortage.")

st.info("Distance is straight-line, not driving time. Provider counts do not establish capacity, "
        "TRICARE acceptance, or unmet need. Tracts with unknown distance are never treated as adequate.")
if audit[(audit.category == category) & audit.possibly_truncated].shape[0]:
    st.warning("At least one registry search for this category reached the API's record limit, "
               "so provider counts may be incomplete.")
st.caption(f"{category_records.lat.notna().sum():,} of {len(category_records):,} provider address records "
           f"were geocoded; {view.nearest_miles.notna().sum()} of {len(view)} tracts have a known distance.")

# ------------------------------ Map ------------------------------
st.subheader(f"Map: {LAYERS[layer]} - {category}")
fig = px.choropleth_map(
    view, geojson=tracts, locations="GEOID", featureidkey="properties.GEOID", color=layer,
    color_continuous_scale="Blues" if layer == "providers_30mi" else "YlOrRd",
    hover_name="label",
    hover_data={"GEOID": False, "demand": ":,.0f", "nearest_miles": ":.1f",
                "providers_30mi": True, "status": True},
    labels={"demand": group_label, "nearest_miles": "Nearest provider (mi)",
            "providers_30mi": "Providers within 30 mi", "status": "Status"},
    center={"lat": 31.75, "lon": -110.6}, zoom=6.8, map_style="carto-positron",
    opacity=0.65, height=560)
if show_providers and len(located):
    points = (located.fillna({"city": ""}).groupby(["lat", "lon", "city"], as_index=False)
              .npi.nunique())
    fig.add_trace(go.Scattermap(
        lat=points.lat, lon=points.lon, mode="markers", name="Listed practice location",
        marker={"size": 6, "color": "black"}, hoverinfo="text",
        text=points.city + ": " + points.npi.astype(str) + " clinician(s)"))
fig.add_trace(go.Scattermap(
    lat=[FORT_HUACHUCA["lat"]], lon=[FORT_HUACHUCA["lon"]], mode="markers", name="Fort Huachuca",
    marker={"size": 15, "color": "#1f4e79"}, hoverinfo="text", text=["Fort Huachuca"]))
fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                  legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01))
st.plotly_chart(fig)

# ------------------------------ Charts ------------------------------
tab_bar, tab_line, tab_scatter, tab_county = st.tabs(
    ["Priority tracts", "Coverage curve", "Distance vs. population", "County summary"])

with tab_bar:
    if flagged.empty:
        st.success("No tracts meet the current criteria. Try a lower threshold or minimum population.")
    else:
        top = flagged.nlargest(15, "demand").sort_values("demand")
        fig = px.bar(top, x="demand", y="label", orientation="h", color="nearest_miles",
                     color_continuous_scale="YlOrRd",
                     labels={"demand": group_label, "label": "", "nearest_miles": "Nearest provider (mi)"},
                     title=f"Flagged tracts with the most {group_label.lower()} (up to 15)")
        st.plotly_chart(fig)
        st.caption("Longer bars mean more people affected; darker colors mean a longer distance.")

with tab_line:
    known = view.dropna(subset=["nearest_miles"])
    miles = np.arange(0, 101)
    pct = [known.loc[known.nearest_miles <= d, "demand"].sum() / total_people * 100 if total_people else 0
           for d in miles]
    fig = px.line(x=miles, y=pct, markers=False,
                  labels={"x": "Straight-line miles to nearest listed provider",
                          "y": f"% of {group_label.lower()} covered"},
                  title=f"Share of {group_label.lower()} within each distance of a listed {category} provider")
    fig.add_vline(x=threshold, line_dash="dash", annotation_text=f"Threshold: {threshold} mi")
    fig.update_yaxes(range=[0, 101])
    st.plotly_chart(fig)
    st.caption("Read across from any distance to see what share of people live within it. "
               "A curve that rises steeply near zero indicates good geographic coverage.")

with tab_scatter:
    fig = px.scatter(view, x="nearest_miles", y="demand", color="status", hover_name="label",
                     color_discrete_map=STATUS_COLORS,
                     labels={"nearest_miles": "Nearest provider (mi)", "demand": group_label, "status": "Status"},
                     title="Each dot is a census tract")
    fig.add_vline(x=threshold, line_dash="dash", annotation_text="Distance threshold")
    fig.add_hline(y=minimum, line_dash="dot", annotation_text="Minimum people")
    st.plotly_chart(fig)
    st.caption("Tracts in the upper right are both populous and far from care; they are the highest priorities.")

with tab_county:
    k2 = view.dropna(subset=["nearest_miles"]).assign(weighted=lambda d: d.demand * d.nearest_miles)
    cs = k2.groupby("county").agg(tracts=("GEOID", "size"), people=("demand", "sum"),
                                  weighted=("weighted", "sum"))
    cs["avg_miles"] = (cs.weighted / cs.people).round(1)
    cs["people_in_flagged_tracts"] = flagged.groupby("county").demand.sum().reindex(cs.index).fillna(0)
    cs = cs.drop(columns="weighted").reset_index()
    fig = px.bar(cs, x="county", y="avg_miles", text_auto=".1f",
                 hover_data={"tracts": True, "people": ":,.0f", "people_in_flagged_tracts": ":,.0f"},
                 labels={"county": "County", "avg_miles": "Population-weighted average miles"},
                 title=f"Average distance to the nearest {category} provider, by county")
    st.plotly_chart(fig)
    st.dataframe(cs, hide_index=True)

# ------------------------------ Underlying data ------------------------------
st.subheader("Underlying data")
columns = ["GEOID", "tract_name", "county", "population", "children", "demand",
           "nearest_miles", "providers_30mi", "status"]
with st.expander("Tract table for the current selection"):
    st.dataframe(view[columns].sort_values("nearest_miles", ascending=False), hide_index=True)
    st.download_button("Download tract data (CSV)", view[columns].to_csv(index=False),
                       f"tract_metrics_{category.replace(' ', '_')}.csv", "text/csv")
with st.expander("Provider records for this category"):
    st.dataframe(category_records[["npi", "city", "zip", "lat", "lon", "tricare"]], hide_index=True)
with st.expander("NPI Registry query audit"):
    st.dataframe(audit[audit.category == category], hide_index=True)

# ------------------------------ Referral scenario ------------------------------
st.subheader("Referral capacity scenario (hypothetical)")
st.caption("Enter assumed monthly appointment numbers. These inputs are illustrative, not observed data. "
           "The model assumes all military demand that exceeds on-post capacity is referred to local civilian practices.")
s = st.columns(4)
civilian = s[0].number_input("Civilian demand", 0, 100_000, 1000, key="civilian")
military = s[1].number_input("Military demand", 0, 100_000, 350, key="military")
onpost = s[2].number_input("On-post capacity", 0, 100_000, 200, key="onpost")
capacity = s[3].number_input("Civilian capacity", 0, 100_000, 1200, key="capacity")
overflow = max(0, military - onpost)
shortfall = max(0, civilian + overflow - capacity)
fig = go.Figure([
    go.Bar(name="Civilian demand", x=["Demand on civilian practices"], y=[civilian]),
    go.Bar(name="Military referrals", x=["Demand on civilian practices"], y=[overflow]),
    go.Bar(name="Civilian capacity", x=["Civilian capacity"], y=[capacity]),
])
fig.update_layout(barmode="stack", height=320, margin=dict(t=30, b=0),
                  yaxis_title="Monthly appointments", title="Demand vs. capacity")
st.plotly_chart(fig)
r = st.columns(2)
r[0].metric("Military demand referred off post", f"{overflow:,}")
r[1].metric("Civilian appointment shortfall", f"{shortfall:,}")

st.caption("Sources: U.S. Census Bureau (2026), ACS 2020-2024 5-year estimates; U.S. Census Bureau, "
           "cartographic boundary files and Census Geocoder; Centers for Medicare & Medicaid Services, "
           "NPPES NPI Registry API.")
