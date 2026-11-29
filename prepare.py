"""prepare.py - Download and prepare all data for the healthcare accessibility dashboard.

Data sources (full APA references are in the notebook):
  * U.S. Census Bureau, ACS 2020-2024 5-year estimates (Census Data API): tract population
  * U.S. Census Bureau, 2024 cartographic boundary files: Arizona census tract shapes
  * CMS NPPES NPI Registry API: practice locations of individual clinicians
  * U.S. Census Bureau Geocoder (batch service): coordinates for provider addresses

Run with internet access:  python prepare.py   (about 10-20 minutes)
Outputs (in ./data): tracts.geojson, inventory.csv, providers.csv, query_audit.csv, metrics.csv
"""
import csv
import io
import os
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

# ----------------------------- Settings -----------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

YEAR = 2024                    # ACS 2020-2024 5-year estimates and 2024 tract boundaries
STATE = "04"                   # Arizona FIPS code
COUNTIES = {"003": "Cochise", "019": "Pima", "023": "Santa Cruz"}
ZIP_PREFIXES = ["855", "856", "857"]   # ZIP code areas covering southeastern Arizona
# The Census Data API requires a free key: https://api.census.gov/data/key_signup.html
# The key is read from the CENSUS_API_KEY environment variable or from census_key.txt
# (keep that file private; do not upload it to GitHub).
KEY_FILE = ROOT / "census_key.txt"
CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY") or (
    KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
RADIUS_MILES = 30              # radius for the "providers within 30 miles" count
METERS_PER_MILE = 1609.344

# Healthcare categories and the NPI Registry taxonomy terms searched for each one
SPECIALTIES = {
    "Dental": ["Dentist"],
    "Pediatrics": ["Pediatrics"],
    "OB-GYN": ["Obstetrics & Gynecology"],
    "Behavioral health": ["Counselor", "Psychologist", "Social Worker", "Psychiatry"],
    "Primary care": ["Family Medicine", "Internal Medicine", "General Practice"],
}

# ACS Table B01001 (Sex by Age): total population plus the eight under-18 age groups
TOTAL_VAR = "B01001_001E"
CHILD_VARS = [f"B01001_{i:03d}E" for i in (3, 4, 5, 6, 27, 28, 29, 30)]


def get(url, params=None, tries=3):
    """Download a web page or API response, retrying briefly if the connection fails."""
    for attempt in range(tries):
        try:
            response = requests.get(url, params=params, timeout=120)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def get_json(url, params=None):
    """Download JSON; if the site returns an error page instead, explain what it said."""
    response = get(url, params)
    try:
        return response.json()
    except ValueError:
        snippet = " ".join(response.text.split())[:300]
        hint = (" The Census API needs a valid key in census_key.txt or CENSUS_API_KEY."
                if "key" in response.text.lower() else "")
        raise RuntimeError(f"{url} did not return data.{hint} Response began: {snippet}") from None


# ----------------------------- Step 1: Census -----------------------------
def census():
    """Download tract population (ACS API) and tract boundaries, then join them by GEOID."""
    if not CENSUS_API_KEY:
        raise RuntimeError("No Census API key found. Get a free key at "
                           "https://api.census.gov/data/key_signup.html and save it in census_key.txt.")
    frames = []
    for code in COUNTIES:
        rows = get_json(
            f"https://api.census.gov/data/{YEAR}/acs/acs5",
            {"get": ",".join(["NAME", TOTAL_VAR] + CHILD_VARS),
             "for": "tract:*", "in": f"state:{STATE} county:{code}", "key": CENSUS_API_KEY})
        frames.append(pd.DataFrame(rows[1:], columns=rows[0]))   # first row is the header
    acs = pd.concat(frames, ignore_index=True)

    acs["GEOID"] = acs["state"] + acs["county"] + acs["tract"]   # 11-digit tract ID
    for var in [TOTAL_VAR] + CHILD_VARS:
        # Negative values are Census missing-data codes, so convert them to NaN (missing)
        acs[var] = pd.to_numeric(acs[var], errors="coerce").where(lambda s: s >= 0)
    acs["population"] = acs[TOTAL_VAR]
    acs["children"] = acs[CHILD_VARS].sum(axis=1, min_count=len(CHILD_VARS))
    acs["county_name"] = acs["county"].map(COUNTIES)
    acs["tract_name"] = acs["NAME"].str.split(r"[;,]").str[0]   # e.g., "Census Tract 9.01"

    # Download the 2024 cartographic boundary file for all Arizona tracts
    zip_path = DATA / "tracts.zip"
    zip_path.write_bytes(get(
        f"https://www2.census.gov/geo/tiger/GENZ{YEAR}/shp/cb_{YEAR}_{STATE}_tract_500k.zip").content)
    shapes = gpd.read_file(zip_path)[["GEOID", "geometry"]]

    # Keep only tracts in the three study counties (inner join) and use WGS 84 for web maps
    tracts = shapes.merge(
        acs[["GEOID", "tract_name", "county_name", "population", "children"]],
        on="GEOID", how="inner", validate="one_to_one").to_crs(4326)
    tracts[["GEOID", "tract_name", "county_name", "geometry"]].to_file(
        DATA / "tracts.geojson", driver="GeoJSON")
    return tracts


# ----------------------------- Step 2: NPI Registry -----------------------------
def inventory():
    """Query the NPI Registry API for individual clinicians by taxonomy and ZIP prefix.

    The API returns at most 200 records per request and allows skipping up to 1,000,
    so each search can return at most 1,200 records. Searches that reach this limit
    are flagged in query_audit.csv because their results may be incomplete.
    """
    records, audit = [], []
    for category, terms in SPECIALTIES.items():
        for term in terms:
            for prefix in ZIP_PREFIXES:
                returned = 0
                for skip in range(0, 1200, 200):
                    payload = get_json("https://npiregistry.cms.hhs.gov/api/", {
                        "version": "2.1", "enumeration_type": "NPI-1",   # NPI-1 = individual
                        "state": "AZ", "postal_code": prefix + "*",
                        "taxonomy_description": term, "limit": 200, "skip": skip})
                    if "Errors" in payload:
                        raise RuntimeError(payload["Errors"])
                    results = payload.get("results", [])
                    returned += len(results)
                    for provider in results:
                        for addr in provider.get("addresses", []):
                            # Keep only Arizona practice locations inside this ZIP prefix
                            if addr.get("address_purpose") != "LOCATION" or addr.get("state") != "AZ":
                                continue
                            if not str(addr.get("postal_code", "")).startswith(prefix):
                                continue
                            records.append({
                                "npi": str(provider["number"]), "category": category,
                                "street": addr.get("address_1", ""), "city": addr.get("city", ""),
                                "state": "AZ", "zip": str(addr.get("postal_code", ""))[:5]})
                    time.sleep(0.15)                  # be polite to the public API
                    if len(results) < 200:            # last page reached
                        break
                audit.append({"category": category, "term": term, "prefix": prefix,
                              "returned": returned, "possibly_truncated": returned >= 1200})
    providers = pd.DataFrame(records).drop_duplicates()
    providers.to_csv(DATA / "inventory.csv", index=False)
    pd.DataFrame(audit).to_csv(DATA / "query_audit.csv", index=False)
    return providers


# ----------------------------- Step 3: Geocoding -----------------------------
def geocode(providers):
    """Convert provider street addresses to coordinates with the Census batch geocoder."""
    cols = ["street", "city", "state", "zip"]
    addresses = providers[cols].drop_duplicates().reset_index(drop=True)
    addresses["id"] = addresses.index.astype(str)
    matches = []
    for start in range(0, len(addresses), 5000):           # service limit is 10,000 per batch
        batch = addresses.iloc[start:start + 5000][["id"] + cols].to_csv(index=False, header=False)
        response = requests.post(
            "https://geocoding.geo.census.gov/geocoder/locations/addressbatch",
            files={"addressFile": ("addresses.csv", batch)},
            data={"benchmark": "Public_AR_Current"}, timeout=600)
        response.raise_for_status()
        for row in csv.reader(io.StringIO(response.text)):
            # Row format: id, input address, match status, match type, matched address, "lon,lat", ...
            if len(row) > 5 and row[2] == "Match":
                lon, lat = map(float, row[5].split(","))
                matches.append((row[0], lon, lat))
    coords = pd.DataFrame(matches, columns=["id", "lon", "lat"])
    addresses = addresses.merge(coords, on="id", how="left")      # unmatched -> missing lat/lon
    providers = providers.merge(addresses, on=cols, how="left")
    providers["tricare"] = "Unknown"      # TRICARE participation is not in the public registry
    providers.to_csv(DATA / "providers.csv", index=False)
    return providers


# ----------------------------- Step 4: Distance analysis -----------------------------
def analyze(tracts, providers):
    """Calculate distance to the nearest provider and providers within 30 miles for every tract."""
    projected = tracts.to_crs(26912)      # UTM Zone 12N: coordinates in meters
    # representative_point() is always inside the tract (a centroid may fall outside)
    tract_xy = np.array([(pt.x, pt.y) for pt in projected.representative_point()])
    output = []
    for category in SPECIALTIES:
        subset = providers[(providers.category == category) & providers.lon.notna() & providers.lat.notna()]
        points = gpd.GeoDataFrame(subset, geometry=gpd.points_from_xy(subset.lon, subset.lat),
                                  crs=4326).to_crs(26912)
        # Pediatric demand uses children; all other categories use total population.
        # Total population is a broad proxy, not a measure of clinical need.
        demand = projected["children"] if category == "Pediatrics" else projected["population"]
        if len(points):
            tree = cKDTree(np.column_stack([points.geometry.x, points.geometry.y]))
            nearest = tree.query(tract_xy)[0] / METERS_PER_MILE
            nearby = tree.query_ball_point(tract_xy, RADIUS_MILES * METERS_PER_MILE)
            counts = [points.iloc[idx].npi.nunique() for idx in nearby]
        else:
            nearest, counts = np.full(len(projected), np.nan), [0] * len(projected)
        output.append(pd.DataFrame({
            "GEOID": projected["GEOID"].values, "tract_name": projected["tract_name"].values,
            "county": projected["county_name"].values, "category": category,
            "population": projected["population"].values, "children": projected["children"].values,
            "demand_proxy": demand.values, "nearest_miles": nearest, "providers_30mi": counts}))
    metrics = pd.concat(output, ignore_index=True)
    metrics.to_csv(DATA / "metrics.csv", index=False)
    return metrics


if __name__ == "__main__":
    tract_data = census()
    provider_data = geocode(inventory())
    print(analyze(tract_data, provider_data).groupby("category").nearest_miles.describe())
