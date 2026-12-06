"""Italian regions and the four statistical macro-areas used for spatial hold-out tests.

Region outlines: ISTAT administrative limits as redistributed by openpolis/geojson-italy
(CC BY 4.0, attribution ISTAT). Macro-areas follow ISTAT's NUTS-1 grouping: Nord-ovest,
Nord-est, Centro, Sud, Isole. We merge Nord-ovest and Nord-est into "Nord" when a study has
too few samples per area.
"""
from __future__ import annotations

import pathlib

import pandas as pd

REGIONS_URL = "https://raw.githubusercontent.com/openpolis/geojson-italy/master/geojson/limits_IT_regions.geojson"
REGIONS_ATTRIBUTION = "Administrative limits: ISTAT (CC BY 4.0), via openpolis/geojson-italy"

MACRO = {
    "Piemonte": "Nord-ovest", "Valle d'Aosta/Vallée d'Aoste": "Nord-ovest", "Liguria": "Nord-ovest",
    "Lombardia": "Nord-ovest", "Trentino-Alto Adige/Südtirol": "Nord-est", "Veneto": "Nord-est",
    "Friuli-Venezia Giulia": "Nord-est", "Emilia-Romagna": "Nord-est", "Toscana": "Centro", "Umbria": "Centro",
    "Marche": "Centro", "Lazio": "Centro", "Abruzzo": "Sud", "Molise": "Sud", "Campania": "Sud", "Puglia": "Sud",
    "Basilicata": "Sud", "Calabria": "Sud", "Sicilia": "Isole", "Sardegna": "Isole",
}


def load_regions(path: str | pathlib.Path | None = None):
    import geopandas as gpd
    g = gpd.read_file(path or REGIONS_URL)
    g["macro"] = g["reg_name"].map(MACRO)
    g["macro3"] = g["macro"].replace({"Nord-ovest": "Nord", "Nord-est": "Nord"})
    return g[["reg_name", "reg_istat_code_num", "macro", "macro3", "geometry"]]


def assign(df: pd.DataFrame, regions, lon: str = "lon", lat: str = "lat") -> pd.DataFrame:
    """Add reg_name, macro and macro3 to points; points outside Italy are dropped."""
    import geopandas as gpd
    pts = gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df[lon], df[lat]), crs="EPSG:4326")
    j = gpd.sjoin(pts, regions.to_crs(4326), how="inner", predicate="within")
    return pd.DataFrame(j.drop(columns=["geometry", "index_right"]))
