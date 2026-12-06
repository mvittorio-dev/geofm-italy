"""Study 2: land cover across Italy from LUCAS 2022 field observations.

Ground truth: Eurostat LUCAS 2022 microdata for Italy (``IT_LUCAS_2022.csv``), the EU's
field survey of land cover and use; surveyors visit each point. Reuse is allowed with
acknowledgement of the source (Eurostat copyright and licence policy). We keep points
observed in the field and map the main land cover code (LC1) to its first letter: A
artificial, B cropland, C woodland, D shrubland, E grassland, F bare land, G water,
H wetlands.

Question: with 25, 100 or 400 labelled points per class, how well does each feature set
separate these classes, and does a model trained in the north still work in the south?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import regions

URL = ("https://ec.europa.eu/eurostat/documents/205002/17561401/IT_LUCAS_2022.csv/"
       "18671d83-afe0-13b4-a663-1688c571e5db?t=1748328008907")
SOURCE = "Eurostat, LUCAS 2022 microdata (IT_LUCAS_2022.csv)"
CLASSES = {"A": "artificial", "B": "cropland", "C": "woodland", "D": "shrubland", "E": "grassland",
           "F": "bare land", "G": "water", "H": "wetlands"}


def _pick(cols, *names):
    for n in names:
        for c in cols:
            if c.upper() == n:
                return c
    return None


def load_points(path=None, regions_gdf=None, per_class_cap: int = 1500, seed: int = 0) -> pd.DataFrame:
    d = pd.read_csv(path or URL, low_memory=False)
    cols = list(d.columns)
    lat = _pick(cols, "POINT_LAT", "GPS_LAT", "TH_LAT", "SURVEY_LAT")
    lon = _pick(cols, "POINT_LONG", "GPS_LONG", "TH_LONG", "SURVEY_LONG", "POINT_LON")
    lc = _pick(cols, "SURVEY_LC1", "LC1")
    pid = _pick(cols, "POINT_ID", "POINTID")
    obs = _pick(cols, "SURVEY_OBS_TYPE", "OBS_TYPE")
    if not all([lat, lon, lc, pid]):
        raise KeyError(f"LUCAS columns not recognised: {cols[:40]}")
    d = d.rename(columns={lat: "lat", lon: "lon", lc: "lc1", pid: "id"})
    if obs:  # keep field visits (code 1 = in situ, < 100 m) when the column is there
        d = d[d[obs].astype(str).str.startswith("1")]
    d["lat"] = pd.to_numeric(d["lat"], errors="coerce")
    d["lon"] = pd.to_numeric(d["lon"], errors="coerce")
    d["cls"] = d["lc1"].astype(str).str[0]
    d = d[d["cls"].isin(list(CLASSES))].dropna(subset=["lat", "lon"])
    d = regions.assign(d[["id", "lon", "lat", "lc1", "cls"]], regions_gdf if regions_gdf is not None
                       else regions.load_regions())
    rng = np.random.default_rng(seed)
    parts = [g.iloc[rng.permutation(len(g))[:per_class_cap]] for _, g in d.groupby("cls")]
    return pd.concat(parts, ignore_index=True)
