"""Study 1: new land take ("consumo di suolo") in 2025, municipality by municipality.

Ground truth: ISPRA / SNPA national monitoring, Rapporto 2026 ("Consumo di suolo,
ecosistemi urbani e stato del territorio"), main indicators per municipality 2006-2025
(``consumo_suolo_2026_dati_principali-1.xlsx``). ISPRA's maps are produced by photo-
interpretation at 10 m and are the national reference.

ISPRA's 10 m change rasters were not downloadable when this was written (the SINAnet data
repository returned errors), so the test is at municipality level: for each municipality in
the chosen regions we read AlphaEarth embeddings for 2024 and 2025 at a fixed set of
random points, summarise how much they changed, and check whether that ranks
municipalities by the hectares of new land take ISPRA recorded for 2025.

Municipality outlines: ISTAT via openpolis/geojson-italy (CC BY 4.0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

XLSX = "https://www.snpambiente.it/wp-content/uploads/2026/10/consumo_suolo_2026_dati_principali-1.xlsx"
SOURCE = "ISPRA/SNPA, Consumo di suolo, Rapporto 2026: main indicators by municipality (CC BY 4.0 IT)"
MUNICIPALITIES = "https://raw.githubusercontent.com/openpolis/geojson-italy/master/geojson/limits_IT_municipalities.geojson"


def sample_points(municipalities, per_muni: int = 60, seed: int = 0) -> pd.DataFrame:
    """Fixed random points inside each municipality (same points for both years)."""
    import geopandas as gpd
    rng = np.random.default_rng(seed)
    rows = []
    m = municipalities.to_crs(32633)
    for code, geom in zip(m["com_istat_code_num"], m.geometry):
        xmin, ymin, xmax, ymax = geom.bounds
        got = []
        while len(got) < per_muni:
            xs, ys = rng.uniform(xmin, xmax, per_muni * 4), rng.uniform(ymin, ymax, per_muni * 4)
            c = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=32633)
            got.extend(c[c.within(geom)].tolist())
        for p in got[:per_muni]:
            rows.append((code, p.x, p.y))
    pts = gpd.GeoDataFrame({"muni": [r[0] for r in rows]}, geometry=gpd.points_from_xy([r[1] for r in rows],
                                                                                         [r[2] for r in rows]), crs=32633)
    ll = pts.to_crs(4326)
    return pd.DataFrame({"id": np.arange(len(pts)), "muni": pts["muni"], "lon": ll.geometry.x, "lat": ll.geometry.y})


def change_summary(pts: pd.DataFrame, e_before, e_after, threshold: float = 0.5) -> pd.DataFrame:
    """Per municipality: mean embedding distance and share of points that changed a lot."""
    d = np.linalg.norm(np.asarray(e_after) - np.asarray(e_before), axis=1)
    df = pd.DataFrame({"muni": pts["muni"], "dist": d})
    g = df.groupby("muni")["dist"]
    return pd.DataFrame({"mean_change": g.mean(), "share_changed": g.apply(lambda s: (s > threshold).mean())})
