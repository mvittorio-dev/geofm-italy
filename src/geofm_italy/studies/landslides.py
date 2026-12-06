"""Study 5a: landslides triggered by the May 2023 rainfall in Emilia-Romagna, from the change
in AlphaEarth embeddings between 2022 and 2023.

Ground truth: Filipponi et al. (2024), rapid-mapping inventories of landslides triggered by
heavy rainfall in Emilia-Romagna, May 2023, Zenodo doi:10.5281/zenodo.14199336 (CC BY 4.0).
We use the PlanetScope inventory (3 m imagery). It was itself mapped semi-automatically from
vegetation loss, so it is a strong but not perfect reference; small or partly vegetated
landslides are under-represented, and we keep polygons of at least 900 m2 (about nine 10 m
pixels) with mapping confidence above the inventory median.

Negatives are random points in the same hills (within 2 km of a mapped landslide) but at
least 60 m from any. The spatial test holds out one of five west-east bands of the area at
a time, so the model is always scored on valleys it has not seen.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .. import aef, evaluate

ZENODO = ("https://zenodo.org/api/records/14199336/files/"
          "Rapid_mapping_Landslides_inventory_ER_May2023_PlanetScope.gpkg/content")
SOURCE = ("Filipponi et al. (2024), rapid mapping inventories of landslides, Emilia-Romagna May 2023, "
          "doi:10.5281/zenodo.14199336 (CC BY 4.0)")


def load_inventory(path=None):
    import geopandas as gpd
    return gpd.read_file(path or ZENODO)


def make_points(inv, n_pos: int = 3000, min_area: float = 900.0, seed: int = 0) -> pd.DataFrame:
    """Balanced landslide / no-landslide points (lon, lat, label, band)."""
    import geopandas as gpd
    rng = np.random.default_rng(seed)
    keep = inv[(inv["AREA"] >= min_area) & (inv["CONFIDENCE"] >= inv["CONFIDENCE"].median())]
    pos = keep.sample(min(n_pos, len(keep)), random_state=seed)
    pos_pts = pos.geometry.representative_point()
    from shapely import STRtree
    tree = STRtree(list(inv.geometry))
    xmin, ymin, xmax, ymax = inv.total_bounds
    neg = []
    while len(neg) < len(pos_pts):
        xs = rng.uniform(xmin, xmax, 20000)
        ys = rng.uniform(ymin, ymax, 20000)
        cand = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=inv.crs)
        idx_near, _ = tree.query(cand.values, predicate="dwithin", distance=60.0)
        idx_hill, _ = tree.query(cand.values, predicate="dwithin", distance=2000.0)
        ok = np.zeros(len(cand), bool)
        ok[np.unique(idx_hill)] = True
        ok[np.unique(idx_near)] = False
        neg.extend(cand[ok].tolist())
    neg = gpd.GeoSeries(neg[:len(pos_pts)], crs=inv.crs)
    pts = gpd.GeoDataFrame({"label": [1] * len(pos_pts) + [0] * len(neg)},
                           geometry=list(pos_pts) + list(neg), crs=inv.crs)
    pts["x"], pts["y"] = pts.geometry.x, pts.geometry.y
    edges = np.quantile(pts["x"], [0.2, 0.4, 0.6, 0.8])
    pts["band"] = np.digitize(pts["x"], edges)
    ll = pts.to_crs(4326)
    out = pd.DataFrame({"id": np.arange(len(pts)), "lon": ll.geometry.x, "lat": ll.geometry.y,
                        "x": pts["x"], "y": pts["y"], "label": pts["label"], "band": pts["band"]})
    return out


def features(pts: pd.DataFrame, cache_dir) -> dict:
    cache = pathlib.Path(cache_dir) / "aef_landslides.parquet"
    e22 = aef.sample_cached(pts, 2022, cache)[aef.COLUMNS].to_numpy(float)
    e23 = aef.sample_cached(pts, 2023, cache)[aef.COLUMNS].to_numpy(float)
    return {"AlphaEarth 2023 (after)": e23, "AlphaEarth 2022 (before)": e22,
            "AlphaEarth change 2023-2022": e23 - e22, "AlphaEarth before + after": np.hstack([e22, e23])}


def run(cache_dir, inventory_path=None, seeds=(0, 1, 2), budgets=(50, 200, 1000, None)):
    inv = load_inventory(inventory_path)
    pts = make_points(inv)
    feats = features(pts, cache_dir)
    res = evaluate.run(feats, pts["label"].to_numpy(), "classification", groups=pts["band"].to_numpy(),
                       budgets=budgets, seeds=seeds)
    return inv, pts, feats, res
