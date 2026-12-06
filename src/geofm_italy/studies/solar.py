"""Study 4: ground-mounted solar farms on farmland in Puglia.

ISPRA singles out ground-mounted photovoltaics as one of the main drivers of new land take
in Italy in 2025, with the largest increases around Foggia. This study asks whether the
foundation-model features can find solar farms, and new ones from one year to the next,
with few labels.

Ground truth: solar plant outlines mapped in OpenStreetMap (``power=plant`` with
``plant:source=solar``) in Puglia, (c) OpenStreetMap contributors, ODbL. OSM is incomplete
and dated unevenly, so every map of predictions carries that caveat; we use plants of at
least 1 ha. Negatives: random points in Puglia at least 100 m from any mapped plant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OVERPASS = "https://overpass-api.de/api/interpreter"
SOURCE = "(c) OpenStreetMap contributors, ODbL: power=plant, plant:source=solar, Puglia"
QUERY = """[out:json][timeout:300];
area["ISO3166-2"="IT-75"]->.a;
(way["power"="plant"]["plant:source"="solar"](area.a);
 relation["power"="plant"]["plant:source"="solar"](area.a););
out geom;"""


def fetch_plants(url: str = OVERPASS):
    import json
    import urllib.request

    import geopandas as gpd
    from shapely.geometry import Polygon
    req = urllib.request.Request(url, data=("data=" + QUERY).encode(), headers={"User-Agent": "geofm-italy"})
    js = json.load(urllib.request.urlopen(req, timeout=400))
    rows = []
    for el in js["elements"]:
        geoms = []
        if el["type"] == "way" and el.get("geometry"):
            geoms.append(el["geometry"])
        for m in el.get("members", []):
            if m.get("role") == "outer" and m.get("geometry"):
                geoms.append(m["geometry"])
        for g in geoms:
            if len(g) >= 4:
                rows.append({"osm_id": f"{el['type']}/{el['id']}", "geometry": Polygon([(p["lon"], p["lat"]) for p in g])})
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    gdf = gdf[gdf.is_valid]
    gdf["area_ha"] = gdf.to_crs(32633).area / 1e4
    return gdf[gdf["area_ha"] >= 1.0].reset_index(drop=True)


def make_points(plants, region_geom, n_pos: int = 1500, seed: int = 0) -> pd.DataFrame:
    import geopandas as gpd
    rng = np.random.default_rng(seed)
    p = plants.to_crs(32633)
    pos = p.sample(min(n_pos, len(p)), random_state=seed).geometry.representative_point()
    reg = gpd.GeoSeries([region_geom], crs=4326).to_crs(32633).iloc[0]
    from shapely import STRtree
    tree = STRtree(list(p.geometry.buffer(100)))
    xmin, ymin, xmax, ymax = reg.bounds
    neg = []
    while len(neg) < len(pos):
        xs, ys = rng.uniform(xmin, xmax, 20000), rng.uniform(ymin, ymax, 20000)
        cand = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=32633)
        inside = cand.within(reg)
        for pt in cand[inside]:
            if len(tree.query(pt, predicate="intersects")) == 0:
                neg.append(pt)
            if len(neg) >= len(pos):
                break
    pts = gpd.GeoDataFrame({"label": [1] * len(pos) + [0] * len(neg)}, geometry=list(pos) + neg, crs=32633)
    edges = np.quantile(pts.geometry.y, [0.25, 0.5, 0.75])
    pts["band"] = np.digitize(pts.geometry.y, edges)     # four north-south bands of Puglia
    ll = pts.to_crs(4326)
    return pd.DataFrame({"id": np.arange(len(pts)), "lon": ll.geometry.x, "lat": ll.geometry.y,
                         "label": pts["label"].to_numpy(), "band": pts["band"].to_numpy()})
