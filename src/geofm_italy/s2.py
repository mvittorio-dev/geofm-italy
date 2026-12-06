"""Small Sentinel-2 L2A chips around points, as input for Prithvi, TerraMind and the
raw-band baseline.

Scenes come from the Element 84 Earth Search STAC catalogue (collection
``sentinel-2-c1-l2a``, Copernicus Sentinel data, free and open). For each point we take the
``n_scenes`` least cloudy scenes in a season window, mask clouds and shadows with the scene
classification layer, and keep the per-pixel median. Reflectance = DN * scale + offset as
given in each asset's ``raster:bands`` metadata (0.0001 and -0.1 for this collection).

Network: run this where the catalogue and the ``sentinel-cogs`` bucket are reachable (the
GitHub workflow does); it is not needed for the AlphaEarth studies.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

STAC = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-c1-l2a"
# Earth Search asset keys in the band order each model expects
BANDS_12 = ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "nir09",
            "swir16", "swir22"]          # TerraMind S2L2A (B01-B12 without B10)
BANDS_PRITHVI = ["blue", "green", "red", "nir08", "swir16", "swir22"]  # HLS-style 6 bands
SCL_BAD = {0, 1, 3, 8, 9, 10, 11}        # no data, saturated, shadow, cloud medium/high, cirrus, snow


def _scale(asset):
    rb = (asset.extra_fields.get("raster:bands") or [{}])[0]
    return rb.get("scale", 0.0001), rb.get("offset", -0.1)


def _read(href, x, y, half, out_res=10.0):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    with rasterio.open(href) as src:
        w = from_bounds(x - half, y - half, x + half, y + half, src.transform)
        n = int(round(2 * half / out_res))
        return src.read(1, window=w, out_shape=(n, n), resampling=Resampling.nearest, boundless=True, fill_value=0)


def chip(lon: float, lat: float, start: str, end: str, size: int = 64, bands=BANDS_12, n_scenes: int = 3,
         max_cloud: float = 30.0):
    """(len(bands), size, size) float32 reflectance median composite, or None if no scene."""
    import pystac_client
    from pyproj import Transformer
    cat = pystac_client.Client.open(STAC)
    items = list(cat.search(collections=[COLLECTION], intersects={"type": "Point", "coordinates": [lon, lat]},
                            datetime=f"{start}/{end}", query={"eo:cloud_cover": {"lt": max_cloud}},
                            max_items=50).items())
    if not items:
        return None
    items = sorted(items, key=lambda it: it.properties.get("eo:cloud_cover", 100))[:n_scenes]
    stack = []
    for it in items:
        epsg = it.properties.get("proj:epsg") or int(str(it.properties.get("proj:code", "EPSG:32632")).split(":")[1])
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
        half = size * 10 / 2
        scl = _read(it.assets["scl"].href, x, y, half)
        bad = np.isin(scl, list(SCL_BAD))
        layers = []
        for b in bands:
            s, o = _scale(it.assets[b])
            arr = _read(it.assets[b].href, x, y, half).astype(np.float32)
            v = arr * s + o
            v[(arr == 0) | bad] = np.nan
            layers.append(v)
        stack.append(np.stack(layers))
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.stack(stack), axis=0)
    return np.nan_to_num(med, nan=0.0).astype(np.float32)


def chips(lons, lats, start, end, workers: int = 8, **kw):
    """List of chips (None where nothing usable) for many points, in parallel."""
    def one(p):
        try:
            return chip(p[0], p[1], start, end, **kw)
        except Exception:
            return None
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, zip(lons, lats)))


def band_means(c) -> np.ndarray:
    """Raw-band baseline: mean reflectance of the central 3 x 3 pixels per band."""
    h = c.shape[-1] // 2
    return c[:, h - 1:h + 2, h - 1:h + 2].reshape(c.shape[0], -1).mean(axis=1)
