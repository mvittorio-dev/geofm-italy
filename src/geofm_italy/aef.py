"""Read AlphaEarth Foundations embeddings (Google DeepMind) for points or small areas.

AlphaEarth Foundations is not a model you run: Google publishes its output, one
64-dimensional embedding per 10 m pixel per year (2017-2025), as the Satellite Embedding
dataset. We read the public GeoZarr mosaic on Source Cooperative, which needs no account:

    https://source.coop/tge-labs/aef-mosaic   (EPSG:4326, ~0.00009 deg pixels)

The mosaic stores int8 values; ``dequantize`` turns them back into floats with the
published formula ``sign(v) * (v / 127.5) ** 2``. -128 marks missing pixels. Each valid
vector has unit length. The mosaic is a community copy of Google's dataset, not an
official Google product; licence CC BY 4.0 with the attribution in ``ATTRIBUTION``.

Reads are by 256 x 256 x 64 chunks, so a point costs about one chunk (~1 s over HTTP);
``sample`` runs requests in parallel and caches results on disk.
"""
from __future__ import annotations

import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

MOSAIC_URL = "https://data.source.coop/tge-labs/aef-mosaic"
ATTRIBUTION = "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
NODATA = -128
DIMS = 64
COLUMNS = [f"A{i:02d}" for i in range(DIMS)]


def dequantize(values) -> np.ndarray:
    """int8 -> float in [-1, 1]; NaN where the pixel is missing (-128)."""
    v = np.asarray(values, dtype=np.float32)
    out = np.sign(v) * (v / 127.5) ** 2
    out[np.asarray(values) == NODATA] = np.nan
    return out


class AEFMosaic:
    """Point and window access to the annual AlphaEarth embedding mosaic."""

    def __init__(self, url: str = MOSAIC_URL):
        import zarr
        self.group = zarr.open_group(url, mode="r")
        self.array = self.group["embeddings"]
        self.years = [int(y) for y in self.group["time"][:]]
        attrs = self.group.attrs.asdict() if hasattr(self.group.attrs, "asdict") else dict(self.group.attrs)
        a, _, x0, _, e, y0 = attrs["spatial:transform"]
        self.res_x, self.x0, self.res_y, self.y0 = a, x0, e, y0  # res_y is negative

    def rowcol(self, lon, lat):
        col = np.floor((np.asarray(lon) - self.x0) / self.res_x).astype(int)
        row = np.floor((np.asarray(lat) - self.y0) / self.res_y).astype(int)
        return row, col

    def _t(self, year: int) -> int:
        if year not in self.years:
            raise ValueError(f"year {year} not in the mosaic ({self.years[0]}-{self.years[-1]})")
        return self.years.index(year)

    def point(self, lon: float, lat: float, year: int) -> np.ndarray:
        r, c = self.rowcol(lon, lat)
        return dequantize(self.array[self._t(year), :, int(r), int(c)])

    def sample(self, lon, lat, year: int, workers: int = 16) -> np.ndarray:
        """(n, 64) float embeddings for n points (NaN rows where missing)."""
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        with ThreadPoolExecutor(workers) as ex:
            rows = list(ex.map(lambda p: self.point(p[0], p[1], year), zip(lon, lat)))
        return np.vstack(rows) if rows else np.empty((0, DIMS), np.float32)

    def window(self, west: float, south: float, east: float, north: float, year: int):
        """(64, rows, cols) float array and the affine transform (EPSG:4326) for a small box."""
        from rasterio.transform import Affine
        r0, c0 = self.rowcol(west, north)
        r1, c1 = self.rowcol(east, south)
        data = dequantize(self.array[self._t(year), :, int(r0):int(r1) + 1, int(c0):int(c1) + 1])
        transform = Affine(self.res_x, 0, self.x0 + int(c0) * self.res_x, 0, self.res_y, self.y0 + int(r0) * self.res_y)
        return data, transform


def sample_cached(points: pd.DataFrame, year: int, cache: str | pathlib.Path, id_col: str = "id",
                  lon: str = "lon", lat: str = "lat", mosaic: AEFMosaic | None = None) -> pd.DataFrame:
    """Embeddings for ``points`` (one row per id), read once and kept in a Parquet cache."""
    cache = pathlib.Path(cache)
    have = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=[id_col, "year", *COLUMNS])
    have = have[have["year"] == year] if len(have) else have
    todo = points[~points[id_col].isin(have[id_col])] if len(have) else points
    if len(todo):
        m = mosaic or AEFMosaic()
        emb = m.sample(todo[lon].to_numpy(), todo[lat].to_numpy(), year)
        new = pd.DataFrame(emb, columns=COLUMNS)
        new.insert(0, "year", year)
        new.insert(0, id_col, todo[id_col].to_numpy())
        allc = pd.read_parquet(cache) if cache.exists() else None
        out = pd.concat([x for x in (allc, new) if x is not None and len(x)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache, index=False)
        have = out[out["year"] == year]
    return points[[id_col]].merge(have, on=id_col, how="left")
