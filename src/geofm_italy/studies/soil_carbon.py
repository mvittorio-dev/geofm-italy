"""Study 3: topsoil organic carbon stock from AlphaEarth embeddings, LUCAS 2018 samples in Italy.

Ground truth: LUCAS Soil 2018 topsoil (0-20 cm) organic carbon stocks with bulk density,
from Chen et al. (2023), Zenodo doi:10.5281/zenodo.10211884, CC BY 4.0. We use the
"Local-RFFRFS" file. The column is labelled "SOCS (kg cm-2)"; the values (median about 4)
are in the range of kg per square metre, so we report them in kg m-2.

Question: does a 64-number summary of what the surface looked like through 2018 predict
the carbon stored in the topsoil, beyond what location alone predicts, and does it hold up
in a part of Italy the model never saw? Soil carbon is mostly controlled by things a
satellite only sees indirectly (land use history, climate, parent material), so a modest
score is the expected, honest result.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .. import aef, evaluate, regions

ZENODO = "https://zenodo.org/api/records/10211884/files/LUCAS%20SOIL%202018%20BD%20SOCS%20Local-RFFRFS.csv/content"
SOURCE = "Chen et al. (2023), LUCAS Soil 2018 BD and SOC stocks, doi:10.5281/zenodo.10211884 (CC BY 4.0)"


def load_samples(path=None, regions_gdf=None) -> pd.DataFrame:
    d = pd.read_csv(path or ZENODO)
    d.columns = [c.strip() for c in d.columns]
    d = d.rename(columns={"POINTID": "id", "GPS_LAT": "lat", "GPS_LONG": "lon", "SOCS (kg cm-2)": "soc_stock"})
    d["soc_stock"] = pd.to_numeric(d["soc_stock"], errors="coerce")
    d = d.dropna(subset=["lat", "lon", "soc_stock"])
    d = d[d["lat"].between(35, 48) & d["lon"].between(6, 19)]
    return regions.assign(d, regions_gdf if regions_gdf is not None else regions.load_regions())


def features(df: pd.DataFrame, cache) -> dict:
    emb = aef.sample_cached(df, 2018, cache)[aef.COLUMNS].to_numpy(float)
    loc = df[["lon", "lat"]].to_numpy(float)
    return {"AlphaEarth 2018": emb, "Location only": loc, "AlphaEarth + location": np.hstack([emb, loc])}


def run(cache_dir, samples_path=None, seeds=(0, 1, 2), budgets=(50, 100, 200, 400, None)):
    df = load_samples(samples_path)
    feats = features(df, pathlib.Path(cache_dir) / "aef_lucas2018.parquet")
    y = np.log(df["soc_stock"].to_numpy())
    res = evaluate.run(feats, y, "regression", groups=df["macro3"].to_numpy(), budgets=budgets, seeds=seeds)
    return df, feats, res
