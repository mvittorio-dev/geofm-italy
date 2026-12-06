"""Where points, features and results live, so every model is scored on the same rows.

    data/points/<study>.parquet               id, lon, lat, label/target, group columns
    data/features/<study>/<feature>.parquet   id + f0..fN  (one file per model / year)
    results/<study>.parquet                   long table from evaluate.run

Feature files can come from anywhere (this machine, the GitHub workflow, a GPU box): a study
simply scores every feature file it finds for its points. Rows are matched on ``id``.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()


def save_points(study: str, df: pd.DataFrame) -> pathlib.Path:
    p = DATA / "points" / f"{study}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def load_points(study: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / "points" / f"{study}.parquet")


def save_features(study: str, name: str, ids, X, meta: dict | None = None) -> pathlib.Path:
    X = np.asarray(X, np.float32)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df.insert(0, "id", np.asarray(ids))
    p = DATA / "features" / study / f"{slug(name)}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.attrs["name"] = name
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pa.Table.from_pandas(df, preserve_index=False)
    md = {**(t.schema.metadata or {}), b"feature_name": name.encode(),
          **{k.encode(): str(v).encode() for k, v in (meta or {}).items()}}
    pq.write_table(t.replace_schema_metadata(md), p)
    return p


def load_features(study: str, ids) -> dict:
    """name -> (n, d) array aligned to ``ids`` (NaN rows where a file lacks an id)."""
    import pyarrow.parquet as pq
    out = {}
    folder = DATA / "features" / study
    for p in sorted(folder.glob("*.parquet")) if folder.exists() else []:
        t = pq.read_table(p)
        name = (t.schema.metadata or {}).get(b"feature_name", p.stem.encode()).decode()
        df = t.to_pandas().set_index("id")
        out[name] = df.reindex(np.asarray(ids)).to_numpy(float)
    return out


def feature_meta(study: str) -> pd.DataFrame:
    import pyarrow.parquet as pq
    rows = []
    folder = DATA / "features" / study
    for p in sorted(folder.glob("*.parquet")) if folder.exists() else []:
        md = {k.decode(): v.decode() for k, v in (pq.read_schema(p).metadata or {}).items() if k != b"pandas"}
        rows.append({"file": p.name, **md})
    return pd.DataFrame(rows)
