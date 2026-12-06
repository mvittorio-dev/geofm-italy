"""Add Sentinel-2 baseline and foundation-model features for one study.

    python scripts/fm_features.py soil_carbon --max-points 1100 --models "TerraMind 1.0 tiny" "Prithvi-EO-2.0 300M"

For each point: a cloud-masked median Sentinel-2 L2A chip (224 x 224 px, 10 m) over the
study's season, then (a) the raw-band baseline (mean reflectance of the central 3 x 3
pixels, 12 bands) and (b) each model's frozen features around the centre of the chip.
Needs network access to Earth Search and Hugging Face; runs on CPU (slowly) or GPU.
"""
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from geofm_italy import fm, s2, store  # noqa: E402

SEASONS = {
    "soil_carbon": {2018: ("2018-04-01", "2018-09-30")},
    "landslides": {2022: ("2022-06-01", "2022-09-30"), 2023: ("2023-06-01", "2023-09-30")},
    "land_cover": {2022: ("2022-04-01", "2022-09-30")},
    "solar": {2025: ("2025-04-01", "2025-09-30")},
}
TARGET = {"soil_carbon": None, "landslides": "label", "land_cover": "cls", "solar": "label"}
PRITHVI_IDX = [s2.BANDS_12.index(b) for b in s2.BANDS_PRITHVI]


def subsample(pts, n, target, seed=0):
    if len(pts) <= n:
        return pts
    if target is None:
        return pts.sample(n, random_state=seed)
    k = n // pts[target].nunique()
    return pts.groupby(target, group_keys=False).apply(lambda g: g.sample(min(k, len(g)), random_state=seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=SEASONS)
    ap.add_argument("--max-points", type=int, default=1200)
    ap.add_argument("--models", nargs="*", default=["TerraMind 1.0 tiny", "Prithvi-EO-2.0 300M"])
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args()
    print("TerraTorch backbones available:", fm.available(), flush=True)
    pts = subsample(store.load_points(a.study), a.max_points, TARGET[a.study])
    for year, (start, end) in SEASONS[a.study].items():
        t = time.time()
        cs = s2.chips(pts["lon"].to_numpy(), pts["lat"].to_numpy(), start, end, size=a.size, workers=16)
        ok = np.array([c is not None for c in cs])
        print(f"{year}: {ok.sum()}/{len(cs)} chips in {time.time() - t:.0f}s", flush=True)
        ids = pts["id"].to_numpy()[ok]
        X = np.stack([c for c in cs if c is not None])
        store.save_features(a.study, f"Sentinel-2 bands {year}", ids, np.stack([s2.band_means(c) for c in X]),
                            {"source": f"{s2.STAC} {s2.COLLECTION}", "season": f"{start}/{end}"})
        for key in a.models:
            t = time.time()
            model = fm.build(key)
            inp = X[:, PRITHVI_IDX] if fm.MODELS[key]["bands"] == "prithvi" else X
            z, how = fm.standardise(inp)
            feats = fm.embed(model, z.astype(np.float32))
            store.save_features(a.study, f"{key} {year}", ids, feats,
                                {"model": fm.MODELS[key]["name"], "standardisation": how, "season": f"{start}/{end}",
                                 "chip_px": a.size})
            print(f"{key} {year}: {feats.shape} in {time.time() - t:.0f}s", flush=True)
            del model


if __name__ == "__main__":
    main()
