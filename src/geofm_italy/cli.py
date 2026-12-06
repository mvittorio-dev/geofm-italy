"""Command line: build points, read AlphaEarth features, score every feature set, draw figures.

    geofm-italy points soil_carbon            # build data/points/<study>.parquet from the open labels
    geofm-italy aef soil_carbon 2018          # add AlphaEarth features for a year (or two years)
    geofm-italy score soil_carbon             # results/<study>.parquet, figures, Markdown table
    geofm-italy models                        # foundation models TerraTorch can build here
    geofm-italy land_take --regions Puglia Veneto   # study 1, municipality level, end to end

Foundation-model features (Prithvi, TerraMind) are added by ``scripts/fm_features.py``,
which needs Sentinel-2 access and the model weights; the GitHub workflow runs it.
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

from . import aef, evaluate, plots, regions, store

STUDIES = {
    "soil_carbon": {"task": "regression", "target": "log_soc", "group": "macro3", "years": [2018],
                    "metric": "r2", "label": "R2 (log SOC stock)", "budgets": (100, 400, None)},
    "landslides": {"task": "classification", "target": "label", "group": "band", "years": [2022, 2023],
                   "metric": "auc", "label": "AUC", "budgets": (50, 200, 1000, None)},
    "land_cover": {"task": "classification", "target": "cls", "group": "macro3", "years": [2022],
                   "metric": "balanced_accuracy", "label": "balanced accuracy", "budgets": (200, 800, 3200, None)},
    "solar": {"task": "classification", "target": "label", "group": "band", "years": [2025],
              "metric": "auc", "label": "AUC", "budgets": (50, 200, 1000, None)},
}


def build_points(study: str, regions_path=None):
    if study == "soil_carbon":
        from .studies import soil_carbon as S
        df = S.load_samples(regions_gdf=regions.load_regions(regions_path))
        df["log_soc"] = np.log(df["soc_stock"])
    elif study == "landslides":
        from .studies import landslides as L
        df = L.make_points(L.load_inventory())
    elif study == "land_cover":
        from .studies import land_cover as C
        df = C.load_points(regions_gdf=regions.load_regions(regions_path))
    elif study == "solar":
        from .studies import solar as P
        reg = regions.load_regions(regions_path)
        df = P.make_points(P.fetch_plants(), reg[reg["reg_name"] == "Puglia"].geometry.iloc[0])
    else:
        raise KeyError(study)
    return store.save_points(study, df.reset_index(drop=True))


def add_aef(study: str, years):
    pts = store.load_points(study)
    m = aef.AEFMosaic()
    embs = {}
    for y in years:
        e = m.sample(pts["lon"].to_numpy(), pts["lat"].to_numpy(), int(y))
        embs[y] = e
        store.save_features(study, f"AlphaEarth {y}", pts["id"], e, {"source": aef.MOSAIC_URL, "year": y,
                                                                     "attribution": aef.ATTRIBUTION})
    if len(years) == 2:
        a, b = sorted(years)
        store.save_features(study, f"AlphaEarth change {b}-{a}", pts["id"], embs[b] - embs[a],
                            {"source": aef.MOSAIC_URL, "years": f"{a},{b}"})


def score(study: str, seeds=(0, 1, 2)):
    cfg = STUDIES[study]
    pts = store.load_points(study)
    feats = store.load_features(study, pts["id"])
    if study == "soil_carbon":   # does the embedding add anything beyond where the sample is?
        loc = pts[["lon", "lat"]].to_numpy(float)
        feats["Location only"] = loc
        for k in [k for k in feats if k.startswith("AlphaEarth")]:
            feats[f"{k} + location"] = np.hstack([feats[k], loc])
    res = evaluate.run(feats, pts[cfg["target"]].to_numpy(), cfg["task"], groups=pts[cfg["group"]].to_numpy(),
                       budgets=cfg["budgets"], seeds=seeds)
    store.RESULTS.mkdir(exist_ok=True)
    res.to_parquet(store.RESULTS / f"{study}.parquet", index=False)
    figs = store.ROOT / "docs" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    plots.label_curve(res, cfg["metric"], figs / f"{study}_labels.png", f"{study.replace('_', ' ')}: score vs labels",
                      ylabel=cfg["label"])
    plots.by_area(res, cfg["metric"], figs / f"{study}_areas.png", f"{study.replace('_', ' ')}: held-out areas",
                  ylabel=cfg["label"])
    table = plots.markdown_table(res, cfg["metric"], label=cfg["label"])
    (store.RESULTS / f"{study}.md").write_text(table + "\n")
    print(table)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(prog="geofm-italy")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("points"); a.add_argument("study", choices=STUDIES); a.add_argument("--regions")
    b = sub.add_parser("aef"); b.add_argument("study", choices=STUDIES); b.add_argument("years", nargs="*", type=int)
    c = sub.add_parser("score"); c.add_argument("study", choices=STUDIES)
    sub.add_parser("models")
    d = sub.add_parser("land_take", help="study 1: AlphaEarth change vs ISPRA new land take, by municipality")
    d.add_argument("--regions", nargs="+", default=["Puglia", "Veneto"], help="region names as in ISTAT")
    d.add_argument("--per-muni", type=int, default=30, help="fixed random points per municipality")
    d.add_argument("--xlsx", help="local copy of the ISPRA indicators spreadsheet (default: download)")
    args = p.parse_args(argv)
    if args.cmd == "points":
        print(build_points(args.study, args.regions))
    elif args.cmd == "aef":
        add_aef(args.study, args.years or STUDIES[args.study]["years"])
    elif args.cmd == "score":
        score(args.study)
    elif args.cmd == "models":
        from . import fm
        print("\n".join(fm.available()))
    elif args.cmd == "land_take":
        from .studies import land_take
        land_take.run(tuple(args.regions), per_muni=args.per_muni, indicators=args.xlsx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
