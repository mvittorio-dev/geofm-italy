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

Two honest baselines sit next to the embedding scores: municipality area alone (large
municipalities record more hectares of anything) and, for the density target (hectares per
km²), nothing at all, since density already removes size. ``run`` writes
``results/land_take.parquet`` (one row per municipality) and ``results/land_take.md``.
"""
from __future__ import annotations

import re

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
        if geom is None or geom.is_empty:
            continue
        xmin, ymin, xmax, ymax = geom.bounds
        got = []
        for _ in range(50):  # thin or ragged outlines fill slowly; never loop forever
            if len(got) >= per_muni:
                break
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


# ---------------------------------------------------------------------------------------
# ISPRA indicators: the spreadsheet layout changes between editions, so columns are found
# by name rather than position, and the log lists every column when that fails.

def _norm(x) -> str:
    return re.sub(r"\s+", " ", str(x)).strip().lower() if x is not None and str(x) != "nan" else ""


def _header_row(raw: pd.DataFrame, max_rows: int = 25):
    """Index of the row that names the municipality code column, or None."""
    for i in range(min(max_rows, len(raw))):
        cells = [_norm(v) for v in raw.iloc[i].tolist()]
        if any(("istat" in c or "pro_com" in c or "pro com" in c or c in ("cod_com", "codice comune"))
               for c in cells):
            return i
    return None


def _table_from_sheet(raw: pd.DataFrame) -> pd.DataFrame | None:
    h = _header_row(raw)
    if h is None:
        return None
    top = raw.iloc[h - 1].ffill() if h > 0 else None   # two-row headers: "2024-2025" above "ha"
    names = []
    for j, v in enumerate(raw.iloc[h].tolist()):
        parts = [_norm(top.iloc[j]) if top is not None else "", _norm(v)]
        names.append(" | ".join(p for p in parts if p) or f"col{j}")
    t = raw.iloc[h + 1:].copy()
    t.columns = names
    return t.dropna(how="all")


def find_columns(cols) -> tuple[str, str]:
    """(municipality code column, new land take 2024-2025 in hectares column)."""
    code = next((c for c in cols if re.search(r"pro.?com|istat|cod(ice)?.?com", c)), None)

    def score(c):
        years = bool(re.search(r"2024\s*[-/–]\s*(20)?25|24\s*[-/–]\s*25", c))
        if not years or "%" in c or "pro capite" in c or "/km" in c or "density" in c:
            return -1
        return 2 * ("ha" in re.split(r"[^a-z]+", c)) + ("consumo" in c or "incremento" in c or "netto" in c)
    best = max(cols, key=score, default=None)
    if code is None or best is None or score(best) < 0:
        raise KeyError(f"could not find code / 2024-2025 columns among: {list(cols)}")
    return code, best


def load_indicators(path=None) -> pd.DataFrame:
    """ISTAT municipality code and hectares of new land take 2024-2025."""
    sheets = pd.read_excel(path or XLSX, sheet_name=None, header=None)
    for name, raw in sheets.items():
        t = _table_from_sheet(raw)
        if t is None:
            continue
        try:
            code, ha = find_columns(list(t.columns))
        except KeyError as e:
            print(f"sheet {name!r}: {e}")
            continue
        print(f"land take: sheet {name!r}, code column {code!r}, target column {ha!r}")
        out = pd.DataFrame({"muni": pd.to_numeric(t[code], errors="coerce"),
                            "new_ha": pd.to_numeric(t[ha], errors="coerce")}).dropna()
        out["muni"] = out["muni"].astype(int)
        return out.groupby("muni", as_index=False)["new_ha"].sum()
    raise KeyError(f"no sheet with municipality indicators in {path or XLSX}: {list(sheets)}")


def spearman(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    ok = a.notna() & b.notna()
    return float(a[ok].rank().corr(b[ok].rank())) if ok.sum() > 2 else float("nan")


def score_table(tab: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations of each signal with new hectares and with hectares per km²."""
    rows = []
    for sig, label in (("mean_change", "AlphaEarth mean change 2024-2025"),
                       ("share_changed", "AlphaEarth share of points changed"),
                       ("area_km2", "Municipality area only")):
        rows.append({"signal": label, "rho_ha": spearman(tab[sig], tab["new_ha"]),
                     "rho_density": spearman(tab[sig], tab["new_ha"] / tab["area_km2"])
                     if sig != "area_km2" else float("nan")})
    return pd.DataFrame(rows)


def markdown(scores: pd.DataFrame, n_muni: int, regions_used) -> str:
    f = lambda v: "–" if pd.isna(v) else f"{v:.2f}"
    lines = [f"Municipalities: {n_muni} ({', '.join(regions_used)}). Spearman rank correlation.", "",
             "| Signal | vs new land take (ha) | vs new land take (ha per km²) |", "|---|---|---|"]
    lines += [f"| {r.signal} | {f(r.rho_ha)} | {f(r.rho_density)} |" for r in scores.itertuples()]
    return "\n".join(lines)


def run(region_names=("Puglia", "Veneto"), per_muni: int = 30, years=(2024, 2025), indicators=None,
        municipalities=None, mosaic=None):
    """Whole study: points -> AlphaEarth both years -> per-municipality change -> correlations."""
    import geopandas as gpd

    from .. import aef, store
    muni = gpd.read_file(municipalities or MUNICIPALITIES)
    if "reg_name" in muni.columns and region_names:
        muni = muni[muni["reg_name"].isin(region_names)]
    if muni.empty:
        raise ValueError(f"no municipalities for regions {region_names}")
    area = pd.Series(muni.to_crs(32633).area.to_numpy() / 1e6, index=muni["com_istat_code_num"].astype(int))
    pts = sample_points(muni, per_muni=per_muni)
    store.save_points("land_take", pts)
    m = mosaic or aef.AEFMosaic()
    a, b = sorted(years)
    ea = m.sample(pts["lon"].to_numpy(), pts["lat"].to_numpy(), a, workers=32)
    eb = m.sample(pts["lon"].to_numpy(), pts["lat"].to_numpy(), b, workers=32)
    for y, e in ((a, ea), (b, eb)):
        store.save_features("land_take", f"AlphaEarth {y}", pts["id"], e,
                            {"source": aef.MOSAIC_URL, "year": y, "attribution": aef.ATTRIBUTION})
    tab = change_summary(pts, ea, eb)
    tab.index = tab.index.astype(int)
    tab["area_km2"] = area.reindex(tab.index).to_numpy()
    ind = load_indicators(indicators).set_index("muni")["new_ha"]
    tab["new_ha"] = ind.reindex(tab.index).to_numpy()
    tab = tab.dropna(subset=["new_ha"]).reset_index().rename(columns={"index": "muni"})
    sc = score_table(tab)
    store.RESULTS.mkdir(exist_ok=True)
    tab.to_parquet(store.RESULTS / "land_take.parquet", index=False)
    md = markdown(sc, len(tab), region_names)
    (store.RESULTS / "land_take.md").write_text(md + "\n")
    print(md)
    return tab, sc
