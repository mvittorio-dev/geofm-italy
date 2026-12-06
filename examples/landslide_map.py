"""Landslide probability at 10 m for one hard-hit area, next to the mapped inventory.

A logistic model on the 2022 + 2023 AlphaEarth embeddings is fitted on all study points and
applied to every 10 m pixel of a ~6 x 6 km window where the May 2023 rains triggered many
landslides. Writes a GeoTIFF of the probability, a GeoPackage with the inventory outlines in
the window, and a PNG with both.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from geofm_italy import aef, geoout, store  # noqa: E402
from geofm_italy.studies import landslides as L  # noqa: E402

inv_path = sys.argv[1] if len(sys.argv) > 1 else None
inv = L.load_inventory(inv_path)
c = inv.geometry.centroid
H, xe, ye = np.histogram2d(c.x, c.y, bins=[np.arange(c.x.min(), c.x.max() + 6000, 6000),
                                            np.arange(c.y.min(), c.y.max() + 6000, 6000)])
i, j = np.unravel_index(H.argmax(), H.shape)
x0, y0 = xe[i], ye[j]
import geopandas as gpd  # noqa: E402
from shapely.geometry import box  # noqa: E402
win = gpd.GeoSeries([box(x0, y0, x0 + 6000, y0 + 6000)], crs=inv.crs)
w, s, e, n = win.to_crs(4326).total_bounds
print("window lon/lat:", round(w, 4), round(s, 4), round(e, 4), round(n, 4), "landslides:", int(H.max()), flush=True)

m = aef.AEFMosaic()
a, tr = m.window(w, s, e, n, 2022)
b, _ = m.window(w, s, e, n, 2023)
pts = store.load_points("landslides")
F = store.load_features("landslides", pts["id"])
X = F["AlphaEarth 2022 + 2023"]
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(X, pts["label"])
stack = np.concatenate([a, b]).reshape(128, -1).T
ok = ~np.isnan(stack).any(axis=1)
prob = np.full(stack.shape[0], np.nan, dtype=np.float32)
prob[ok] = clf.predict_proba(stack[ok])[:, 1]
prob = prob.reshape(a.shape[1:])

out = store.ROOT / "docs" / "sample_outputs"
geoout.write_geotiff(out / "landslide_probability_10m.tif", prob, tr, "EPSG:4326", nodata=np.nan,
                     band_names=["p_landslide_may2023"], tags={"model": "logistic, AlphaEarth 2022+2023"})
inside = inv[inv.intersects(win.iloc[0])].clip(win.iloc[0]).to_crs(4326)
geoout.write_vector(inside[["PID", "AREA", "CONFIDENCE", "geometry"]], out / "landslides_window.gpkg", layer="inventory")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharex=True, sharey=True)
ext = geoout.extent(tr, prob.shape)
diff = np.linalg.norm(b - a, axis=0)
im0 = axes[0].imshow(diff, extent=ext, cmap="magma", vmin=0, vmax=np.nanpercentile(diff, 99))
axes[0].set_title("How much the embedding changed, 2022 to 2023", fontsize=10)
plt.colorbar(im0, ax=axes[0], shrink=0.75, label="Euclidean distance")
im1 = axes[1].imshow(prob, extent=ext, cmap="YlOrRd", vmin=0, vmax=1)
inside.boundary.plot(ax=axes[1], color="#1f4e9c", lw=0.5)
axes[1].set_title("Predicted landslide probability, with mapped landslides (blue)", fontsize=10)
plt.colorbar(im1, ax=axes[1], shrink=0.75, label="probability")
for ax in axes:
    ax.set_xlabel("longitude")
axes[0].set_ylabel("latitude")
fig.text(0.01, 0.01, "Embeddings: " + aef.ATTRIBUTION + " Inventory: Filipponi et al. (2024), PlanetScope rapid mapping, "
         "CC BY 4.0.", fontsize=6.5, color="#555")
fig.tight_layout()
fig.savefig(store.ROOT / "docs" / "figures" / "landslides_map.png", dpi=140)
print("done")
