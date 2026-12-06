"""National map of predicted topsoil organic carbon stock (5 km grid), from AlphaEarth 2018.

A linear model is fitted on every LUCAS 2018 sample in Italy and applied to the 2018
embedding at the centre of each 5 km cell. This is a coarse illustration of where the
embedding "thinks" carbon is higher or lower, not a soil map: one pixel per 25 km2, a model
that explains about a third of the variance in new areas, and no depth, rock or climate
data. Writes a GeoTIFF (EPSG:3035) and a PNG.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from geofm_italy import aef, geoout, regions, store  # noqa: E402

RES = 5000
regions_path = sys.argv[1] if len(sys.argv) > 1 else None
reg = regions.load_regions(regions_path).to_crs(3035)
italy = reg.union_all()
xmin, ymin, xmax, ymax = [round(v / RES) * RES for v in italy.bounds]
xs = np.arange(xmin + RES / 2, xmax, RES)
ys = np.arange(ymax - RES / 2, ymin, -RES)
gx, gy = np.meshgrid(xs, ys)
import geopandas as gpd  # noqa: E402
pts = gpd.GeoSeries(gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=3035)
inside = pts.within(italy).to_numpy()
ll = pts[inside].to_crs(4326)
print("cells on land:", inside.sum(), flush=True)
emb = aef.AEFMosaic().sample(ll.x.to_numpy(), ll.y.to_numpy(), 2018, workers=24)

pts_s = store.load_points("soil_carbon")
X = store.load_features("soil_carbon", pts_s["id"])["AlphaEarth 2018"]
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(X, pts_s["log_soc"])
ok = ~np.isnan(emb).any(axis=1)
pred = np.full(inside.sum(), np.nan)
pred[ok] = np.exp(model.predict(emb[ok]))
grid = np.full(gx.size, np.nan)
grid[np.flatnonzero(inside)] = pred
grid = grid.reshape(gx.shape)

root = store.ROOT
transform = geoout.grid_transform(xmin, ymax, RES)
geoout.write_geotiff(root / "docs" / "sample_outputs" / "soil_carbon_pred_5km.tif", grid.astype("float32"), transform,
                     "EPSG:3035", nodata=np.nan, band_names=["soc_stock_pred_kg_m2"],
                     tags={"source": "AlphaEarth 2018 + LUCAS 2018 SOC (Chen et al. 2023)", "note": "illustration"})
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 2, figsize=(11, 6.6))
ext = geoout.extent(transform, grid.shape)
im = axes[0].imshow(grid, extent=ext, cmap="YlOrBr", vmin=np.nanpercentile(grid, 2), vmax=np.nanpercentile(grid, 98))
reg.boundary.plot(ax=axes[0], color="#555", lw=0.4)
axes[0].set_title("Predicted SOC stock, 5 km cells (AlphaEarth 2018)", fontsize=10)
plt.colorbar(im, ax=axes[0], shrink=0.7, label="kg m$^{-2}$ (0-20 cm)")
sp = gpd.GeoDataFrame(pts_s, geometry=gpd.points_from_xy(pts_s.lon, pts_s.lat), crs=4326).to_crs(3035)
reg.boundary.plot(ax=axes[1], color="#555", lw=0.4)
sp.plot(ax=axes[1], column="soc_stock", cmap="YlOrBr", markersize=6, vmin=np.nanpercentile(grid, 2),
        vmax=np.nanpercentile(grid, 98))
axes[1].set_title(f"LUCAS 2018 samples used for training (n={len(sp)})", fontsize=10)
for ax in axes:
    ax.set_axis_off()
fig.text(0.01, 0.01, "Embeddings: " + aef.ATTRIBUTION + " Samples: Chen et al. (2023), LUCAS Soil 2018. "
         "Boundaries: ISTAT. Illustration only, not a soil map.", fontsize=6.5, color="#555")
fig.tight_layout()
fig.savefig(root / "docs" / "figures" / "soil_carbon_map.png", dpi=140)
print("done")
