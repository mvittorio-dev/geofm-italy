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
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import draw_maps  # noqa: E402

draw_maps.soil_map()
print("done")
