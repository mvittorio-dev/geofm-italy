"""Redraw the two README maps from the files already in the repo (no model run, no downloads
except the ISTAT region outlines).

    python examples/draw_maps.py

- docs/figures/soil_carbon_map.png  from docs/sample_outputs/soil_carbon_pred_5km.tif and
  data/points/soil_carbon.parquet
- docs/figures/landslides_map.png   from docs/sample_outputs/landslide_probability_10m.tif and
  docs/sample_outputs/landslides_window.gpkg

The GeoTIFF and GeoPackage are produced by examples/soil_carbon_map.py and
examples/landslide_map.py; this script only draws them.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from geofm_italy import plots, regions, store  # noqa: E402

OUT = store.ROOT / "docs" / "sample_outputs"
FIG = store.ROOT / "docs" / "figures"
BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BROWN = ["#fbf6ef", "#f1e2cc", "#e2c59d", "#cfa46e", "#b48147", "#93622d", "#70461b", "#4d2e0f"]


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def _scalebar(ax, km, lat, x0, y0, deg_per_km_lon):
    w = km * deg_per_km_lon
    ax.plot([x0, x0 + w], [y0, y0], color="white", lw=6, solid_capstyle="butt", zorder=4)
    ax.plot([x0, x0 + w], [y0, y0], color=plots.INK, lw=3, solid_capstyle="butt", zorder=5)
    ax.annotate(f"{km} km", (x0 + w / 2, y0), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                fontsize=8.5, color=plots.INK, zorder=5, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))


def soil_map():
    import geopandas as gpd
    import rasterio
    plt = plots._plt()
    with rasterio.open(OUT / "soil_carbon_pred_5km.tif") as r:
        a = r.read(1, masked=True).filled(np.nan)
        b = r.bounds
        crs = r.crs
    reg = regions.load_regions().to_crs(crs)
    pts = store.load_points("soil_carbon")
    g = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts["lon"], pts["lat"]), crs=4326).to_crs(crs)
    vmin, vmax = np.nanpercentile(a, 2), np.nanpercentile(a, 98)
    cm = _cmap(BROWN, "soil")
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.2))
    ext = (b.left, b.right, b.bottom, b.top)
    axes[0].imshow(a, extent=ext, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    reg.boundary.plot(ax=axes[0], color="white", lw=0.5)
    reg.boundary.plot(ax=axes[1], color="#bdbdbd", lw=0.5)
    sc = axes[1].scatter(g.geometry.x, g.geometry.y, c=g["soc_stock"], cmap=cm, vmin=vmin, vmax=vmax, s=11,
                         edgecolor=plots.INK2, linewidth=0.25)
    for ax, t in zip(axes, ["What the model predicts (5 km cells)", "What was measured (1,078 field samples)"]):
        ax.set_axis_off()
        ax.set_xlim(b.left, b.right)
        ax.set_ylim(b.bottom, b.top)
        ax.set_aspect("equal")
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color=plots.INK)
    cax = fig.add_axes([0.3, 0.12, 0.4, 0.022])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_label("organic carbon in the top 20 cm of soil (kg per m², darker = more)", color=plots.INK2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.8, bottom=0.18, wspace=0.05)
    plots._titles(fig, "Where is the soil carbon?",
                  "A simple model trained on the field samples (right) and AlphaEarth 2018 predicts carbon everywhere "
                  "(left). More carbon in the Alps and Apennines, less on the plains and in the drier south. "
                  "An illustration of the method, not an official soil map.",
                  "Samples: Chen et al. (2023), LUCAS Soil 2018. Embeddings: The AlphaEarth Foundations Satellite "
                  "Embedding dataset is produced by Google and Google DeepMind (CC BY 4.0). Boundaries: ISTAT.")
    fig.savefig(FIG / "soil_carbon_map.png", dpi=150)
    plt.close(fig)


def landslide_map():
    import geopandas as gpd
    import rasterio
    plt = plots._plt()
    with rasterio.open(OUT / "landslide_probability_10m.tif") as r:
        p = r.read(1, masked=True).filled(np.nan)
        b = r.bounds
    inv = gpd.read_file(OUT / "landslides_window.gpkg")
    lat = (b.top + b.bottom) / 2
    k = np.cos(np.radians(lat))
    ext = (b.left, b.right, b.bottom, b.top)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6))
    axes[0].add_patch(plt.Rectangle((b.left, b.bottom), b.right - b.left, b.top - b.bottom, color="#f3f3f3", zorder=0))
    inv.plot(ax=axes[0], color=plots.PALETTE[1], edgecolor="none")
    im = axes[1].imshow(p, extent=ext, cmap=_cmap(BLUE, "prob"), vmin=0, vmax=1, interpolation="nearest")
    titles = [f"What was mapped: {len(inv):,} landslide outlines", "What the model predicts from satellite embeddings"]
    for ax, t in zip(axes, titles):
        ax.set_xlim(b.left, b.right)
        ax.set_ylim(b.bottom, b.top)
        ax.set_aspect(1 / k)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d0d0d0")
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color=plots.INK)
        _scalebar(ax, 1, lat, b.left + 0.003, b.bottom + 0.003, 1 / (111.32 * k))
    cax = fig.add_axes([0.56, 0.13, 0.36, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.outline.set_visible(False)
    cb.set_label("predicted chance of a landslide (darker = more likely)", color=plots.INK2)
    fig.text(0.07, 0.15, "■", color=plots.PALETTE[1], fontsize=12, va="center")
    fig.text(0.09, 0.15, "landslide mapped after the May 2023 rains", fontsize=9, color=plots.INK2, va="center")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.78, bottom=0.2, wspace=0.08)
    plots._titles(fig, "Does the model see what the mappers saw?",
                  f"A 6 × 6 km area near {lat:.2f}° N, {(b.left + b.right) / 2:.2f}° E, in the Apennine hills of "
                  "Emilia-Romagna, where the inventory maps the most landslides. These pixels lie inside "
                  "the area used for training, so this shows what the model learned, not how it does somewhere new.",
                  "Inventory: Filipponi et al. (2024), automated mapping of potential landslides from PlanetScope "
                  "imagery. Embeddings: The AlphaEarth Foundations Satellite Embedding dataset is produced by Google "
                  "and Google DeepMind (CC BY 4.0).")
    fig.savefig(FIG / "landslides_map.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    soil_map()
    landslide_map()
    print("done")
