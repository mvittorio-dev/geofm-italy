# geofm-italy

[![CI](https://github.com/mvittorio-dev/geofm-italy/actions/workflows/ci.yml/badge.svg)](https://github.com/mvittorio-dev/geofm-italy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Testing Earth-observation foundation models on Italian land and soil questions, with tests that try to break them.**

Foundation models for satellite imagery, such as Google DeepMind's AlphaEarth Foundations, NASA and IBM's Prithvi-EO-2.0 and IBM and ESA's TerraMind, promise good maps from a handful of labels. This repo checks that promise on five Italian problems, using only open data and one evaluation protocol for every model:

- **New places, not just new pixels.** Every score is reported twice. "New area" means trained in some parts of Italy and tested in a region the model never saw. "Random split" is the usual random cross-validation, where test points sit next to training points. The gap between the two shows how much a map will disappoint when it is used somewhere new (Roberts et al., 2017; Ploton et al., 2020).
- **Few labels.** Every model is scored with 50 to a few thousand labels, because labels are what users are short of.
- **Same simple heads.** Each feature set gets the same three heads: a linear model, k-nearest neighbours and a random forest. The comparison is between the features, not between tuning efforts.

## Results so far

| Study | Ground truth (open) | Status | Headline |
|---|---|---|---|
| 1. Land take 2025, by municipality | ISPRA/SNPA national monitoring, Rapporto 2026 | pipeline ready (`geofm-italy land_take`), first run pending | – |
| 2. Land cover across Italy | Eurostat LUCAS 2022 field survey | code ready, first run pending | – |
| 3. **Topsoil organic carbon** | LUCAS Soil 2018 carbon stocks (Chen et al., 2023) | **done** (AlphaEarth) | R² 0.32 in unseen macro-areas; location alone fails |
| 4. Ground-mounted solar on farmland, Puglia | OpenStreetMap solar plants | code ready, first run pending | – |
| 5. **Landslides of May 2023, Emilia-Romagna** | Rapid-mapping inventory (Filipponi et al., 2024) | **done** (AlphaEarth) | AUC 0.98 in unseen valleys, but 0.93 from the year *before* |

Prithvi-EO-2.0, TerraMind and a raw Sentinel-2 baseline are scored on the same points by the [study workflow](.github/workflows/study.yml). It needs Sentinel-2 imagery and the model weights, so it runs on GitHub's machines, and its results arrive as pull requests. Rows for those models are added to the tables when they arrive. No numbers are filled in by hand.

## The models

| Model | What you get | Input | Licence | How this repo uses it |
|---|---|---|---|---|
| **AlphaEarth Foundations** (Brown et al., 2025) | A 64-number embedding per 10 m pixel per year, 2017-2025, precomputed by Google | Optical, radar, LiDAR and more, already fused | CC BY 4.0 | Read from the public GeoZarr mosaic on Source Cooperative, no account needed ([`aef.py`](src/geofm_italy/aef.py)) |
| **Prithvi-EO-2.0** (Szwarcman et al., 2024) | A 300M/600M-parameter vision transformer pretrained on Harmonized Landsat-Sentinel-2 | 6 bands, 30 m (we feed 10 m Sentinel-2) | Apache-2.0 | Frozen backbone through TerraTorch ([`fm.py`](src/geofm_italy/fm.py)) |
| **TerraMind 1.0** (Jakubik et al., 2025) | Any-to-any multimodal model, tiny to large | Sentinel-2 L2A, Sentinel-1, DEM, ... | Apache-2.0 | Frozen backbone, S2L2A modality |
| Sentinel-2 bands | Plain reflectance, 12 bands | – | Copernicus open data | Baseline: if a foundation model cannot beat this, it is not earning its cost |

AlphaEarth is the odd one out: you never run it, you download its output. That makes it cheap to use (the 1,078 soil samples took 35 seconds to read). It also means you cannot fine-tune it, or feed it imagery from a date or sensor of your choice.

## Study 3: topsoil organic carbon

**Question.** Does a 64-number summary of how the land looked through 2018 predict how much organic carbon is stored in its topsoil? Does it predict it in a part of Italy the model never saw?

**Data.** We used the 1,078 LUCAS Soil 2018 samples in Italy that have bulk density and carbon stock estimates (Chen et al., 2023; topsoil 0-20 cm). Soil carbon stock is skewed, so the target is its logarithm. There are four test areas: Nord, Centro, Sud and Isole.

![score vs labels](docs/figures/soil_carbon_labels.png)

| Features | Best head | R² (log SOC stock), new area | R², random split | R², new area, 100 labels |
|---|---|---|---|---|
| AlphaEarth 2018 | linear | 0.32 | 0.41 | 0.22 |
| AlphaEarth 2018 + location | forest | 0.31 | 0.45 | 0.20 |
| Location only | linear | -0.22 | 0.11 | -0.29 |

**What it means**

- **The embedding carries real soil information.** A plain linear model explains about a third of the variance in log carbon stock in a macro-area it never saw.
- **Location alone does not transfer.** With a random split, longitude and latitude look mildly useful (R² 0.11), because nearby samples resemble each other. Moved to a new part of the country, the location-only model is worse than predicting the average (R² -0.22). This is exactly the trap the spatial test is there to catch.
- **The north is hardest.** The linear model scores 0.35 in Centro, 0.35 in Isole, 0.40 in Sud and 0.16 in Nord. The north mixes Alpine soils with the intensively farmed Po plain, and a model trained elsewhere has seen little of either.
- **The ceiling is low, as expected.** Carbon depends on climate, parent material and land-use history, which a satellite sees only indirectly. These numbers are a baseline to beat with the other models and with covariates, not a soil map.

![held-out areas](docs/figures/soil_carbon_areas.png)

The map below applies the linear model to a 5 km grid over Italy. Higher predictions follow the Alps and Apennines and lower ones follow the plains and the drier south, a pattern consistent with the samples. It is an illustration only: one pixel per 25 km², and no depth or rock-fragment information. The GeoTIFF is in [`docs/sample_outputs`](docs/sample_outputs).

![soil carbon map](docs/figures/soil_carbon_map.png)

## Study 5: landslides of May 2023 in Emilia-Romagna

**Question.** In May 2023, prolonged heavy rain triggered tens of thousands of landslides in the hills of Emilia-Romagna. Can the change in the yearly embedding from 2022 to 2023 find them?

**Data**

- **Landslides:** the PlanetScope rapid-mapping inventory (Filipponi et al., 2024), 142,967 polygons. We kept 3,000 landslides of at least 900 m² with above-median mapping confidence.
- **Comparison points:** 3,000 random points in the same hills, within 2 km of a mapped landslide but at least 60 m from any.
- **Test areas:** five west-east bands; each band is held out in turn.

![score vs labels](docs/figures/landslides_labels.png)

| Features | Best head | AUC, new area | AUC, random split | AUC, new area, 50 labels |
|---|---|---|---|---|
| AlphaEarth 2022 + 2023 | linear | 0.98 | 0.98 | 0.92 |
| AlphaEarth 2023 | linear | 0.97 | 0.98 | 0.93 |
| AlphaEarth change 2023-2022 | forest | 0.94 | 0.95 | 0.89 |
| AlphaEarth 2022 | forest | 0.93 | 0.94 | 0.85 |

**What it means**

- **Most of the signal was there before the rain.** The 2022 embedding, recorded a year before the event, already separates future landslides from other hill points with an AUC of 0.93. It is picking up *where* landslides happen: slope, land cover and earlier failures. Adding 2023 lifts the AUC to 0.98, so the event itself adds only a modest increase on top of susceptibility.
- **The embedding difference alone is weaker** (AUC 0.94) than the two years side by side. Plain differencing throws away information that a model can use when it sees both years.
- **It transfers well between valleys.** The new-area and random-split scores are nearly identical. With 50 labels it still reaches 0.92.
- **What this test does not show.** The comparison points are not matched on slope, so part of the score is "steep versus gentle". The inventory was itself mapped semi-automatically from vegetation loss. These scores measure agreement with that inventory, not with field surveys. A harder test, with comparison points matched on slope and land cover, is the next step.

The window below is about 6 × 6 km at 44.12-44.17° N, 11.81-11.89° E, where the inventory is densest. It shows the 2022-to-2023 embedding change and the predicted probability next to the mapped landslides. These pixels lie inside the area the model was trained on, so the window shows what the model learned, not how well it does somewhere new.

![landslide map](docs/figures/landslides_map.png)

## Studies 1, 2 and 4 (code ready, first runs pending)

- **1. Land take.** ISPRA reports that sealed surfaces reached 7.19% of Italy in 2025. ISPRA's 10 m change rasters could not be downloaded when this repo was built: the SINAnet data repository returned errors. So the test works at municipality level. For each municipality it reads the AlphaEarth embeddings for 2024 and 2025 at fixed random points, then checks whether their change ranks municipalities by ISPRA's hectares of new land take in 2025 ([`land_take.py`](src/geofm_italy/studies/land_take.py)). Municipality area alone is scored as a baseline, because large municipalities record more hectares of anything, and the test is repeated on hectares per km², which removes size.
- **2. Land cover.** This uses the main land cover class at LUCAS 2022 field points in Italy (8 classes) and tests three things: few labels, a north-to-south transfer, and how the foundation models compare with raw Sentinel-2 bands ([`land_cover.py`](src/geofm_italy/studies/land_cover.py)).
- **4. Solar farms on farmland.** ISPRA singles out ground-mounted photovoltaics as a main driver of new land take, with the largest increases around Foggia. The labels are solar plant outlines of at least 1 ha mapped in OpenStreetMap in Puglia, tested in four north-south bands ([`solar.py`](src/geofm_italy/studies/solar.py)). OSM is incomplete, and maps made from it carry that caveat.

The original plan for study 4 was to train on ISPRA's new national map of "recoverable" sealed areas (more than 2,100 km²). Only summary tables and pictures of that map are published, not the map itself, so we switched to solar farms.

## Using it

```bash
pip install -e ".[gis]"                 # AlphaEarth studies; add ".[fm]" for Prithvi / TerraMind
geofm-italy points soil_carbon          # build the labelled points from the open source
geofm-italy aef soil_carbon 2018        # read AlphaEarth embeddings for those points
geofm-italy score soil_carbon           # results/, docs/figures/, Markdown table
python scripts/fm_features.py soil_carbon --models "TerraMind 1.0 tiny" "Prithvi-EO-2.0 300M"
geofm-italy land_take --regions Puglia Veneto   # study 1, end to end, by municipality
```

**Adding a model** takes one Parquet file in `data/features/<study>/`: an `id` column plus one column per feature. The next `geofm-italy score` includes it. Points, features and results are kept as plain Parquet files, so the comparison can be checked without rerunning anything. When a feature set covers only some of the points (the foundation models are run on a capped sample), every feature set is scored on that same subset, so the rows stay comparable.

**On GitHub,** *Actions → Run a study (pull request)* builds a study end to end, including the Sentinel-2 and foundation-model features, and opens a pull request with the results. *Probe data sources* is a read-only check of a download link.

## GIS outputs

Everything spatial is written in standard formats that open directly in QGIS, ArcGIS Pro and GeoLibre, and in Python with rasterio or geopandas:

| File | What |
|---|---|
| `docs/sample_outputs/soil_carbon_pred_5km.tif` | Predicted topsoil carbon stock, 5 km, EPSG:3035 (illustration) |
| `docs/sample_outputs/landslide_probability_10m.tif` | Landslide probability, 10 m, one window, EPSG:4326 |
| `docs/sample_outputs/landslides_window.gpkg` | Inventory outlines in that window |
| `data/points/*.parquet` | Labelled points (lon, lat, label, test area) |

## Other uses, in the rest of the portfolio

The same evaluation code is meant to back short GeoAI sections in the other repos:

- **[solar-siting](https://github.com/mvittorio-dev/solar-siting):** existing solar farms.
- **[flaring-methane-watch](https://github.com/mvittorio-dev/flaring-methane-watch) and [oil-gas-leak-watch](https://github.com/mvittorio-dev/oil-gas-leak-watch):** well pads and pipeline corridors.
- **[maritime-domain-awareness](https://github.com/mvittorio-dev/maritime-domain-awareness):** ships and slicks from Sentinel-1 through TerraMind.
- **[conflict-early-warning](https://github.com/mvittorio-dev/conflict-early-warning):** building damage.
- **[dasymetric-mapping](https://github.com/mvittorio-dev/dasymetric-mapping):** built-up density as an input for distributing population.

## Data and licences

| Data | Source | Licence |
|---|---|---|
| AlphaEarth Foundations Satellite Embedding | Google and Google DeepMind; mosaic by Taylor Geospatial Engine on Source Cooperative (not an official Google copy) | CC BY 4.0. "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind." |
| LUCAS Soil 2018 BD and SOC stocks | Chen et al. (2023), doi:10.5281/zenodo.10211884 | CC BY 4.0 |
| Landslide inventory, Emilia-Romagna May 2023 | Filipponi et al. (2024), doi:10.5281/zenodo.14199336 | CC BY 4.0 |
| LUCAS 2022 microdata | Eurostat | Reuse with acknowledgement (Eurostat policy) |
| Land take indicators 2006-2025 | ISPRA/SNPA, Rapporto 2026 | CC BY 4.0 IT |
| Region and municipality outlines | ISTAT, via openpolis/geojson-italy | CC BY 4.0 |
| Solar plants | OpenStreetMap contributors | ODbL |
| Sentinel-2 L2A | Copernicus, via Element 84 Earth Search | Copernicus open data |

The code is under the MIT licence.

## References

- Brown, C. F., Kazmierski, M. R., Pasquarella, V. J., et al. (2025). AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping from sparse label data. arXiv:2507.22291.
- Chen, S., et al. (2023). European soil bulk density and organic carbon stock database using LUCAS Soil 2018 [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10211884
- d'Andrimont, R., Yordanov, M., Sedano, F., et al. (2024). Advances in LUCAS Copernicus 2022: enhancing Earth observations with comprehensive in situ data on EU land cover and use. *Earth System Science Data*, 16, 5723-5735. https://doi.org/10.5194/essd-16-5723-2024
- Filipponi, F., Iadanza, C., Vivaldi, V., Zucca, F., Meisina, C., Ferrario, M. F., et al. (2024). Rapid mapping inventories of landslides triggered by heavy rainfall in the Emilia-Romagna region (Italy) during May 2023 [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14199336
- Jakubik, J., Yang, F., Blumenstiel, B., et al. (2025). TerraMind: Large-scale generative multimodality for Earth observation. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 7383-7394. arXiv:2504.11171.
- Marsocci, V., Jia, Y., Le Bellier, G., et al. (2024). PANGAEA: A global and inclusive benchmark for geospatial foundation models. arXiv:2412.04204.
- Ploton, P., Mortier, F., Réjou-Méchain, M., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11, 4540. https://doi.org/10.1038/s41467-020-18321-y
- Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40, 913-929. https://doi.org/10.1111/ecog.02881
- Simumba, N., Lehmann, N., Fraccaro, P., et al. (2025). GEO-Bench-2: From performance to capability, rethinking evaluation in geospatial AI. arXiv:2511.15658.
- SNPA (2026). *Consumo di suolo, ecosistemi urbani e stato del territorio. Edizione 2026*. Report ambientali SNPA 50/2026.
- Szwarcman, D., Roy, S., Fraccaro, P., et al. (2024). Prithvi-EO-2.0: A versatile multi-temporal foundation model for Earth observation applications. arXiv:2412.02732.
