# geofm-italy

[![CI](https://github.com/mvittorio-dev/geofm-italy/actions/workflows/ci.yml/badge.svg)](https://github.com/mvittorio-dev/geofm-italy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Do the new AI models for satellite imagery actually work on real Italian problems? This repo tests them, in ways designed to catch them out.**

![overview](docs/figures/overview.png)

## In plain words

**What is being tested.** Tech companies and space agencies have released *foundation models* for satellite imagery. They work a bit like the large language models behind chatbots. Instead of reading text, these models have studied years of satellite images of the whole planet. For every small patch of land (10 × 10 m) they produce a short list of numbers, called an *embedding*, that summarises what the patch looks like and how it changes through the year. To answer your own question, such as where the soil holds the most carbon or where landslides happened, you no longer train a big model from scratch. You give a simple model a few hundred examples and let it learn from those numbers.

**Why test them.** The promise is good maps from very few examples. But many published results use an easy test: the examples used to check the model sit right next to the examples it learned from, and neighbouring places look alike. It is a bit like sitting an exam with the answer sheet on the next desk. Here every model is tested **in a part of Italy it has never seen**, and the easy test is shown alongside so the gap is visible.

**How.** Five Italian questions, only open data, and the same rules for every model:

- **New places, not just new pixels.** Train in some regions, test in another (Roberts et al., 2017; Ploton et al., 2020).
- **Few examples.** Scores with 50 labelled examples up to a few thousand, because examples are what users are short of.
- **Same simple tools.** Every model's numbers go through the same three simple models (a linear model, nearest neighbours, a random forest). The comparison is between the satellite models, not the tuning effort.
- **A plain baseline.** Raw satellite bands, or just the coordinates. A foundation model that cannot beat them is not worth its cost.

## What we found so far

| Question | Status | Answer so far |
|---|---|---|
| **How much carbon is in the topsoil?** | done (AlphaEarth) | The satellite summary explains about **a third** of the variation in a region it never saw. Location alone does **worse than guessing the average** there. |
| **Where did the May 2023 landslides happen?** | done (AlphaEarth) | Found with an AUC of **0.98** in valleys it never saw, and 0.92 with only 50 examples. **But** the picture from the year *before* the rain already scored 0.93: much of the skill is knowing *where landslides tend to happen*. |
| How much new land was built on in 2025, by municipality? | pipeline ready, run pending | – |
| Farmland, forest or town? (land cover) | code ready, run pending | – |
| Where are the ground-mounted solar farms in Puglia? | code ready, run pending | – |

So far only Google DeepMind's **AlphaEarth** has been scored. NASA/IBM's **Prithvi-EO-2.0**, IBM/ESA's **TerraMind** and plain **Sentinel-2** bands are next. They run on GitHub's machines through the [study workflow](.github/workflows/study.yml), and their results arrive as pull requests. No numbers are filled in by hand.

## Which model should I use?

**→ [The full comparison guide](docs/model-comparison.md)** covers eight models side by side, what independent benchmarks found, and a decision table by situation. In short:

| If you… | Start with |
|---|---|
| have few examples, no GPU, and yearly maps are enough | **AlphaEarth** (or the fully open **TESSERA**): download the embeddings, fit a simple model |
| need a specific date (a flood, a fire, the week after a storm) | **TerraMind**, **Prithvi-EO-2.0** or **OlmoEarth** run on that date's images |
| work with very sharp RGB imagery (under 1 m) | general vision models such as **DINOv3** |
| have thousands of examples and a GPU | fine-tune a foundation model *and* train a U-Net from scratch; keep the winner |

Independent benchmarks agree on one thing: **no single model wins everywhere** (Simumba et al., 2025), and a well-trained task-specific model often matches a foundation model (Marsocci et al., 2024).

---

## Study 3: carbon in the topsoil

**The question.** Soil carbon matters for climate policy and farming, but measuring it means digging. Can a satellite summary of how the land looked through 2018 estimate how much organic carbon the topsoil holds, including in a part of Italy the model never saw?

**The data.** 1,078 soil samples from the EU's LUCAS 2018 field survey in Italy with carbon stock estimates (Chen et al., 2023; top 20 cm). Italy is split into four areas (North, Centre, South, Islands); each is tested by a model trained on the other three.

![soil carbon: new area vs random test](docs/figures/soil_carbon_gap.png)

**What it means**

- **The satellite summary carries real soil information.** A plain linear model explains about a third of the variation (R² 0.32) in an area it never saw.
- **Location alone is a trap.** With the usual random test, coordinates look mildly useful (R² 0.11), because nearby samples resemble each other. In a new area the same model is *worse than guessing the national average* (R² −0.22). This is exactly what the new-area test is there to catch.
- **The North is hardest** (R² 0.16, against 0.35-0.40 elsewhere). It mixes Alpine soils with the intensively farmed Po plain, and a model trained elsewhere has seen little of either.
- **Expect a ceiling.** Soil carbon depends on climate, rock and land-use history, which a satellite sees only indirectly. These numbers are a baseline to beat, not a soil map.

![soil carbon by area](docs/figures/soil_carbon_areas.png)

![soil carbon map](docs/figures/soil_carbon_map.png)

<details><summary>How many examples are needed? (and the exact numbers)</summary>

![soil carbon vs number of examples](docs/figures/soil_carbon_labels.png)

| Features | Best simple model | R² (log SOC stock), new area | R², random test | R², new area, 100 examples |
|---|---|---|---|---|
| AlphaEarth 2018 | linear | 0.32 | 0.41 | 0.22 |
| AlphaEarth 2018 + location | forest | 0.31 | 0.45 | 0.20 |
| Location only | linear | -0.22 | 0.11 | -0.29 |

The target is the logarithm of carbon stock, because a few very rich soils would otherwise dominate.
</details>

## Study 5: the landslides of May 2023 in Emilia-Romagna

**What happened.** In May 2023, two spells of extreme rain hit Emilia-Romagna, causing widespread flooding and tens of thousands of landslides in the Apennine hills. Different teams counted them differently. 47,523 were mapped by hand from satellite images (Ferrario and Livio, 2024). The regional inventory, now the official reference, has 80,997 landslide outlines (Berti et al., 2025).

**The data used here.** An automated inventory built from PlanetScope images (Filipponi et al., 2024). It detects *potential* landslides from the loss of vegetation between before and after the event, and records 142,967 outlines. That is **not a count of landslides**: one landslide can be split into several outlines, and some outlines are false alarms. So we kept only 3,000 of the larger ones (at least 900 m²) with above-median confidence, and compared them with 3,000 random hill points nearby (within 2 km of a mapped landslide, at least 60 m from any). The area is cut into five west-to-east bands; each band is tested by a model trained on the other four.

![landslides: new area vs random test](docs/figures/landslides_gap.png)

**What it means**

- **Most of the signal was there before the rain.** The embedding from 2022, a year *before* the event, already tells future landslide spots from other hill points with an AUC of 0.93. It is recognising *where landslides happen*: steep slopes, certain land covers, earlier failures. Adding 2023 lifts the score to 0.98, so the event itself adds a modest amount on top.
- **Two years side by side beat their difference.** Subtracting 2022 from 2023 (AUC 0.94) throws away information a model can use when it sees both years.
- **It travels well between valleys.** New-area and random-test scores are nearly the same, and 50 examples already give 0.92.
- **What this test does not show.** The comparison points were not matched on slope, so part of the score is "steep versus gentle". The inventory was itself made from vegetation loss in satellite images, so this measures agreement with that inventory, not with field surveys. A harder test, with comparison points matched on slope and land cover, is next.

![landslide map](docs/figures/landslides_map.png)

The map shows something the scores hide: **the model marks far more ground as likely than was mapped.** That fits the point above. It has learned which slopes are *prone* to sliding, and in May 2023 only some of them slid.

<details><summary>Where it works, how many examples are needed, and the exact numbers</summary>

![landslides by band](docs/figures/landslides_areas.png)

![landslides vs number of examples](docs/figures/landslides_labels.png)

| Features | Best simple model | AUC, new area | AUC, random test | AUC, new area, 50 examples |
|---|---|---|---|---|
| AlphaEarth 2022 + 2023 | linear | 0.98 | 0.98 | 0.92 |
| AlphaEarth 2023 | linear | 0.97 | 0.98 | 0.93 |
| AlphaEarth change 2023-2022 | forest | 0.94 | 0.95 | 0.89 |
| AlphaEarth 2022 | forest | 0.93 | 0.94 | 0.85 |
</details>

## Studies 1, 2 and 4 (ready to run)

- **1. Land take.** ISPRA, Italy's environmental agency, reports that sealed surfaces (buildings, roads, car parks) covered 7.19% of Italy in 2025. Its 10 m maps of change could not be downloaded when this repo was built: the data server returned errors. So this test works by municipality. It checks whether the change in AlphaEarth between 2024 and 2025 ranks municipalities by ISPRA's hectares of new land take. Two honest baselines sit alongside: municipality size alone, since big municipalities record more of everything, and hectares per km², which removes size ([`land_take.py`](src/geofm_italy/studies/land_take.py)).
- **2. Land cover.** The main land cover recorded by surveyors at LUCAS 2022 field points (8 classes, from farmland to water). It tests few examples, a north-to-south transfer, and foundation models against plain Sentinel-2 bands ([`land_cover.py`](src/geofm_italy/studies/land_cover.py)).
- **4. Solar farms on farmland.** ISPRA singles out ground-mounted solar panels as a main driver of new land take, with the largest increases around Foggia. Labels are solar plants of at least 1 ha mapped in OpenStreetMap in Puglia, tested in four north-south bands ([`solar.py`](src/geofm_italy/studies/solar.py)). OpenStreetMap is incomplete, and maps made from it carry that caveat.

## Learning with this repo

If you are studying geospatial AI, this repo doubles as a course module: what embeddings are, why every model must be tested in a part of Italy it has never seen, how many labels are enough, and what a model is really recognising (with exercises that run offline on the cached data). The questions and exercises are in [LEARNING.md](LEARNING.md), with answer sketches you can open after trying them. Corrections and better answers are welcome.

## Glossary

| Term | Meaning |
|---|---|
| **Foundation model** | A large AI model trained once on huge amounts of data, then reused for many tasks |
| **Embedding** | The short list of numbers a model produces to summarise a patch of land (64 numbers for AlphaEarth) |
| **Label / example** | A place where the answer is known, such as a soil sample or a mapped landslide |
| **New-area test** (spatial hold-out) | Train in some regions, test in another; the honest test for a map used somewhere new |
| **Random test** (random split) | Test points chosen at random, often right next to training points; usually flattering |
| **R²** | Share of the variation explained: 1 is perfect, 0 is no better than the average, below 0 is worse |
| **AUC** | How often the model ranks a real case above a non-case: 0.5 is a coin flip, 1 is perfect |
| **Frozen features** | Using a model's embeddings as they are, without retraining the model itself |
| **Fine-tuning** | Letting a model's internals adjust to a new task; needs more labels and a GPU, usually scores higher |

---

## For developers

### The models in this repo

| Model | What you get | Input | Licence | How this repo uses it |
|---|---|---|---|---|
| **AlphaEarth Foundations** (Brown et al., 2025) | A 64-number embedding per 10 m pixel per year, precomputed by Google | Optical, radar, LiDAR and more, already fused | CC BY 4.0 | Read from the public GeoZarr mosaic on Source Cooperative, no account needed ([`aef.py`](src/geofm_italy/aef.py)) |
| **Prithvi-EO-2.0** (Szwarcman et al., 2024) | A 300M/600M-parameter vision transformer pretrained on Harmonized Landsat-Sentinel-2 | 6 bands, 30 m (we feed 10 m Sentinel-2) | Apache-2.0 | Frozen backbone through TerraTorch ([`fm.py`](src/geofm_italy/fm.py)) |
| **TerraMind 1.0** (Jakubik et al., 2025) | Any-to-any multimodal model, tiny to large | Sentinel-2 L2A, Sentinel-1, DEM, ... | Apache-2.0 | Frozen backbone, S2L2A modality |
| Sentinel-2 bands | Plain reflectance, 12 bands | – | Copernicus open data | Baseline |

AlphaEarth is the odd one out: you never run it, you download its output. That makes it cheap to use (the 1,078 soil samples took 35 seconds to read), but you cannot fine-tune it or feed it imagery from a date or sensor of your choice.

### Using it

```bash
pip install -e ".[gis]"                 # AlphaEarth studies; add ".[fm]" for Prithvi / TerraMind
geofm-italy points soil_carbon          # build the labelled points from the open source
geofm-italy aef soil_carbon 2018        # read AlphaEarth embeddings for those points
geofm-italy score soil_carbon           # results/, docs/figures/, Markdown table
geofm-italy figures                     # redraw every figure from saved results (no rescoring)
python examples/draw_maps.py            # redraw the two maps from docs/sample_outputs
python scripts/fm_features.py soil_carbon --models "TerraMind 1.0 tiny" "Prithvi-EO-2.0 300M"
geofm-italy land_take --regions Puglia Veneto   # study 1, end to end, by municipality
```

**Adding a model** takes one Parquet file in `data/features/<study>/`: an `id` column plus one column per feature. The next `geofm-italy score` includes it. Points, features and results are plain Parquet files, so the comparison can be checked without rerunning anything. When a feature set covers only some of the points (the foundation models run on a capped sample), every feature set is scored on that same subset, so the rows stay comparable.

**On GitHub,** *Actions → Run a study (pull request)* builds a study end to end, including the Sentinel-2 and foundation-model features, and opens a pull request with the results. *Probe data sources* is a read-only check of a download link.

**Figures** use a fixed, colour-blind-checked palette. A model keeps its colour in every chart, every series is labelled by name, and baselines are grey ([`plots.py`](src/geofm_italy/plots.py)).

### GIS outputs

Everything spatial is in standard formats that open directly in QGIS, ArcGIS Pro and GeoLibre, and in Python with rasterio or geopandas:

| File | What |
|---|---|
| `docs/sample_outputs/soil_carbon_pred_5km.tif` | Predicted topsoil carbon stock, 5 km, EPSG:3035 (illustration) |
| `docs/sample_outputs/landslide_probability_10m.tif` | Landslide probability, 10 m, one window, EPSG:4326 |
| `docs/sample_outputs/landslides_window.gpkg` | Inventory outlines in that window |
| `data/points/*.parquet` | Labelled points (lon, lat, label, test area) |

### Other uses, in the rest of the portfolio

The same evaluation code is meant to back short GeoAI sections in the other repos:

- **[solar-siting](https://github.com/mvittorio-dev/solar-siting):** existing solar farms.
- **[flaring-methane-watch](https://github.com/mvittorio-dev/flaring-methane-watch) and [oil-gas-leak-watch](https://github.com/mvittorio-dev/oil-gas-leak-watch):** well pads and pipeline corridors.
- **[maritime-domain-awareness](https://github.com/mvittorio-dev/maritime-domain-awareness):** ships and slicks from Sentinel-1 through TerraMind.
- **[conflict-early-warning](https://github.com/mvittorio-dev/conflict-early-warning):** building damage.
- **[dasymetric-mapping](https://github.com/mvittorio-dev/dasymetric-mapping):** built-up density as an input for distributing population.

### Data and licences

| Data | Source | Licence |
|---|---|---|
| AlphaEarth Foundations Satellite Embedding | Google and Google DeepMind; mosaic by Taylor Geospatial Engine on Source Cooperative (not an official Google copy) | CC BY 4.0. "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind." |
| LUCAS Soil 2018 BD and SOC stocks | Chen et al. (2023), doi:10.5281/zenodo.10211884 | CC BY 4.0 |
| Landslide inventory, Emilia-Romagna May 2023 | Filipponi et al. (2024), doi:10.5281/zenodo.14199336 | CC BY 4.0 for the record; the PlanetScope imagery it was derived from is CC BY-NC-SA 2.0, so treat the outlines as non-commercial |
| LUCAS 2022 microdata | Eurostat | Reuse with acknowledgement (Eurostat policy) |
| Land take indicators 2006-2025 | ISPRA/SNPA, Rapporto 2026 | CC BY 4.0 IT |
| Region and municipality outlines | ISTAT, via openpolis/geojson-italy | CC BY 4.0 |
| Solar plants | OpenStreetMap contributors | ODbL |
| Sentinel-2 L2A | Copernicus, via Element 84 Earth Search | Copernicus open data |

The code is under the MIT licence.

### References

- Berti, M., Pizziolo, M., Scaroni, M., et al. (2025). RER2023: the landslide inventory dataset of the May 2023 Emilia-Romagna meteorological event. *Earth System Science Data*, 17, 1055-1074. https://doi.org/10.5194/essd-17-1055-2025
- Brown, C. F., Kazmierski, M. R., Pasquarella, V. J., et al. (2025). AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping from sparse label data. arXiv:2507.22291.
- Chen, S., et al. (2023). European soil bulk density and organic carbon stock database using LUCAS Soil 2018 [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10211884
- d'Andrimont, R., Yordanov, M., Sedano, F., et al. (2024). Advances in LUCAS Copernicus 2022: enhancing Earth observations with comprehensive in situ data on EU land cover and use. *Earth System Science Data*, 16, 5723-5735. https://doi.org/10.5194/essd-16-5723-2024
- Feng, Z., Atzberger, C., Jaffer, S., et al. (2025). TESSERA: Precomputed FAIR global pixel embeddings for Earth representation and analysis. arXiv:2506.20380.
- Ferrario, M. F., and Livio, F. (2024). Rapid mapping of landslides induced by heavy rainfall in the Emilia-Romagna (Italy) region in May 2023. *Remote Sensing*, 16, 122. https://doi.org/10.3390/rs16010122
- Filipponi, F., Iadanza, C., Vivaldi, V., Zucca, F., Meisina, C., Ferrario, M. F., et al. (2024). Rapid mapping inventories of landslides triggered by heavy rainfall in the Emilia-Romagna region (Italy) during May 2023 [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14199336
- Herzog, H., Bastani, F., Zhang, Y., et al. (2025). OlmoEarth: Stable latent image modeling for multimodal Earth observation. arXiv:2511.13655.
- Jakubik, J., Yang, F., Blumenstiel, B., et al. (2025). TerraMind: Large-scale generative multimodality for Earth observation. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 7383-7394. arXiv:2504.11171.
- Marsocci, V., Jia, Y., Le Bellier, G., et al. (2024). PANGAEA: A global and inclusive benchmark for geospatial foundation models. arXiv:2412.04204.
- Ploton, P., Mortier, F., Réjou-Méchain, M., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11, 4540. https://doi.org/10.1038/s41467-020-18321-y
- Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40, 913-929. https://doi.org/10.1111/ecog.02881
- Simumba, N., Lehmann, N., Fraccaro, P., et al. (2025). GEO-Bench-2: From performance to capability, rethinking evaluation in geospatial AI. arXiv:2511.15658.
- SNPA (2026). *Consumo di suolo, ecosistemi urbani e stato del territorio. Edizione 2026*. Report ambientali SNPA 50/2026.
- Szwarcman, D., Roy, S., Fraccaro, P., et al. (2024). Prithvi-EO-2.0: A versatile multi-temporal foundation model for Earth observation applications. arXiv:2412.02732.
