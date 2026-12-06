# Which GeoAI model for which job?

A practical guide to the main Earth-observation foundation models, written for people who
have to choose one: analysts, programme managers, GIS teams. It brings together three kinds
of evidence, and says which is which:

1. **Independent benchmarks** (PANGAEA, GEO-Bench-2), run by groups that test many models the same way.
2. **Developers' own reports.** These are useful, but every developer tests on tasks of its choosing.
3. **This repo's own tests on Italian data**, with a spatial hold-out. Only AlphaEarth has been
   scored so far. Prithvi-EO-2.0, TerraMind and plain Sentinel-2 bands are next, and their rows
   will be filled in by the [study workflow](../.github/workflows/study.yml), not by hand.

*Last checked: December 2026. This field moves fast; check the sources before a big decision.*

---

## The short answer

| Your situation | Start with | Why | Then compare with |
|---|---|---|---|
| Few labels (tens to a few hundred), no GPU, yearly maps are enough | **AlphaEarth** embeddings | Nothing to run: download 64 numbers per 10 m pixel per year and fit a simple model. Strong with few labels in its own paper and in our tests. | **TESSERA** (open, also precomputed), plain Sentinel-2 bands |
| You need a specific date (a flood, a fire, the week after a storm) | **TerraMind**, **Prithvi-EO-2.0** or **OlmoEarth** on that date's imagery | Yearly embeddings blur events inside the year; these models take the images you give them | A U-Net trained from scratch, if you have enough labels |
| Clouds are a problem, or you have radar (Sentinel-1) | **TerraMind** or **OlmoEarth** (multimodal); AlphaEarth already fuses radar into its yearly summary | They accept radar and optical together | Sentinel-1 bands alone |
| Very sharp imagery (under 1 m: aerial, drone, commercial satellites), mostly RGB | General vision models such as **DINOv3** or ConvNeXt | In GEO-Bench-2 they matched or beat Earth-specific models on high-resolution RGB data | Clay, DOFA |
| Multispectral pixel-level mapping (crop types, burn scars, land cover) | **Clay**, **TerraMind**, **Prithvi-EO-2.0** | These led GEO-Bench-2's multispectral and pixel-wise groups | Plain Sentinel-2 bands with a random forest |
| Seasons and time series matter (crops, phenology) | **TerraMind-Large**, Prithvi-EO-2.0 (multi-temporal), TESSERA | Built to read sequences of images | AlphaEarth (one summary per year) |
| Plenty of labels (thousands) and some GPU time | Fine-tune a foundation model **and** train a U-Net from scratch; keep the winner | With enough labels, task-specific models often catch up (PANGAEA) | — |
| You must run everything in-house, or sell the result | A model with open weights and a licence that allows your use: Prithvi-EO-2.0 and TerraMind are Apache-2.0 | AlphaEarth's embeddings are CC BY 4.0, but the model itself is not released, so you cannot run it on your own imagery | Check each licence (table below) |

**Two rules that hold whichever model you pick.**

- **Test it where you will use it.** A random train/test split puts test points next to
  training points and flatters every model. In this repo the random split overstated soil
  carbon accuracy by about a third (R² 0.41 vs 0.32), and made a location-only model look
  useful (0.11) when it was worse than useless in a new region (−0.22).
- **Always include a plain baseline** (raw satellite bands, or location). If the foundation
  model cannot beat it, it is not worth its cost.

---

## Two ways to use a foundation model

**1. Download its answers (precomputed embeddings).** Someone has already run the model over
the whole planet and published the result: for every 10 m patch of land and every year, a
short list of numbers (an *embedding*) that summarises what the patch looks like and how it
changes through the year. You only need a laptop. The catch is that you get what was computed
(one summary per year, from the sensors they chose) and you cannot adapt the model.
*Examples: AlphaEarth, TESSERA.*

**2. Run the model yourself.** You download the model and feed it the images you choose:
any date, any area. You can also *fine-tune* it (let its internals adjust to your task), which
usually helps. The catch: you need imagery pipelines, a GPU for anything large, and someone
who can run them. *Examples: Prithvi-EO-2.0, TerraMind, Clay, OlmoEarth, DOFA.*

---

## The models side by side

| | **AlphaEarth Foundations** | **TESSERA** | **Prithvi-EO-2.0** | **TerraMind 1.0** | **Clay v1** | **OlmoEarth** | **DOFA** | **DINOv3 / ConvNeXt** |
|---|---|---|---|---|---|---|---|---|
| **Made by** | Google DeepMind | Univ. of Cambridge | NASA and IBM | IBM and ESA | Clay (non-profit) | Ai2 | Academic (TUM and partners) | Meta / general computer vision |
| **How you use it** | Download embeddings | Download embeddings, or run it | Run it | Run it | Run it | Run it (or Ai2's platform) | Run it | Run it |
| **What it sees** | Optical, radar, LiDAR, climate and more, fused | Sentinel-1 and Sentinel-2 time series | Landsat/Sentinel-2 (HLS) bands, 30 m in pretraining | Sentinel-1, Sentinel-2, elevation, land cover and more | Many sensors and resolutions | Several satellite sensors over time, plus context maps such as OpenStreetMap | Any band set (adapts to the sensor) | Mainly RGB photos; DINOv3 has a satellite-trained variant |
| **Output** | 64 numbers per 10 m pixel per year (2017 onward) | 128 numbers per 10 m pixel per year | Image features for your task | Image features; can also generate one modality from another | Image features | Image features | Image features | Image features |
| **Time** | One summary per year | One summary per year | Single date or short sequences | Single date or sequences | Single date | Sequences | Single date | Single date |
| **Size** | Not released | Small, pixel-based | 300M and 600M parameters | Tiny to Large | ~86M (ViT-B) | Several sizes | ViT-B / ViT-L | Many sizes |
| **Can you fine-tune it?** | No | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| **Hardware** | Laptop | Laptop for embeddings | GPU recommended | GPU recommended (tiny runs on CPU) | GPU recommended | GPU recommended | GPU recommended | GPU recommended |
| **Licence** | Embeddings CC BY 4.0; model not released | Open code, weights and embeddings | Apache-2.0 | Apache-2.0 | Open; check terms | Open; check terms | Open; check terms | DINOv3: Meta's own licence; check terms |
| **Best at** | Accurate maps from few labels, at scale, with no ML infrastructure | Same idea as AlphaEarth, but fully open | Multispectral and multi-temporal tasks | Multimodal and multi-temporal tasks; strong in GEO-Bench-2 | Pixel-wise mapping; top GEO-Bench-2 core score for its small size | Developer reports state of the art against 12 models | Mixing sensors | Sharp RGB imagery, object detection |
| **Watch out for** | No custom dates; events within a year are averaged; you rely on Google's processing | Newer, less tested independently | Needs imagery pipeline and normalisation | Same; many options to set | Same | Newer; independent results still few | Same | Weak on bands beyond RGB |
| **In this repo** | ✔ scored (see below) | not yet | ✔ wired in, run pending | ✔ wired in, run pending | not yet | not yet | not yet | not yet |

---

## What the independent benchmarks found

**PANGAEA** (Marsocci et al., 2024) tested popular foundation models across many datasets,
sensors and regions, against U-Net and plain vision-transformer models trained from scratch.
Its central finding: **foundation models do not consistently beat a well-trained task-specific
model**, including in some low-label settings. A foundation model is a good starting point,
not a guaranteed win.

**GEO-Bench-2** (Simumba et al., 2025) tested 14 models on 19 datasets and grouped results by
*capability* rather than one overall score:

- **No single model wins everywhere.** The best choice depends on the task, the sensors and the constraints.
- **Multispectral tasks** (needing bands beyond red, green and blue): TerraMind-Large, Prithvi-EO-2.0-600M and Clay led.
- **High-resolution RGB, classification and object detection:** general vision models (DINOv3, ConvNeXt pretrained on ordinary photos) were the best, often ahead of Earth-specific models.
- **Pixel-wise mapping:** Clay v1 (ViT-B) was top, and reached the top core score with only about 86M parameters, so bigger is not always better.
- **Time series:** TerraMind-Large led.
- **Fine-tuning matters:** fully fine-tuned models consistently beat frozen ones, and the ranking of model pairs changed in over 20% of cases. A comparison of *frozen* features (like this repo's) can rank models differently from a fine-tuned comparison.
- Neither AlphaEarth nor TESSERA was in GEO-Bench-2.

**Cryo-Bench** (2026, glaciers, lakes and sea ice): with frozen encoders, a U-Net trained from
scratch had the highest average score, followed by TerraMind. The authors recommend
fine-tuning when you need the best result, and frozen features for quick results.

## What the developers report

These numbers come from the teams that built the models, on tasks they chose. Read them as
a model at its best.

- **AlphaEarth** (Brown et al., 2025): about 24% lower error on average than the other
  approaches tested, across many mapping tasks, with sparse labels; the only approach that was
  consistently best without retraining.
- **TerraMind** (Jakubik et al., 2025): beats task-specific U-Net and ViT models on the
  PANGAEA protocol by about 1 point of mIoU with one sensor and about 4 points with several.
- **OlmoEarth** (Ai2, 2025): best against 12 other foundation models on research and partner
  tasks; compared with AlphaEarth's embeddings using the same simple kNN model, on par or
  better on three tasks, and clearly better once fine-tuned. This was not an independent test.
- **TESSERA** (Feng et al., 2025): state-of-the-art accuracy with few labels on the
  developers' tasks, and fully open embeddings.

---

## What this repo has measured so far

Same protocol for every model: trained in some parts of Italy, tested in a part it never saw;
three simple models on frozen features (linear, nearest neighbours, random forest), best one
reported.

| Study | Plain baseline | AlphaEarth | Prithvi-EO-2.0 300M | TerraMind 1.0 tiny | Sentinel-2 bands |
|---|---|---|---|---|---|
| Topsoil carbon (R², new area) | Location only: −0.22 | **0.32** (2018) | pending | pending | pending |
| Landslides May 2023 (AUC, new area) | — | **0.98** (2022 + 2023); 0.93 from 2022 alone | pending | pending | pending |
| Land cover, Italy | — | pending | pending | pending | pending |
| Solar farms, Puglia | — | pending | pending | pending | pending |
| Land take by municipality (rank correlation) | Municipality area | pending | — | — | — |

What these early results say about AlphaEarth:

- It **carries real information with few labels**: 50 landslide examples already gave an
  AUC of 0.92 in valleys it never saw.
- Being yearly is a **strength and a limit**. It made the 2023 landslides visible, but the
  embedding from the year *before* the rain already scored 0.93, so much of what it detects is
  *where landslides tend to happen* (slope, land cover, earlier failures), not the event itself.
- **Frozen features with simple models are a fair test of "use it as delivered"**, which is how
  AlphaEarth must be used. They understate the models that can be fine-tuned (Prithvi,
  TerraMind); a GPU fine-tuning run is on the to-do list to measure that.

---

## Questions to ask before choosing

1. **Do I need a particular date, or is a yearly picture enough?** Yearly: precomputed
   embeddings are hard to beat on cost. A particular date: run a model yourself.
2. **How many labels do I have?** Tens to hundreds: frozen features and simple models.
   Thousands: fine-tuning, and a from-scratch baseline.
3. **What sensor and resolution?** Sentinel-2-like: Earth-specific models. Sub-metre RGB:
   general vision models. Radar: multimodal models.
4. **Who will run it, and on what?** No GPU or ML engineer: embeddings. In-house pipeline:
   any open model.
5. **May I use it for my purpose?** Check the licence of the model *and* of the imagery and
   labels (for example, PlanetScope-derived data is often non-commercial).
6. **Will it be used somewhere new?** Then test it somewhere new, as this repo does.

## Sources

- Brown, C. F., et al. (2025). AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping from sparse label data. arXiv:2507.22291.
- Feng, Z., et al. (2025). TESSERA: Precomputed FAIR global pixel embeddings for Earth representation and analysis. arXiv:2506.20380.
- Jakubik, J., et al. (2025). TerraMind: Large-scale generative multimodality for Earth observation. ICCV, 7383-7394. arXiv:2504.11171.
- Kaushik, S., et al. (2026). Cryo-Bench: Benchmarking foundation models for cryosphere applications. arXiv:2603.01576.
- Marsocci, V., et al. (2024). PANGAEA: A global and inclusive benchmark for geospatial foundation models. arXiv:2412.04204.
- Herzog, H., Bastani, F., Zhang, Y., et al. (2025). OlmoEarth: Stable latent image modeling for multimodal Earth observation. arXiv:2511.13655.
- Simumba, N., et al. (2025). GEO-Bench-2: From performance to capability, rethinking evaluation in geospatial AI. arXiv:2511.15658.
- Szwarcman, D., et al. (2024). Prithvi-EO-2.0: A versatile multi-temporal foundation model for Earth observation applications. arXiv:2412.02732.
