# Learning with geofm-italy

These are the questions and exercises I use when teaching with this repo. They are meant for students, but anyone learning to evaluate geospatial foundation models, or machine learning on maps in general, is welcome to use them. Each question points to the code where the idea lives. The answer sketches are short and deliberately incomplete: try first, then open them. If you find a better answer or a mistake, please open an issue or a pull request.

**Before you start:** `pip install -e .`. The exercises run offline on the cached data in `data/`:

- the 1,078 LUCAS 2018 soil samples, with their AlphaEarth 2018 embeddings;
- the 6,000 landslide and comparison points, with AlphaEarth 2022 and 2023 embeddings.

The terms used below are explained in the [Glossary](README.md#glossary).

**Levels:** ● foundations · ●● working with the code · ●●● open-ended

---

## 1. What a foundation model gives you

### 1.1 ● What is an embedding, and what is the difference between using a model "frozen" and fine-tuning it?

*Look at:* [`aef.py`](src/geofm_italy/aef.py) (AlphaEarth embeddings), [`fm.py`](src/geofm_italy/fm.py) (Prithvi, TerraMind and others), and [docs/model-comparison.md](docs/model-comparison.md).

<details><summary>Answer sketch</summary>

- **An embedding** is a short vector (64 numbers for AlphaEarth) that a model trained on huge amounts of imagery produces for each place. Places that look alike over time get similar vectors.
- **Frozen features.** You take the vectors as they are and fit a small, cheap model (linear, nearest neighbours, a forest) on your labels. You need no GPU, few labels, and the comparison between foundation models stays fair. That is the approach here.
- **Fine-tuning** lets the network's internals adjust to your task. It usually scores higher, but needs more labels, a GPU and more care to avoid overfitting.
- **Two kinds of model:**
  - *Precomputed yearly embeddings* (AlphaEarth, TESSERA): download and use.
  - *Models you run on images of a specific date* (Prithvi-EO-2.0, TerraMind, OlmoEarth): needed when the date matters, such as a flood or the week after a storm.
</details>

---

## 2. The honest test

### 2.1 ● Why test every model in a part of Italy it has never seen?

*Look at:* `run()` in [`evaluate.py`](src/geofm_italy/evaluate.py), the `groups` argument.

<details><summary>Answer sketch</summary>

- **Neighbours look alike.** With a random split, test points sit next to training points, so a model can score well by recognising the neighbourhood instead of the soil or the slope.
- **Maps are used somewhere new**, where there are no labels. Leave-one-area-out (train on three areas of Italy, test on the fourth) asks the question users actually care about (Roberts et al., 2017; Ploton et al., 2020).
- **Coordinates are the giveaway.** A model using only latitude and longitude does fine under a random split and collapses on a new area. If it does, the random split was rewarding location, not knowledge.
- **The same rules for every model:** the same points, the same three simple models, the same label budgets. The comparison is between the satellite models, not the tuning effort.
</details>

### 2.2 ●● Reproduce the soil-carbon gap

```python
import pandas as pd
from geofm_italy import evaluate

p = pd.read_parquet("data/points/soil_carbon.parquet")
emb = pd.read_parquet("data/features/soil_carbon/alphaearth_2018.parquet").drop(columns="id").to_numpy(float)
loc = p[["lon", "lat"]].to_numpy(float)
res = evaluate.run({"AlphaEarth 2018": emb, "Location only": loc}, p["log_soc"].to_numpy(), "regression",
                   groups=p["macro3"].to_numpy(), seeds=(0,), head_names=["linear", "knn"])
print(evaluate.summarise(res, "r2").round(3))
```

You should find:

| Features | Model | R², random split | R², new area |
|---|---|---|---|
| AlphaEarth 2018 | linear | about 0.41 | about 0.32 |
| Location only | linear | about 0.11 | about −0.22 |
| Location only | nearest neighbours | about 0.34 | about −0.34 |

1. Why does nearest neighbours on coordinates look almost as good as AlphaEarth under the random split?
2. What does a negative R² mean?
3. Break the new-area result down by held-out area (`res[res["split"] == "spatial"].groupby(["features", "fold"])`). Why is the North hardest? Note that `res.head` is a pandas method, so use `res["head"]` for the column.

### 2.3 ●● How many labels do you need?

Rerun with `budgets=(50, 100, 200, 400, None)`. Plot R² (new area) against the number of training examples for each feature set. Where does the curve flatten? What would you tell a regional agency that can afford 100 new soil samples?

---

## 3. What is the model actually recognising?

### 3.1 ●● Landslides: the picture from the year before

```python
import pandas as pd
from geofm_italy import evaluate

p = pd.read_parquet("data/points/landslides.parquet")
F = {y: pd.read_parquet(f"data/features/landslides/alphaearth_{y}.parquet").drop(columns="id").to_numpy(float)
     for y in ("2022", "2023")}
res = evaluate.run(F, p["label"].to_numpy(), "binary", groups=p["band"].to_numpy(),
                   seeds=(0,), head_names=["linear"], budgets=(50, None))
print(evaluate.summarise(res, "auc").round(3))
```

With all training points, the 2023 embedding (after the May rains) gives an AUC of about 0.97 on unseen valleys. The 2022 embedding, from a year *before* the event, already gives about 0.93.

1. What is the 2022 model recognising, if not the landslides themselves?
2. Why does this matter for anyone who would use the map to find *new* landslides after a storm?
3. Design a harder test: comparison points matched on slope and land cover. Which data would you need, and what do you expect to happen to the AUC?

### 3.2 ●●● Labels made by another algorithm

The landslide inventory used here was itself built automatically from vegetation loss in satellite images (Filipponi et al., 2024), and it has more outlines than real landslides. What exactly does a high AUC measure, then? How would you validate against the hand-mapped (Ferrario & Livio, 2024) or official regional (Berti et al., 2025) inventories, and what differences would you expect?

---

## 4. Choosing and comparing models

### 4.1 ● No single model wins everywhere. How should a practitioner choose?

*Look at:* [docs/model-comparison.md](docs/model-comparison.md).

<details><summary>Answer sketch</summary>

- **Start from the task, not the model:**
  - Do you need a specific date or a yearly summary?
  - How many labels do you have?
  - Is there a GPU?
  - What resolution do you need?
- **Always include plain baselines** (raw Sentinel-2 bands, coordinates). A foundation model that cannot beat them is not worth its cost.
- **Independent benchmarks** find no universal winner (Simumba et al., 2025), and a well-trained task-specific network often matches a foundation model (Marsocci et al., 2024).
- **Report the honest test** (new area, few labels) alongside the flattering one, so readers can see the gap.
</details>

### 4.2 ●●● Add a model

Pick one model from [docs/model-comparison.md](docs/model-comparison.md) that is not yet scored here. Outline how you would add it to one study:

- the inputs it needs (bands, dates, chip size);
- how you would turn its output into one vector per point (see `embed()` in `fm.py`);
- the compute cost;
- what would count as a fair comparison with AlphaEarth.

---

## 5. Going further

- ●●● **Land take by municipality** (Study 1). The 10 m change maps could not be downloaded, so the test works per municipality. What is lost by aggregating, and what could go wrong when comparing a change in embeddings with hectares of new sealed surface?
- ●●● **Solar farms from OpenStreetMap** (Study 4). OpenStreetMap is incomplete. How does missing labels in the "not solar" class bias a classifier and its scores, and how could you check?
- ●●● **Communicating results.** Write a short note for a regional environment agency explaining what the soil-carbon result does and does not allow them to do.

## Further reading

The references in the [README](README.md#references), especially Brown et al. (2025) on AlphaEarth, Szwarcman et al. (2024) on Prithvi-EO-2.0, Jakubik et al. (2025) on TerraMind, Roberts et al. (2017) and Ploton et al. (2020) on spatial validation, and Marsocci et al. (2024) and Simumba et al. (2025) on independent benchmarks.
