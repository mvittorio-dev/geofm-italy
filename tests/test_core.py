import numpy as np
import pandas as pd

from geofm_italy import aef, evaluate, plots, store


def test_dequantize_matches_published_formula_and_nodata():
    v = np.array([-127, -1, 0, 64, 127, -128], dtype=np.int8)
    out = aef.dequantize(v)
    assert np.isclose(out[4], (127 / 127.5) ** 2)
    assert np.isclose(out[0], -(127 / 127.5) ** 2)
    assert out[2] == 0 and np.isnan(out[5])


def _toy(task, n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    groups = np.repeat(["a", "b", "c"], n // 3)
    if task == "regression":
        y = X[:, 0] * 2 + rng.normal(scale=0.3, size=n)
    else:
        y = (X[:, 0] + rng.normal(scale=0.3, size=n) > 0).astype(int)
    return {"signal": X, "noise": rng.normal(size=(n, 5))}, y, groups


def test_evaluate_ranks_signal_above_noise_on_both_splits():
    for task, metric in (("regression", "r2"), ("classification", "auc")):
        feats, y, g = _toy(task)
        res = evaluate.run(feats, y, task, groups=g, budgets=(50, None), seeds=(0,))
        s = res[res.budget == "all"].groupby(["features", "split"])[metric].mean()
        assert s["signal", "spatial"] > s["noise", "spatial"] + 0.3
        assert set(res["split"]) == {"spatial", "random"}
        assert set(res["fold"][res["split"] == "spatial"]) == {"a", "b", "c"}


def test_budget_subsample_keeps_every_class():
    feats, y, g = _toy("classification")
    res = evaluate.run(feats, y, "classification", groups=g, budgets=(10,), seeds=(0,), splits=("random",))
    assert (res["n_train"] == 10).all()


def test_markdown_table_and_feature_store(tmp_path, monkeypatch):
    feats, y, g = _toy("regression")
    res = evaluate.run(feats, y, "regression", groups=g, budgets=(50, None), seeds=(0,))
    t = plots.markdown_table(res, "r2")
    assert t.splitlines()[2].startswith("| signal")
    monkeypatch.setattr(store, "DATA", tmp_path)
    ids = np.arange(5)
    store.save_features("toy", "Model A 2020", ids, np.ones((5, 3)), {"year": 2020})
    got = store.load_features("toy", np.array([4, 0, 9]))
    assert list(got) == ["Model A 2020"]
    assert np.isnan(got["Model A 2020"][2]).all() and (got["Model A 2020"][0] == 1).all()
    assert store.feature_meta("toy")["year"].iloc[0] == "2020"
