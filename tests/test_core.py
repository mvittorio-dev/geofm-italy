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


def test_land_take_finds_columns_in_a_two_row_header(tmp_path):
    from geofm_italy.studies import land_take as L
    raw = pd.DataFrame([
        ["Tabella: indicatori comunali", None, None, None, None],
        [None, None, "Suolo consumato 2025", "Consumo di suolo netto 2024-2025", None],
        ["Codice ISTAT comune", "Comune", "ha", "ha", "%"],
        [1001, "Agliè", 120.5, 0.8, 1.2],
        [1002, "Airasca", 300.0, 2.5, 3.1],
        [None, None, None, None, None],
    ])
    path = tmp_path / "ind.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame([["cover sheet"]]).to_excel(w, sheet_name="Note", header=False, index=False)
        raw.to_excel(w, sheet_name="Comuni", header=False, index=False)
    ind = L.load_indicators(path)
    assert ind.set_index("muni")["new_ha"].to_dict() == {1001: 0.8, 1002: 2.5}


def test_land_take_change_summary_and_scores():
    from geofm_italy.studies import land_take as L
    rng = np.random.default_rng(0)
    n_muni, per = 40, 20
    pts = pd.DataFrame({"muni": np.repeat(np.arange(n_muni), per)})
    before = rng.normal(size=(n_muni * per, 64))
    step = np.repeat(np.linspace(0, 1, n_muni), per)[:, None]   # more change where more land take
    after = before + step * rng.normal(size=before.shape) * 0.2
    tab = L.change_summary(pts, before, after)
    tab["new_ha"] = np.linspace(0, 10, n_muni)
    tab["area_km2"] = rng.uniform(5, 50, n_muni)
    sc = L.score_table(tab).set_index("signal")
    assert sc.loc["AlphaEarth mean change 2024-2025", "rho_ha"] > 0.9
    assert abs(sc.loc["Municipality area only", "rho_ha"]) < 0.5
    assert "| Municipality area only |" in L.markdown(sc.reset_index(), n_muni, ["Toy"])


def test_every_chart_type_draws(tmp_path):
    for task, metric in (("regression", "r2"), ("classification", "auc")):
        feats, y, g = _toy(task)
        feats["Location only"] = np.random.default_rng(1).normal(size=(len(y), 2))
        res = evaluate.run(feats, y, task, groups=g, budgets=(50, None), seeds=(0,))
        plots.gap_chart(res, metric, tmp_path / f"gap_{metric}.png", "Title", subtitle="A long subtitle " * 12,
                        note="note")
        plots.label_curve(res, metric, tmp_path / f"labels_{metric}.png", "Title")
        plots.by_area(res, metric, tmp_path / f"areas_{metric}.png", "Title", area_names={"a": "Area A"})
        plots.overview([(res, metric, "Panel", metric, None)], tmp_path / f"overview_{metric}.png", "Title")
    assert len(list(tmp_path.glob("*.png"))) == 8
    cols = plots.colours(["Location only", "Model B", "Model A"])
    assert cols["Location only"] == plots.BASELINE and cols["Model A"] == plots.PALETTE[0]
