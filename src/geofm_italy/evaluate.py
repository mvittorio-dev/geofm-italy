"""One evaluation protocol for every model and every study.

The questions a user of these models actually has:

1. **Does it transfer?** Train in some parts of Italy, test in another (``spatial``), and
   compare with the usual random split (``random``), which is optimistic because nearby
   pixels leak between train and test.
2. **How many labels do I need?** Repeat with growing label budgets (e.g. 25 ... all).
3. **Which simple head?** Frozen features are scored with a linear model, k-nearest
   neighbours and a random forest, the same three for every feature set, so the features are
   compared, not the tuning effort.

``run`` returns a long table (one row per feature set x head x split x budget x seed x fold)
that ``summarise`` and the plotting functions turn into figures and the README tables.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (balanced_accuracy_score, f1_score, mean_absolute_error, r2_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def heads(task: str, seed: int = 0) -> dict:
    if task == "regression":
        return {
            "linear": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
            "knn": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10, weights="distance")),
            "forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        }
    return {
        "linear": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10, weights="distance")),
        "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed,
                                         class_weight="balanced"),
    }


def scores(task: str, y_true, y_pred, proba=None) -> dict:
    if task == "regression":
        return {"r2": r2_score(y_true, y_pred), "rmse": root_mean_squared_error(y_true, y_pred),
                "mae": mean_absolute_error(y_true, y_pred)}
    out = {"balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro")}
    if proba is not None and len(np.unique(y_true)) == 2:
        out["auc"] = roc_auc_score(y_true, proba)
    return out


def _subsample(idx, y, budget, task, rng):
    if budget is None or budget >= len(idx):
        return idx
    if task == "classification":  # stratified: keep every class present
        out = []
        classes = np.unique(y[idx])
        per = max(1, budget // len(classes))
        for c in classes:
            ci = idx[y[idx] == c]
            out.append(rng.choice(ci, min(per, len(ci)), replace=False))
        return np.concatenate(out)
    return rng.choice(idx, budget, replace=False)


def run(features: dict, y, task: str, groups=None, budgets=(None,), seeds=(0, 1, 2), splits=("spatial", "random"),
        head_names=None, n_random_folds: int = 5) -> pd.DataFrame:
    """Score every feature set with the same heads, splits, budgets and seeds.

    ``features``: name -> (n, d) array. A row that is entirely NaN in *any* feature set is
    dropped for all of them, so every feature set is scored on exactly the same rows (when a
    model covers only a subset of points, all models are compared on that subset). Scattered
    NaN values inside a row are imputed with the training mean.
    ``groups``: per-row group labels for the spatial split (leave-one-group-out).
    """
    y = np.asarray(y)
    n = len(y)
    ok = np.ones(n, bool)
    for X in features.values():
        ok &= ~np.all(np.isnan(np.asarray(X, float)), axis=1)
    rows = []
    for split in splits:
        if split == "spatial":
            if groups is None:
                continue
            g = np.asarray(groups)
            folds = list(GroupKFold(n_splits=len(np.unique(g[ok]))).split(np.zeros(ok.sum()), groups=g[ok]))
            fold_names = [str(np.unique(g[ok][te])[0]) for _, te in folds]
        else:
            folds = list(KFold(n_random_folds, shuffle=True, random_state=0).split(np.zeros(ok.sum())))
            fold_names = [f"fold{i}" for i in range(len(folds))]
        base = np.flatnonzero(ok)
        for (tr, te), fname in zip(folds, fold_names):
            tr, te = base[tr], base[te]
            for seed in seeds:
                rng = np.random.default_rng(seed)
                for budget in budgets:
                    sub = _subsample(tr, y, budget, task, rng)
                    for fs, X in features.items():
                        X = np.asarray(X, float)
                        mu = np.nanmean(X[sub], axis=0)
                        Xtr = np.where(np.isnan(X[sub]), mu, X[sub])
                        Xte = np.where(np.isnan(X[te]), mu, X[te])
                        for hn, model in heads(task, seed).items():
                            if head_names and hn not in head_names:
                                continue
                            t = time.time()
                            model.fit(Xtr, y[sub])
                            pred = model.predict(Xte)
                            proba = model.predict_proba(Xte)[:, 1] if task != "regression" and hasattr(model, "predict_proba") \
                                and len(np.unique(y)) == 2 else None
                            rows.append({"features": fs, "head": hn, "split": split, "fold": fname, "seed": seed,
                                         "budget": "all" if budget is None else str(budget), "n_train": len(sub),
                                         "n_test": len(te), "fit_seconds": time.time() - t,
                                         **scores(task, y[te], pred, proba)})
    return pd.DataFrame(rows)


def summarise(res: pd.DataFrame, metric: str, by=("features", "head", "split", "budget")) -> pd.DataFrame:
    """Mean and spread over folds and seeds."""
    g = res.groupby(list(by))[metric]
    return g.agg(["mean", "std", "count"]).reset_index().rename(columns={"mean": metric, "std": f"{metric}_sd"})


def best_head(res: pd.DataFrame, metric: str, split: str = "spatial", budget=None) -> pd.DataFrame:
    """Per feature set, the head with the best mean score (for headline tables)."""
    r = res[res["split"] == split]
    r = r[r["budget"] == ("all" if budget is None else str(budget))]
    s = summarise(r, metric, ("features", "head"))
    return s.loc[s.groupby("features")[metric].idxmax()].sort_values(metric, ascending=False)
