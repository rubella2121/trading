"""Expanding-window fits. Use native JSON and tree text to avoid pickle loading."""

import json

import numpy as np
import pandas as pd
from lightgbm import Booster, LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from fetch import CUTOFF, ROOT
from signals import labels, panel, raw

OUT = ROOT / "out"
LIVE = OUT / "frozen"
METHODS = ["Logistic", "Forest", "XGBoost", "LightGBM"]
BLEND = "Ensemble"


def fit(x, y):
    trees = dict(
        n_estimators=70,
        learning_rate=0.045,
        reg_lambda=4,
        max_depth=3,
        n_jobs=2,
        random_state=31,
    )
    models = [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
        RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=60,
            n_jobs=2,
            random_state=31,
        ),
        XGBClassifier(**trees, min_child_weight=25, tree_method="hist", verbosity=0),
        LGBMClassifier(
            **trees,
            num_leaves=8,
            min_child_samples=100,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        ),
    ]
    return {name: m.fit(x, y) for name, m in zip(METHODS, models)}


def dump(models, features, folder=LIVE):
    folder.mkdir(exist_ok=True, parents=True)
    models["LightGBM"].booster_.save_model(str(folder / "lightgbm.txt"))
    models["XGBoost"].save_model(folder / "xgboost.json")
    scaler, lr = models["Logistic"].steps
    lr, scaler = lr[1], scaler[1]
    forest = []
    for est in models["Forest"].estimators_:
        t = est.tree_
        forest.append(
            [
                a.tolist()
                for a in [
                    t.children_left,
                    t.children_right,
                    t.feature,
                    t.threshold,
                    t.value[:, 0, 1],
                ]
            ]
        )
    params = dict(
        features=features,
        through=CUTOFF,
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=lr.coef_[0].tolist(),
        intercept=lr.intercept_[0],
        forest=forest,
    )
    (folder / "params.json").write_text(json.dumps(params, separators=(",", ":")))


def predict_frozen(df, folder=LIVE):
    meta = json.loads((folder / "params.json").read_text())
    x = df[meta["features"]]
    matrix = x.to_numpy()
    logit = ((matrix - meta["mean"]) / meta["scale"]) @ meta["coef"] + meta["intercept"]
    p = pd.DataFrame(index=x.index)
    p["Logistic"] = 1 / (1 + np.exp(-logit))

    def tree(row, t):
        left, right, col, threshold, val = t
        i = 0
        while left[i] != -1:
            i = left[i] if float(row[col[i]]) <= threshold[i] else right[i]
        return val[i]

    p["Forest"] = [
        np.mean([tree(row, t) for t in meta["forest"]])
        for row in matrix.astype("float32")
    ]
    xgb = XGBClassifier(n_jobs=2)
    xgb.load_model(folder / "xgboost.json")
    p["XGBoost"] = xgb.predict_proba(x)[:, 1]
    p["LightGBM"] = Booster(model_file=str(folder / "lightgbm.txt")).predict(
        x, num_threads=2
    )
    p[BLEND] = p[METHODS].mean(axis=1)
    return p


def training_rows(x, cut):
    return x[x.eligible & x.future.notna() & (x.end_label < cut)]


def train():
    OUT.mkdir(exist_ok=True)
    d, macro, a = raw()
    a[["date", "symbol", "close_vendor", "close_nse", "gap"]].to_csv(
        OUT / "crosscheck.csv", index=False
    )
    df, features = panel(d, macro)
    x = labels(df)
    metrics = []
    folds = []
    for year in range(2017, 2028):
        cut = pd.Timestamp(year, 1, 1)
        train = training_rows(x, cut)
        print(year, len(train), train.end_label.max(), flush=True)
        assert train.end_label.max() < cut
        with threadpool_limits(limits=2):
            models = fit(train[features], train.win)
        folds.append(
            dict(
                year=year,
                train_samples=len(train),
                sessions=train.date.nunique(),
                last_label=train.end_label.max().date(),
                positive_rate=train.win.mean(),
            )
        )
        if year == 2027:
            dump(models, features)
            recent = x[x.eligible].tail(60)
            reloaded = predict_frozen(recent)
            for n, m in models.items():
                np.testing.assert_allclose(
                    reloaded[n], m.predict_proba(recent[features])[:, 1], atol=2e-6
                )
            break
        mask = (x.date.dt.year == year) & x.eligible
        for n, m in models.items():
            x.loc[mask, n] = m.predict_proba(x.loc[mask, features])[:, 1].astype(float)
        x.loc[mask, BLEND] = x.loc[mask, METHODS].mean(axis=1)
        x.loc[mask, "Prior"] = train.win.mean()
        valid = x[mask & x.future.notna()]
        for k in METHODS + [BLEND, "Prior"]:
            metrics.append(
                dict(
                    year=year,
                    model=k,
                    n=len(valid),
                    auc=roc_auc_score(valid.win, valid[k]),
                    brier=brier_score_loss(valid.win, valid[k]),
                )
            )
    pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "quality.csv", index=False)
    x.loc[
        x.date.dt.year >= 2017,
        [
            "date",
            "symbol",
            "eligible",
            "tradable",
            "price",
            "sd21",
            "r5",
            "r63",
            "trend63",
            "rsi14",
            "future",
            "end_label",
            "win",
        ]
        + METHODS
        + [BLEND, "Prior"],
    ].to_csv(OUT / "forecasts.csv.gz", index=False, float_format="%.10g")
    print(pd.DataFrame(metrics).groupby("model")[["auc", "brier"]].mean())


if __name__ == "__main__":
    train()
