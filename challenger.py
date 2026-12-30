"""Weekly forecasting experiment. No order API. V1 is read-only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from signals import labels, panel, raw

ROOT = Path(__file__).parent
PRIVATE = ROOT / "out" / "v2"
PUBLIC = ROOT / "research" / "v2"
METHODS = {
    "Local": [
        "z1",
        "z5",
        "z21",
        "z63",
        "z126",
        "log_sd",
        "relative_vol",
        "volume_clip",
        "distance",
        "intraday_range",
    ],
    "Relative": [
        "ex5",
        "ex21",
        "ex63",
        "ex126",
        "log_sd",
        "relative_vol",
        "z1",
        "range_rel",
        "rsi14",
        "volume_clip",
    ],
    "Broad": [
        "z1",
        "z5",
        "z21",
        "z63",
        "z126",
        "log_sd",
        "relative_vol",
        "mkt5",
        "mkt21",
        "breadth",
        "dispersion",
        "gap",
        "vix_change",
        "reversal",
    ],
    "Simple": ["z1", "z5", "z63", "z126", "log_sd"],
}
RISK = [
    "log_sd",
    "sd5",
    "sd63_log",
    "intraday_range",
    "move",
    "market_sd",
    "volume_clip",
    "relative_vol",
    "vix_log",
    "z5",
]


def features(d, macro):
    x, _ = panel(d, macro)
    scale = x.sd21.clip(0.003, 0.04)
    for k in [1, 5, 21, 63, 126]:
        x["z" + str(k)] = (x["r" + str(k)] / (scale * np.sqrt(k))).clip(-3, 3)
        # Only peers eligible as of this close.
        z = x["z" + str(k)]
        x["ex" + str(k)] = z - z.where(x.eligible).groupby(x.date).transform("mean")
    x["move"] = x.z1.abs()
    x["log_sd"] = np.log(scale)
    x["sd63_log"] = np.log(x.sd63.clip(0.003, 0.06))
    x["sd5"] = np.log(
        x.groupby("symbol").r1.transform(lambda v: v.rolling(5).std()).clip(0.002, 0.08)
    )
    x["market_sd"] = np.log(x.nifty_vol.clip(0.002, 0.05)).fillna(-4.6)
    x["intraday_range"] = np.log(x.range5.clip(0.002, 0.08))
    x["volume_clip"] = x.activity.clip(-2, 2)
    x["range_rel"] = x.intraday_range - x.log_sd
    x["relative_vol"] = x.log_sd - x.sd63_log
    x["distance"] = (x.from_high / (scale * 8)).clip(-4, 0)
    x["mkt5"] = (x.nifty_5 / (x.nifty_vol * np.sqrt(5))).clip(-3, 3)
    x["mkt21"] = (x.nifty_21 / (x.nifty_vol * np.sqrt(21))).clip(-3, 3)
    x["vix_log"] = np.log(x.vix.clip(8, 70))
    x["vix_change"] = x.groupby("symbol").vix_log.diff(5).clip(-0.6, 0.6).fillna(0)
    x["gap"] = x.index_gap.clip(-0.01, 0.01)
    x["reversal"] = x.z1 * x.relative_vol
    return x


def targets(x):
    x = labels(x)
    # Daily root mean square of moves between next close and the close five sessions later.
    x["realized"] = x.groupby("symbol").r1.transform(
        lambda v: np.sqrt(v.pow(2).rolling(5).mean()).shift(-6)
    )
    return x


def fit(data, cols, task="direction"):
    X = data[cols].to_numpy()
    if not np.isfinite(X).all():
        raise ValueError("Bad design matrix")
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-8)
    Z = (X - mean) / std
    # Share weight equally between dates despite expansion of universe over time.
    weights = 1 / data.groupby("date").symbol.transform("size").to_numpy()
    if task == "direction":
        model = LogisticRegression(C=0.0007, max_iter=500).fit(
            Z, data.win, sample_weight=weights
        )
    else:
        model = Ridge(alpha=150).fit(
            Z, np.log(data.realized.clip(0.0005, 0.15)), sample_weight=weights
        )
    return dict(
        cols=cols,
        mean=mean.tolist(),
        std=std.tolist(),
        coef=model.coef_.ravel().tolist(),
        intercept=float(np.atleast_1d(model.intercept_)[0]),
        task=task,
    )


def predict(df, model):
    Z = (df[model["cols"]].to_numpy() - model["mean"]) / model["std"]
    value = Z @ model["coef"] + model["intercept"]
    return expit(value) if model["task"] == "direction" else np.exp(value)


def train_year(x, year):
    # Never use a label that overlaps the forecast year.
    cut = pd.Timestamp(year, 1, 1)
    z = x[
        x.eligible & (x.end_label < cut) & x.future.notna() & x.realized.notna()
    ].copy()
    models = {k: fit(z, cols) for k, cols in METHODS.items()}
    models["Risk"] = fit(z, RISK, "risk")
    return models, dict(
        year=year,
        n=len(z),
        last_label=str(z.end_label.max().date()),
        sessions=z.date.nunique(),
        base=float(z.win.mean()),
    )


def run_fit():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    d, m, _ = raw()
    x = targets(features(d, m))
    pred = []
    fits = []
    stats = []
    for year in range(2017, 2028):
        md, info = train_year(x, year)
        fits.append(info)
        if year == 2027:
            (PRIVATE / "frozen.json").write_text(
                json.dumps(dict(info=info, models=md), indent=2)
            )
            break
        a = x[x.date.dt.year == year].copy()
        ok = a.eligible
        for name, w in md.items():
            a.loc[ok, name] = predict(a.loc[ok], w)
        pred.append(a)
    q = pd.concat(pred)
    dev = q[q.eligible & (q.end_label < "2022") & q.future.notna()]
    choice = {}
    for k in METHODS:
        choice[k] = np.mean(
            [roc_auc_score(g.win, g[k]) for _, g in dev.groupby(dev.date.dt.year)]
        )
    # Pick one compact specification by average 2017–21 AUC, excluding cross-boundary labels.
    name = max(choice, key=choice.get)
    q["V2"] = q[name]
    print("Development candidates", choice, "primary:", name)
    final = dict(direction=md[name], risk=md["Risk"], choice=name, training=info)
    (PRIVATE / "production.json").write_text(json.dumps(final, indent=2))
    old = pd.read_csv(ROOT / "out" / "forecasts.csv.gz", parse_dates=["date"])
    q = q.merge(
        old[
            [
                "date",
                "symbol",
                "Ensemble",
                "Prior",
                "Logistic",
                "Forest",
                "XGBoost",
                "LightGBM",
            ]
        ],
        on=["date", "symbol"],
        validate="one_to_one",
    )
    sample = q[q.eligible & q.realized.notna() & q.future.notna()].copy()
    sample["new_sq"] = (sample.V2 - sample.win) ** 2
    sample["old_sq"] = (sample.Ensemble - sample.win) ** 2
    sample["risk_mae"] = (sample.Risk - sample.realized).abs()
    sample["old_mae"] = (sample.sd21 - sample.realized).abs()
    for year, g in sample.groupby(sample.date.dt.year):
        assert g.Ensemble.notna().all()
        stats.append(
            dict(
                year=year,
                n=len(g),
                v1_auc=roc_auc_score(g.win, g.Ensemble),
                v2_auc=roc_auc_score(g.win, g.V2),
                v1_brier=g.old_sq.mean(),
                v2_brier=g.new_sq.mean(),
                prior_brier=((g.Prior - g.win) ** 2).mean(),
                sd21_mae_bp=g.old_mae.mean() * 1e4,
                risk_mae_bp=g.risk_mae.mean() * 1e4,
            )
        )
    stats = pd.DataFrame(stats)
    stats.to_csv(PUBLIC / "quality.csv", index=False)
    pd.DataFrame(fits).to_csv(PUBLIC / "folds.csv", index=False)
    pd.DataFrame(list(choice.items()), columns=["candidate", "dev_auc"]).to_csv(
        PUBLIC / "development.csv", index=False
    )
    print(stats.round(5).to_string(index=False))
    print(stats[stats.year >= 2022].mean())
    test = sample[sample.date.dt.year >= 2022]
    # Paired moving-block bootstrap resamples entire dates, keeping ETFs together.
    block_summary(test)
    cols = [
        "date",
        "symbol",
        "price",
        "eligible",
        "tradable",
        "sd21",
        "r63",
        "trend63",
        "Risk",
        "V2",
        "Ensemble",
        "future",
        "realized",
        "win",
        "end_label",
    ]
    q[cols].to_csv(PRIVATE / "forecast.csv.gz", index=False, float_format="%.12g")


def block_summary(test):
    z = test.copy()
    z["brier_gain"] = z.old_sq - z.new_sq
    z["risk_gain_bp"] = 1e4 * (z.old_mae - z.risk_mae)
    z["vs_prior"] = (z.Prior - z.win) ** 2 - z.new_sq
    metrics = ["brier_gain", "vs_prior", "risk_gain_bp"]
    groups = z.groupby("date")
    a = groups[metrics].sum().to_numpy()
    sizes = groups.size().to_numpy()
    n = len(sizes)
    rng = np.random.default_rng(8343)
    out = []
    for _ in range(2000):
        starts = rng.integers(0, n, size=(n + 20) // 21)
        ix = ((starts[:, None] + np.arange(21)) % n).ravel()[:n]
        out.append(a[ix].sum(axis=0) / sizes[ix].sum())
    tab = pd.DataFrame(
        dict(
            metric=metrics,
            mean=a.sum(axis=0) / sizes.sum(),
            low=np.percentile(out, 2.5, axis=0),
            high=np.percentile(out, 97.5, axis=0),
        )
    )
    print(tab)
    tab.to_csv(PUBLIC / "paired.csv", index=False)


if __name__ == "__main__":
    run_fit()
