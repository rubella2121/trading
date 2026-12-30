"""Post-hoc tests. No selection based on 2022-26 performance."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from allocation import PLANS, day_data, simulate
from challenger import PRIVATE, PUBLIC, features, predict, raw, targets, train_year


def exclude():
    d, macro, _ = raw()
    # Drop silver before feature computation, including its peer ranks and training rows.
    d.loc[d.symbol == "SILVERBEES", ["open", "high", "low", "close", "volume"]] = np.nan
    z = targets(features(d, macro))
    z = z[z.symbol != "SILVERBEES"].copy()
    for yr in range(2021, 2027):
        model, _ = train_year(z, yr)
        k = z.eligible & (z.date.dt.year == yr)
        z.loc[k, "Risk"] = predict(z.loc[k], model["Risk"])
        z.loc[k, "V2"] = predict(z.loc[k], model["Relative"])
    return day_data(z[z.date >= "2021-12-31"])


def run():
    f = pd.read_csv(PRIVATE / "forecast.csv.gz", parse_dates=["date"])
    days = day_data(f[f.date >= "2021-12-31"])
    # Do not discard difficult start dates. An unavailable basket waits for the next review.
    windows = []
    for i in range(len(days) - 252):
        if i and days[i][0].isocalendar()[:2] == days[i + 1][0].isocalendar()[:2]:
            continue
        for name in PLANS:
            a = simulate(days[i : i + 253], name, 0.0005)
            windows.append(
                dict(
                    start=a.date.iloc[0],
                    end=a.date.iloc[-1],
                    plan=name,
                    marked=bool("marked" in a.actions.iloc[-1]),
                    gain=a.equity.iloc[-1] - 5000,
                    fall=a.drawdown.max(),
                    cost=a.cost.sum(),
                )
            )
    w = pd.DataFrame(windows)
    w.to_csv(PUBLIC / "starts.csv", index=False, float_format="%.5f")
    for col in ["gain", "fall"]:
        p = w.pivot(index="start", columns="plan", values=col)
        print(col, p.describe().round(2))
        print("above equal", p.gt(p["Equal hold"], axis=0).sum())
    a = f[f.eligible & f.realized.notna() & (f.date >= "2022")].copy()
    dates = pd.Series(sorted(f.date.unique()))
    weekly = dates[dates.dt.to_period("W") != dates.shift(-1).dt.to_period("W")]
    out = []
    for tag, g in [("All", a), ("Reviews", a[a.date.isin(weekly)])]:
        rank = g.groupby("date")[["future", "V2", "Ensemble"]].rank()
        for method in ["V2", "Ensemble"]:
            rho = rank[method].groupby(g.date).corr(rank["future"]).dropna()
            out.append(
                dict(
                    sample=tag,
                    method=method,
                    rows=len(g),
                    dates=g.date.nunique(),
                    auc=roc_auc_score(g.win, g[method]),
                    brier=((g.win - g[method]) ** 2).mean(),
                    mean_rank_corr=rho.mean(),
                    risk_error_bp=1e4
                    * (g.realized - (g.Risk if method == "V2" else g.sd21))
                    .abs()
                    .mean(),
                )
            )
    print(pd.DataFrame(out).to_string(index=False))
    pd.DataFrame(out).to_csv(PUBLIC / "diagnostics.csv", index=False)
    without = exclude()
    scenarios = []
    for name in PLANS:
        result = simulate(without, name, 0.0005)
        scenarios.append(
            dict(plan=name, end=result.equity.iloc[-1], fall=result.drawdown.max())
        )
    print(scenarios)
    pd.DataFrame(scenarios).to_csv(PUBLIC / "no_silver.csv", index=False)


if __name__ == "__main__":
    run()
