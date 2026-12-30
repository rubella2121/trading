"""Weekly reviews, delayed execution and independent cost stress runs."""

import pandas as pd

from engine import CANDIDATES, CAP, initial, step
from fetch import ROOT

OUT = ROOT / "out"


def replay(df, slip):
    state = initial()
    log = []
    groups = [
        (d.date(), g.set_index("symbol").to_dict("index"))
        for d, g in df.groupby("date")
    ]
    # Earlier candidate curves supply the initial ranking only. Each test account starts fresh.
    warm = initial()
    for i, (day, bars) in enumerate(groups):
        final = i == len(groups) - 1
        review = (
            not final and day.isocalendar()[:2] != groups[i + 1][0].isocalendar()[:2]
        )
        if day.year < 2022:
            step(warm, day, bars, review, slip)
            continue
        if not log:
            for n in CANDIDATES:
                h = warm[n]["history"]
                state[n]["history"] = [x * CAP / h[-1] for x in h]
            for n in CANDIDATES + ["Selector", "Risk sized"]:
                for k in ["target", "choice", "risk_vol"]:
                    state[n][k] = warm[n][k]
        log.extend(step(state, day, bars, review, slip, final))
    return pd.DataFrame(log)


def run():
    df = pd.read_csv(OUT / "forecasts.csv.gz", parse_dates=["date"])
    df = df[df.date >= "2021-06-01"]
    totals = []
    for bp in [5, 25]:
        ledger = replay(df, bp / 10000)
        ledger.to_csv(OUT / f"ledger_{bp}.csv.gz", index=False, float_format="%.7f")
        for model, g in ledger.groupby("model", sort=False):
            gross = (
                g.loc[g.action.isin(["sell", "exit estimate"]), "value"].sum()
                - g.loc[g.action == "buy", "value"].sum()
            )
            end = g.equity.iloc[-1]
            assert abs(gross - g.cost.sum() + CAP - end) < 1e-5
            assert g.units.iloc[-1] == 0 and (g.cash >= 0).all()
            totals.append(
                dict(
                    model=model,
                    bp=bp,
                    sessions=len(g),
                    end=end,
                    net=end - CAP,
                    cost=g.cost.sum(),
                    peak_loss_pct=g.drawdown.max(),
                    worst_day=g.change.min(),
                    up100=(g.change >= 100).sum(),
                    down100=(g.change <= -100).sum(),
                    loss_days=(g.change < 0).sum(),
                    buys=(g.action == "buy").sum(),
                    active_days=(g.units > 0).sum(),
                    blocked=g.action.str.contains("skipped|deferred").sum(),
                )
            )
    res = pd.DataFrame(totals)
    res.to_csv(OUT / "results.csv", index=False, float_format="%.5f")
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    run()
