"""Diagnostics only. Never uses sensitivity results to choose policy weights."""

import pandas as pd

from fetch import ROOT, exchange
from replay import replay

OUT = ROOT / "out"


def inspect():
    ledger = pd.read_csv(OUT / "ledger_5.csv.gz")
    s = ledger[ledger.model == "Selector"].copy()
    a = s[s.action == "buy"].reset_index(drop=True)
    b = s[s.action == "sell"].reset_index(drop=True)
    assert (a.traded == b.traded).all() and (a.quantity == b.quantity).all()
    pairs = pd.DataFrame(
        dict(
            bought=a.date,
            sold=b.date,
            symbol=a.traded,
            quantity=a.quantity,
            net=b.value - b.cost - a.value - a.cost,
        )
    )
    assert abs(pairs.net.sum() - s.change.sum()) < 0.001
    print(pairs.nlargest(4, "net"))
    pairs.to_csv(OUT / "roundtrips.csv", index=False)
    print(pairs.groupby("symbol").net.sum().round(2))
    df = pd.read_csv(OUT / "forecasts.csv.gz", parse_dates=["date"])
    df = df[df.date >= "2021-06-01"].copy()
    df.loc[df.symbol == "SILVERBEES", "eligible"] = False
    no_silver = replay(df, 0.0005)
    print("ex silver", no_silver[no_silver.model == "Selector"].iloc[-1].equity)
    no_silver[no_silver.model == "Selector"].to_csv(
        OUT / "without_silver.csv", index=False
    )
    cross = OUT / "large_moves.csv"
    if not cross.exists():
        dates = (
            set(s.nlargest(3, "change").date)
            | set(s.nsmallest(3, "change").date)
            | set(pairs.nlargest(1, "net").bought)
        )
        data = []
        for day in sorted(dates):
            ref = exchange(day, False)
            src = df[df.date == day]
            x = ref.merge(src, on="symbol")
            for r in x.itertuples():
                data.append(
                    dict(
                        date=day,
                        symbol=r.symbol,
                        official=r.close,
                        price=r.price,
                        gap=abs(r.close - r.price),
                    )
                )
        pd.DataFrame(data).to_csv(cross, index=False)
    checks = pd.read_csv(cross)
    print("extra checks", len(checks), checks.gap.max())
    assert checks.gap.max() < 0.005


if __name__ == "__main__":
    inspect()
