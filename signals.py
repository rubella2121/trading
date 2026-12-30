"""Point-in-time features. Forward outcomes are only constructed for model fitting and audit."""

import numpy as np
import pandas as pd

from fetch import ALL, BASE, CUTOFF, ETF, FRED, STOCKS


def raw():
    d = pd.concat([pd.read_csv(BASE / (s + ".csv")) for s in ALL], ignore_index=True)
    check = pd.read_csv(BASE / "checks.csv")
    a = d.merge(check, on=["date", "symbol"], suffixes=("_vendor", "_nse"))
    a = a[a.symbol.isin(ETF)].copy()
    a["gap"] = (a.close_vendor - a.close_nse).abs()
    assert (a.loc[a.date < CUTOFF, "gap"] < 0.005).all()
    last = check[check.date == CUTOFF]
    assert set(last.symbol) == set(ALL)
    d = pd.concat([d[d.date < CUTOFF], last], ignore_index=True)
    if d.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate bar")
    if not ((d.low > 0) & (d.close >= d.low) & (d.close <= d.high)).all():
        raise ValueError("bad OHLC")
    return d, pd.read_csv(BASE / "macro.csv", index_col=0, parse_dates=True), a


def panel(d, macro):
    # NIFTYBEES defines the reference trading calendar. No forward fill for instrument returns.
    d = d.copy()
    d["date"] = pd.to_datetime(d.date)
    cal = d.loc[d.symbol.eq("NIFTYBEES"), "date"].sort_values()

    def wide(col):
        return d.pivot(index="date", columns="symbol", values=col).loc[cal]

    c = wide("close")
    vol = wide("volume")
    high, low = wide("high"), wide("low")
    ctx = pd.DataFrame(index=c.index)
    for n in (5, 21):
        ctx[f"nifty_{n}"] = c.NIFTYBEES.pct_change(n, fill_method=None)
    ctx["nifty_vol"] = c.NIFTYBEES.pct_change(fill_method=None).rolling(21).std()
    ctx["vix"] = c.INDIAVIX.ffill(limit=3).fillna(20)
    ctx["vix_available"] = c.INDIAVIX.notna().astype(int)
    ctx["index_gap"] = (
        (c.NIFTY.pct_change(5, fill_method=None) - ctx.nifty_5)
        .fillna(0)
        .clip(-0.05, 0.05)
    )
    stocks = c[STOCKS].pct_change(21, fill_method=None)
    ctx["breadth"] = stocks.gt(0).sum(axis=1) / stocks.count(axis=1)
    ctx["dispersion"] = stocks.clip(-0.4, 0.4).std(axis=1)
    lag = (
        macro[FRED]
        .sort_index()
        .ffill()
        .shift(freq="14D")
        .reindex(c.index, method="ffill")
    )
    for macro_id in FRED:
        ctx[macro_id] = (
            lag[macro_id].diff(21)
            if macro_id == "DFF"
            else lag[macro_id].pct_change(21, fill_method=None)
        )
    tables = []
    for sym in ETF:
        p = c[sym]
        r = p.pct_change(fill_method=None)
        u = vol[sym] * p
        df = ctx.copy()
        for n in (1, 5, 10, 21, 63, 126):
            df[f"r{n}"] = p.pct_change(n, fill_method=None)
        for n in (10, 21, 63):
            df[f"sd{n}"] = r.rolling(n).std()
            df[f"trend{n}"] = p / p.rolling(n).mean() - 1
        df["rel21"] = df.r21 - df.nifty_21
        df["from_high"] = p / p.rolling(63).max() - 1
        df["range5"] = ((high[sym] - low[sym]) / p).rolling(5).median()
        df["rsi14"] = r.clip(lower=0).rolling(14).sum() / r.abs().rolling(14).sum()
        df["activity"] = np.log((u + 1) / (u.rolling(21).median() + 1)).clip(-5, 5)
        df["foreign"] = float(sym in ["MON100", "HNGSNGBEES"])
        df["metal"] = float(sym in ["GOLDBEES", "SILVERBEES"])
        features = list(df)
        df["symbol"] = sym
        df["price"] = p
        df["tradable"] = (high[sym] > low[sym]) & (vol[sym] > 0)
        df["liquid"] = u.rolling(21).median().ge(1e6) & (
            df.tradable.rolling(21).sum() >= 18
        )
        tables.append(df)
    out = (
        pd.concat(tables)
        .reset_index()
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )
    out["eligible"] = (
        out.liquid
        & out.tradable
        & out.sd21.between(0.001, 0.035)
        & np.isfinite(out[features]).all(axis=1)
    )
    return out, features


def labels(frame):
    x = frame.copy()
    g = x.groupby("symbol", sort=False)
    # Signal at close t, next close entry and five more sessions to exit.
    x["future"] = g.price.shift(-6) / g.price.shift(-1) - 1
    x["end_label"] = g.date.shift(-6)
    x["win"] = x.future.gt(0.005).astype(int)
    return x
