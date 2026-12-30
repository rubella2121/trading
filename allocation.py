"""Compare the three existing passive benchmarks as one basket. Next-session virtual orders only."""

import math

import numpy as np
import pandas as pd

from challenger import PRIVATE, PUBLIC, ROOT
from engine import CAP, fee

CORE = ("NIFTYBEES", "MON100", "GOLDBEES")
CONTROL = "Equal hold"
RISK = "Risk only"
POLICY = "V2 allocation"
PLANS = [CONTROL, RISK, POLICY]


def new_book():
    return dict(
        cash=CAP,
        units={s: 0 for s in CORE},
        pending={},
        equity=CAP,
        peak=CAP,
        review_count=0,
        started=False,
    )


def weights(rows, plan):
    if plan == CONTROL:
        return {s: 1 / 3 for s in CORE}
    if not all(rows[s]["eligible"] for s in CORE):
        return None
    # Average inverse volatility with equal weighting to reduce estimation noise.
    # A capped relative-probability tilt cannot change any raw risk weight by over 10%.
    center = np.mean([rows[s]["V2"] for s in CORE])
    values = {}
    for s in CORE:
        prob = rows[s]["V2"]
        vol = rows[s]["Risk"]
        if not (0 <= prob <= 1 and 0 < vol < 1):
            raise ValueError("Invalid forecast")
        tilt = max(-0.10, min(0.10, 4 * (prob - center))) if plan == POLICY else 0.0
        values[s] = (1 + tilt) / max(0.005, vol)
    return {s: float(1 / 6 + 0.5 * values[s] / sum(values.values())) for s in CORE}


def review(b, rows, plan, slip):
    b["review_count"] += 1
    if b["started"] and (plan == CONTROL or (b["review_count"] - 1) % 13):
        return
    w = weights(rows, plan)
    if w is None:
        return
    eq = b["equity"]
    if (
        b["started"]
        and max(abs(b["units"][s] * rows[s]["price"] / eq - w[s]) for s in CORE) < 0.125
    ):
        return
    changes = {}
    for s in CORE:
        p = rows[s]["price"]
        goal = math.floor(w[s] * eq / (p * (1 + slip)))
        q = goal - b["units"][s]
        # Do not pay a fixed depository charge for a minor adjustment.
        if not b["started"] or abs(q * p) >= max(500, 0.05 * eq):
            if q:
                changes[s] = q
    b["pending"] = changes
    b["started"] = True


def advance(b, rows, slip, final=False):
    # Quantities were selected at a prior close. Cancel or downsize unaffordable buys.
    # Execute sells first, deferring all new purchases by one more session on switches.
    prev = b["equity"]
    requested = b["pending"].copy()
    if final:
        requested = {s: -n for s, n in b["units"].items() if n}
    selling = any(q < 0 for q in requested.values())
    b["pending"] = {}
    actions = []
    cost = buys = sells = 0.0
    for s, q in requested.items():
        if not q:
            continue
        r = rows[s]
        p = r["price"]
        if q > 0 and selling:
            b["pending"][s] = q
            continue
        if not r["tradable"]:
            if not final:
                b["pending"][s] = q
                actions.append("blocked " + s)
                continue
            # For terminal valuation only. Record a mark net of estimated costs.
            actions.append("marked " + s)
        if q > 0:
            while q > 0 and q * p * (1 + slip) + fee(q * p * (1 + slip), s, True) > min(
                b["cash"], CAP - buys
            ):
                q -= 1
            if not q:
                continue
        v = abs(q) * p
        f = v * slip + fee(v * (1 + slip if q > 0 else 1 - slip), s, q > 0)
        b["cash"] -= q * p + f
        b["units"][s] += q
        if q > 0:
            buys += v + f
        else:
            sells += v - f
        actions.append(f"{s} {q:+d}")
        cost += f
    eq = b["cash"] + sum(q * rows[s]["price"] for s, q in b["units"].items())
    assert (
        b["cash"] >= -1e-6
        and min(b["units"].values()) >= 0
        and buys <= CAP + 1e-6
        and math.isfinite(eq)
    )
    b["peak"] = max(b["peak"], eq)
    b["equity"] = eq
    return dict(
        actions=", ".join(actions),
        cash=b["cash"],
        equity=eq,
        change=eq - prev,
        cost=cost,
        spent=buys,
        received=sells,
        drawdown=100 * (1 - eq / b["peak"]),
        **b["units"],
    )


def simulate(data, plan, slip):
    book = new_book()
    log = []
    review(book, data[0][1], plan, slip)
    for i, (date, rows) in enumerate(data[1:], 1):
        final = i == len(data) - 1
        result = advance(book, rows, slip, final)
        if not final and date.isocalendar()[:2] != data[i + 1][0].isocalendar()[:2]:
            review(book, rows, plan, slip)
        log.append(dict(date=date, model=plan, **result))
    ledger = pd.DataFrame(log)
    assert not any(book["units"].values())
    assert abs(CAP + ledger.received.sum() - ledger.spent.sum() - book["equity"]) < 1e-6
    return ledger


def day_data(f):
    return [
        (t.date(), g.set_index("symbol").to_dict("index"))
        for t, g in f[f.symbol.isin(CORE)].groupby("date")
    ]


def run():
    f = pd.read_csv(PRIVATE / "forecast.csv.gz", parse_dates=["date"])
    days = day_data(f[f.date >= "2021-12-31"])
    summary = []
    for bp in [5, 25]:
        ledgers = []
        for plan in PLANS:
            a = simulate(days, plan, bp / 1e4)
            ledgers.append(a)
            summary.append(
                dict(
                    model=plan,
                    bp=bp,
                    sessions=len(a),
                    end=a.equity.iloc[-1],
                    net=a.equity.iloc[-1] - CAP,
                    cost=a.cost.sum(),
                    peak_loss_pct=a.drawdown.max(),
                    worst_day=a.change.min(),
                    up100=sum(a.change >= 100),
                    down100=sum(a.change <= -100),
                    loss_days=sum(a.change < 0),
                    trade_days=((a.spent + a.received) > 0).sum(),
                )
            )
        pd.concat(ledgers).to_csv(PRIVATE / f"ledger_{bp}.csv.gz", index=False)
    res = pd.DataFrame(summary)
    prior = pd.read_csv(ROOT / "out" / "results.csv")
    prior = prior[
        prior.model.isin(
            ["Selector", "Ensemble", "Nifty 50", "Nasdaq 100", "Gold", "Cash"]
        )
    ].copy()
    prior["model"] = prior.model.replace(
        {"Selector": "V1 selector", "Ensemble": "V1 ensemble"}
    )
    results = pd.concat(
        [res, prior.drop(columns=["buys", "active_days", "blocked"])], ignore_index=True
    )
    results.to_csv(PUBLIC / "comparison.csv", index=False, float_format="%.5f")
    print(res.round(2).to_string(index=False))
    print(
        ledgers[-1][ledgers[-1].actions != ""][["date", "actions", "equity"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    run()
