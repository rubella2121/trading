"""Independent, append-only-in-time comparison. No network, order placement or V1 writes."""

import datetime as dt
import hashlib
import json
import os

import numpy as np
import pandas as pd

from allocation import PLANS, advance, new_book, review
from challenger import PRIVATE, ROOT, features, predict, raw
from fetch import CUTOFF, ETF, IST
from paper import JOURNAL, signature

TRIAL = JOURNAL.with_name("v2_journal.json")
WEIGHTS = PRIVATE / "production.json"


def stamp():
    files = [ROOT / n for n in ["challenger.py", "allocation.py", "v2paper.py"]] + [
        WEIGHTS
    ]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def latest(d, macro, asof):
    # Both deployed specifications use only price, range, volume and volatility inputs.
    # The V1 eligibility mask is checked against the recorded weekly eligible universe.
    start = str(dt.date.fromisoformat(asof) - dt.timedelta(days=410))
    x = features(d[d.date.between(start, asof)], macro)
    x = x[x.date == asof].copy()
    ok = x.eligible
    weights = json.loads(WEIGHTS.read_text())
    if weights["training"]["last_label"] != CUTOFF or ok.sum() < 5:
        raise ValueError("Unexpected model or universe")
    for col, kind in [("V2", "direction"), ("Risk", "risk")]:
        x.loc[ok, col] = predict(x.loc[ok], weights[kind])
    return x.set_index("symbol").to_dict("index")


def begin():
    d, macro, _ = raw()
    rows = latest(d, macro, CUTOFF)
    books = {p: new_book() for p in PLANS}
    for p, b in books.items():
        review(b, rows, p, 0.0005)
    return dict(
        asof=CUTOFF,
        created=dt.datetime.now(IST).isoformat(),
        signature=stamp(),
        books=books,
        entries=[],
        reviews=[],
        scored=[],
    )


def settle(j, prices):
    """Score each dated forecast once, after the sixth subsequent session."""
    for review_item in j["reviews"]:
        if review_item.get("scored"):
            continue
        future = prices[prices.index > review_item["date"]].iloc[:6]
        if len(future) < 6:
            continue
        for s, r in review_item["forecasts"].items():
            series = future[s].to_numpy()
            if not np.isfinite(series).all():
                raise ValueError("Missing evaluation data")
            rms = float(np.sqrt(np.mean((series[1:] / series[:-1] - 1) ** 2)))
            won = int(series[-1] / series[0] - 1 > 0.005)
            j["scored"].append(
                dict(
                    date=review_item["date"],
                    symbol=s,
                    ended=future.index[-1],
                    actual_vol=rms,
                    win=won,
                    v1_brier=(r["v1"] - won) ** 2,
                    v2_brier=(r["v2"] - won) ** 2,
                    sd21_abs=abs(r["sd21"] - rms),
                    risk_abs=abs(r["risk"] - rms),
                )
            )
        review_item["scored"] = True


def update_shadow(j, source, now):
    if j["signature"] != stamp():
        raise ValueError("Frozen V2 signature changed")
    if j["asof"] > source["asof"]:
        raise ValueError("V1 journal is behind")
    if j["asof"] == source["asof"]:
        return False
    new = [r for r in source["reviews"] if r["date"] > j["asof"]]
    if len(new) != 1 or new[0]["date"] != source["asof"]:
        raise ValueError("Gap in paper review history")
    last = new[0]
    if not (0 <= (now.date() - dt.date.fromisoformat(last["week"])).days <= 2):
        raise ValueError("Do not backdate a decision")
    d, macro, _ = raw()
    df = pd.DataFrame(source["forward"])
    if df.date.max() != last["date"]:
        raise ValueError("Invalid price horizon")
    forward = df[(df.date > j["asof"]) & df.symbol.isin(ETF)]
    for date, g in forward.groupby("date"):
        if set(g.symbol) != set(ETF) or len(g) != len(ETF):
            raise ValueError("Invalid weekly input")
        bars = {
            r.symbol: dict(price=r.close, tradable=r.high > r.low and r.volume > 0)
            for r in g.itertuples()
        }
        for plan, b in j["books"].items():
            result = advance(b, bars, 0.0005)
            j["entries"].append(dict(date=date, model=plan, **result))
    rows = latest(pd.concat([d, df], ignore_index=True), macro, last["date"])
    forecasts = {
        s: dict(
            v2=r["V2"],
            risk=r["Risk"],
            sd21=r["sd21"],
            v1=last["probabilities"][s]["Ensemble"],
        )
        for s, r in rows.items()
        if r["eligible"]
    }
    if set(forecasts) != set(last["probabilities"]):
        raise ValueError("Eligibility mismatch")
    for plan, b in j["books"].items():
        review(b, rows, plan, 0.0005)
    j["reviews"].append(
        dict(
            date=last["date"],
            recorded=now.isoformat(),
            forecasts=forecasts,
            orders={k: v["pending"].copy() for k, v in j["books"].items()},
        )
    )
    j["asof"] = last["date"]
    settle(j, df.pivot(index="date", columns="symbol", values="close"))
    return True


def run():
    source = json.loads(JOURNAL.read_text())
    if signature() != source["fingerprint"]:
        raise ValueError("V1 data changed")
    now = dt.datetime.now(IST)
    new = not TRIAL.exists()
    if new and (source["reviews"] or str(now.date()) > CUTOFF):
        raise ValueError("Missing V2 journal. Never recreate after the trial started.")
    j = begin() if new else json.loads(TRIAL.read_text())
    if update_shadow(j, source, now) or new:
        tmp = TRIAL.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(j, allow_nan=False, indent=1) + "\n")
        os.replace(tmp, TRIAL)
    print("Paper only", j["asof"], "reviews", len(j["reviews"]))
    for plan, b in j["books"].items():
        print(plan, round(b["equity"], 2), "INR", b["units"])
    if j["scored"]:
        a = pd.DataFrame(j["scored"])
        print(
            "Completed prediction dates",
            a.date.nunique(),
            a[["v1_brier", "v2_brier", "sd21_abs", "risk_abs"]].mean(),
        )


if __name__ == "__main__":
    run()
