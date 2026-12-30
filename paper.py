"""Append one weekly decision using published NSE closes. Virtual balances only."""

import datetime as dt
import hashlib
import json
import os
import urllib.error

import pandas as pd

from engine import AUTO, CANDIDATES, CAUTIOUS, initial, step
from fetch import (
    ALL,
    BASE,
    CUTOFF,
    ETF,
    FRED,
    IST,
    ROOT,
    StaleReport,
    bars,
    exchange,
    fred,
)
from models import LIVE, OUT, predict_frozen
from signals import panel, raw

HOME = ROOT / "paper"
JOURNAL = HOME / "journal.json"


def signature():
    weights = [LIVE / name for name in ("params.json", "lightgbm.txt", "xgboost.json")]
    src = [
        ROOT / name
        for name in ("signals.py", "engine.py", "models.py", "paper.py", "fetch.py")
    ]
    data = [BASE / (s + ".csv") for s in ALL + ["macro", "checks"]]
    return hashlib.sha256(
        b"".join(p.read_bytes() for p in weights + src + data)
    ).hexdigest()


def start():
    hist = pd.read_csv(OUT / "ledger_5.csv.gz")
    accounts = initial()
    for s in CANDIDATES:
        # Use historical relative changes to initialize the selector, never carry holdings.
        h = hist[hist.model == s].tail(61).equity.to_list()
        accounts[s]["history"] = [5000 * x / h[-1] for x in h]
    return dict(
        fingerprint=signature(),
        asof=CUTOFF,
        processed=CUTOFF,
        accounts=accounts,
        entries=[],
        forward=[],
        reviews=[],
    )


def get_week(last, friday):
    days = pd.date_range(pd.Timestamp(last) + pd.Timedelta(days=1), friday)
    # Cross-check the exchange calendar against daily fund bars. Report every available
    # exchange session, including special weekend trading days.
    known = {r[0] for r in bars("NIFTYBEES", last, str(friday))}
    if last not in known:
        raise ValueError("Historical calendar check failed")
    parts = []
    for day in days:
        key = day.date().isoformat()
        try:
            frame = exchange(key)
        except StaleReport:
            if key not in known:
                continue
            raise
        except urllib.error.HTTPError as ex:
            if ex.code == 404 and key not in known:
                continue
            raise
        if set(frame.symbol) != set(ALL) or len(frame) != len(ALL):
            raise ValueError("Incomplete NSE input " + key)
        parts.append(frame)
    if not parts:
        raise ValueError("No new NSE reports. Do not infer a fill.")
    obs = pd.concat(parts, ignore_index=True)
    if set(obs.date) != (known - {last}):
        raise ValueError("NSE and vendor calendars disagree")
    if (friday - dt.date.fromisoformat(max(obs.date))).days > 2:
        raise ValueError("Latest prices too old")
    return obs


def compute(j, obs, macro, friday, now):
    d, _m, _ = raw()
    frames = [d]
    if j["forward"]:
        frames.append(pd.DataFrame(j["forward"]))
    combined = pd.concat(frames + [obs], ignore_index=True)
    if (
        combined.duplicated(["date", "symbol"]).any()
        or obs.date.min() <= j["processed"]
    ):
        raise ValueError("Duplicate or stale market session")
    if (
        obs.date.max() > str(friday)
        or not ((obs.low > 0) & (obs.low <= obs.close) & (obs.close <= obs.high)).all()
    ):
        raise ValueError("Invalid date or OHLC")
    prices = combined.pivot(index="date", columns="symbol", values="close")
    if (
        prices[ETF].pct_change(fill_method=None).loc[obs.date.min() :].abs().max().max()
        > 0.225
    ):
        raise ValueError(
            "Potential split or price shock. Check corporate actions first."
        )
    if any(
        (pd.Timestamp(friday) - macro[s].last_valid_index()).days > 21 for s in FRED
    ):
        raise ValueError("Stale macro series")
    x, _ = panel(combined[combined.date >= str(friday - dt.timedelta(days=410))], macro)
    x = x[x.date > j["asof"]].copy()
    latest = x.date.max()
    mask = x.eligible & (x.date == latest)
    if mask.sum() < 5:
        raise ValueError("Check current number of eligible funds")
    p = predict_frozen(x[mask])
    x.loc[mask, p.columns] = p
    for when, g in x.groupby("date"):
        logged = step(
            j["accounts"],
            when.date(),
            g.set_index("symbol").to_dict("index"),
            when == latest,
        )
        j["entries"].extend(logged)
    j["processed"] = str(friday)
    j["asof"] = latest.date().isoformat()
    j["forward"].extend(json.loads(obs.to_json(orient="records")))
    j["reviews"].append(
        dict(
            week=str(friday),
            recorded=now.isoformat(),
            date=j["asof"],
            probabilities=x.loc[mask].set_index("symbol")[list(p)].to_dict("index"),
            next_targets={n: b["target"] or "Cash" for n, b in j["accounts"].items()},
        )
    )
    return j


def persist(j):
    HOME.mkdir(exist_ok=True)
    temp = HOME / f".{os.getpid()}.json"
    temp.write_text(json.dumps(j, allow_nan=False, indent=1) + "\n")
    os.replace(temp, JOURNAL)
    if j["entries"]:
        pd.DataFrame(j["entries"]).to_csv(HOME / "sessions.csv", index=False)


def summary(j):
    print(
        "Paper only | as of", j["asof"], "| completed weekly reviews", len(j["reviews"])
    )
    for n in [CAUTIOUS, AUTO, "Ensemble", "Nifty 50", "Nasdaq 100", "Gold"]:
        b = j["accounts"][n]
        print(
            n,
            "INR",
            round(b["equity"], 2),
            "held",
            b["holding"] or "cash",
            "units",
            b["units"],
            "next virtual target",
            b["target"] or "cash",
        )


def update():
    now = dt.datetime.now(IST)
    j = json.loads(JOURNAL.read_text()) if JOURNAL.exists() else start()
    if j["fingerprint"] != signature():
        raise ValueError(
            "Input or model version changed. Preserve the existing paper trial."
        )
    if not JOURNAL.exists():
        if (now.date() - dt.date.fromisoformat(CUTOFF)).days > 7:
            raise ValueError(
                "Cannot start a retrospective forward trial. Use the archived replay instead."
            )
        persist(j)
    if now.weekday() not in (4, 5, 6) or (now.weekday() == 4 and now.hour < 19):
        summary(j)
        print("No new decisions outside the weekly window.")
        return
    friday = now.date() - dt.timedelta(days=now.weekday() - 4)
    if (
        str(friday) > "2027-03-26"
        or str(friday) <= j["processed"]
        or len(j["reviews"]) >= 13
    ):
        summary(j)
        return
    obs = get_week(j["asof"], friday)
    j = compute(j, obs, fred(), friday, now)
    if JOURNAL.exists() and json.loads(JOURNAL.read_text())["processed"] >= str(friday):
        raise RuntimeError("Review already recorded")
    persist(j)
    summary(j)


if __name__ == "__main__":
    update()
