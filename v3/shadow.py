"""Weekly replay of each new daily session using the locked V3 weights, without reading future prices at decision time."""

import datetime as dt
import hashlib
import json
import os

import numpy as np
import pandas as pd

from execution import CAP
from market import parse, signals
from sources import (
    DATA,
    IST,
    PAPER,
    ROOT,
    calendar,
    cash,
    chunk,
    daily,
    pool,
    shortlist,
)
from train import FROZEN, load, predict, simulate

ORIGIN = "2026-12-30"
V1 = ROOT.parent / "paper" / "journal.json"
FILE = PAPER / "v3.json"


def fingerprint():
    files = (
        [
            ROOT / f
            for f in [
                "shadow.py",
                "sources.py",
                "market.py",
                "train.py",
                "execution.py",
            ]
        ]
        + [FROZEN / f for f in ["long.txt", "short.txt", "meta.json"]]
        + [DATA / "universe.csv"]
    )
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def watch(day, prior):
    if sorted(set(prior)) != prior or len(prior) < 5 or prior[-1] >= day:
        raise ValueError("Provide 5 distinct completed sessions before the scan")
    u = pd.read_csv(DATA / "universe.csv")
    if len(u) != 500 or not u.symbol.is_unique:
        raise ValueError("Invalid universe")
    for d in prior[-5:]:
        cash(d)
    screen = shortlist(daily(prior[-5:]), u.symbol.tolist(), set(u[u.shortable].symbol))
    top = screen[screen.signal_date == prior[-1]].reset_index(drop=True)
    if len(top) < 5:
        raise ValueError("Insufficient usable liquidity")
    return top.assign(date=day)


def bars_for(picks):
    day = picks.date.iloc[0]
    errors = pool(list(picks.symbol), lambda sym: chunk(sym, day, day))
    if errors:
        raise ValueError("Incomplete quote batch")
    tape = np.stack([parse(chunk(s, day, day), [day])[day] for s in picks.symbol])
    if np.sum(np.isfinite(tape[:, 67, 0])) < 5:
        raise ValueError("Session not yet available")
    return tape


def replay_day(p, tape, balances):
    if p.date.nunique() != 1 or p.symbol.duplicated().any():
        raise ValueError("One day per visit")
    models, choice = load()
    data = predict(signals(p, tape), models)
    if data.slot.nunique() != 7:
        raise ValueError("Not all decision times available")
    result = {}
    for tag, model in [("gated", choice), ("comparison", choice + " gross")]:
        summary, days, fills, log = simulate(
            data, tape, [p.date.iloc[0]], model, initial=balances[tag]
        )
        result[tag] = dict(
            end=float(summary["end"]),
            net=float(summary["net"]),
            cost=float(summary["cost"]),
            trades=fills.to_dict("records"),
            decisions=log.to_dict("records"),
        )
    return result


def start(now):
    if str(now.date()) != ORIGIN:
        raise ValueError("Do not backfill a new forward trial")
    return dict(
        signature=fingerprint(),
        created=now.isoformat(),
        last=ORIGIN,
        prior=(calendar() + [ORIGIN])[-5:],
        balances={"gated": CAP, "comparison": CAP},
        days=[],
    )


def process(j, session_dates, now):
    if fingerprint() != j["signature"]:
        raise ValueError("Frozen V3 version changed")
    if session_dates != sorted(set(session_dates)):
        raise ValueError("Unordered session dates")
    for day in session_dates:
        if day <= j["last"]:
            continue
        if (
            day > str(now.date())
            or (day == str(now.date()) and now.hour < 17)
            or day > "2027-03-26"
        ):
            raise ValueError("Outside the closed session window")
        if dt.date.fromisoformat(day).weekday() >= 5:
            j["days"].append(dict(date=day, skipped="special weekend session"))
        else:
            p = watch(day, j["prior"])
            tape = bars_for(p)
            results = replay_day(p, tape, j["balances"])
            if any(r["trades"] for r in results.values()):
                cash(day)
                ranges = daily([day]).set_index("SYMBOL")
                for result in results.values():
                    for fill in result["trades"]:
                        ref = ranges.loc[fill["symbol"]]
                        for value in (fill["entry"], fill["exit"]):
                            if not (
                                ref.LOW_PRICE - 0.02 <= value <= ref.HIGH_PRICE + 0.02
                            ):
                                raise ValueError("Execution outside the exchange range")
            j["days"].append(
                dict(
                    date=day,
                    replayed_at=now.isoformat(),
                    symbols=p.symbol.tolist(),
                    results=results,
                )
            )
            j["balances"] = {k: r["end"] for k, r in results.items()}
            j["prior"] = (j["prior"] + [day])[-5:]
        j["last"] = day
    return j


def main():
    now = dt.datetime.now(IST)
    source = json.loads(V1.read_text())
    new = not FILE.exists()
    j = start(now) if new else json.loads(FILE.read_text())
    old = j["last"]
    dates = sorted(set(r["date"] for r in source["forward"]))
    if source["asof"] != (dates[-1] if dates else ORIGIN) or old > source["asof"]:
        raise ValueError("Missing weekly calendar")
    process(j, dates, now)
    if new or old != j["last"]:
        tmp = FILE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(j, allow_nan=False, indent=1))
        os.replace(tmp, FILE)
    print("V3 simulated daily replays, through", j["last"], len(j["days"]), "dates")
    for kind, v in j["balances"].items():
        rows = [item["results"][kind] for item in j["days"] if "results" in item]
        print(
            kind,
            round(v, 2),
            "INR",
            sum(len(r["trades"]) for r in rows),
            "paper trades",
            sum(r["net"] >= 100 for r in rows),
            "days gaining INR 100",
        )


if __name__ == "__main__":
    main()
