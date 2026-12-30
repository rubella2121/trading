"""Optional during-session monitor for a single trading day. Writes local paper decisions only."""

import datetime as dt
import json
import time
import urllib.parse

import numpy as np

from execution import BASE, CAP, settle
from market import SLOTS, clock, parse, signals
from shadow import watch
from sources import IST, PAPER, download, pool, stamp
from train import choose, load, predict


def now():
    return dt.datetime.now(IST)


def wait_until(t):
    while (left := (t - now()).total_seconds()) > 0:
        time.sleep(min(20, left))


def fetch(symbol, day, start, end, interval):
    sym = urllib.parse.quote(symbol, safe="")
    url = f"https://groww.in/v1/api/charting_service/v2/chart/exchange/NSE/segment/CASH/{sym}?endTimeInMillis={end}&intervalInMinutes={interval}&startTimeInMillis={start}"
    return json.loads(download(url))["candles"]


def candle(symbol, day):
    return parse(
        fetch(symbol, day, stamp(day), int(now().timestamp() * 1000), 5), [day]
    )[day]


def once():
    t = now()
    day = t.date().isoformat()
    opening = t.replace(hour=9, minute=15, second=0, microsecond=0)
    if t.weekday() > 4 or t > opening + dt.timedelta(minutes=SLOTS[-1] * 5 + 3):
        print("Outside observation hours. No paper session started.")
        return
    models, model = load()
    start = str(t.date() - dt.timedelta(days=21))
    prior = sorted(
        set(
            dt.datetime.fromtimestamp(c[0], IST).date().isoformat()
            for c in fetch("NIFTYBEES", day, stamp(start), stamp(day) - 1000, 1440)
            if dt.datetime.fromtimestamp(c[0], IST).weekday() < 5
        )
    )
    p = watch(day, prior)
    cash = CAP
    count = 0
    # An exclusive file prevents restarting the same day and resetting the loss budget.
    with (PAPER / (day + "-observer.jsonl")).open("x") as f:

        def put(event, **kw):
            entry = json.dumps(
                dict(at=now().isoformat(), event=event, **kw), allow_nan=False
            )
            print(entry, flush=True)
            f.write(entry + "\n")
            f.flush()

        put("paper session", watchlist=p.symbol.tolist(), cash=cash)
        for slot in SLOTS:
            if count >= 2 or cash <= CAP - 50:
                break
            due = opening + dt.timedelta(minutes=5 * slot)
            cutoff = due + dt.timedelta(minutes=4)
            if now() >= cutoff:
                continue
            wait_until(due + dt.timedelta(seconds=30))
            quotes = {}

            def read(s):
                quotes[s] = candle(s, day)

            errors = pool(p.symbol, read)
            if errors:
                put("missing quotes", signal=clock(slot))
                continue
            tape = np.stack([quotes[s] for s in p.symbol])
            tape[:, slot:] = np.nan
            matrix = signals(p, tape, [slot])
            if matrix.empty:
                put("insufficient current prices", signal=clock(slot))
                continue
            result = choose(
                predict(matrix, models), model, cash, max(0, CAP - cash), BASE
            )
            if result is None or now() >= cutoff:
                put("skip", signal=clock(slot))
                continue
            edge, row, request = result
            put(
                "virtual order",
                signal=clock(slot),
                symbol=row.symbol,
                request=request,
                edge_bp=edge,
            )
            # The order, timeout and stop are determined before entry. Reconcile the
            # hypothetical exit from completed candles only, before the next decision.
            wait_until(due + dt.timedelta(minutes=41))
            bars = candle(row.symbol, day)
            if not np.isfinite(bars[slot + 1 : slot + 8]).all():
                put("unresolved execution, halted")
                return
            trade = settle(row, bars, request, BASE)
            if trade:
                cash += trade["pnl"]
                count += 1
            put("virtual result", trade=trade, cash=cash)
        put("end", cash=cash, completed=count)


if __name__ == "__main__":
    once()
