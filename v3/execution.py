"""One cash-equity trade at a time. No deposits, leverage or broker interface."""

import math

import numpy as np

from market import clock


class MissingPrice(ValueError):
    pass


CAP = 5000.0
RISK = 25.0
DAY = 50.0
BASE = 0.0005
STRESS = 0.0015


def fee(v, buy):
    return round(
        (min(20, v * 0.0003) + v * 0.0000317) * 1.18
        + math.floor(v * (0.00003 if buy else 0.00025) + 0.5),
        2,
    )


def costs(q, a, b, side, slip):
    return (
        fee(q * a * (1 + side * slip), side == 1)
        + fee(q * b * (1 - side * slip), side == -1)
        + q * slip * (a + b)
    )


def order(row, side, cash, used_loss, slip):
    if side not in (-1, 1) or (side == -1 and not row.shortable):
        return None
    allowance = min(RISK, DAY - max(used_loss, 0))
    limit = row.price * 1.004
    qty = int(min(CAP, cash) / limit)
    while qty > 0:
        worst = limit * row.stop * qty + costs(
            qty, limit, limit * (1 + row.stop), side, slip
        )
        if worst <= allowance and qty * limit * (1 + slip) + fee(
            qty * limit * (1 + slip), True
        ) <= min(cash, CAP):
            return dict(
                qty=qty,
                side=side,
                risk=worst,
                cost_bp=1e4
                * costs(qty, row.price, row.price, side, slip)
                / (row.price * qty),
            )
        qty -= 1
    return None


def path(row, tape, side):
    # Observe through slot i-1. Leave one entire five-minute candle for latency.
    j = int(row.slot) + 1
    entry = tape[j, 0]
    if not math.isfinite(entry):
        return None
    if abs(entry / row.price - 1) > 0.004:
        return None
    stop = entry * (1 - side * row.stop)
    for k in range(j, j + 6):
        o, h, low, c, v = tape[k]
        if not np.isfinite([o, h, low, c, v]).all():
            raise MissingPrice(("Missing exit path", row.date, row.symbol, clock(k)))
        if (side == 1 and low <= stop) or (side == -1 and h >= stop):
            return entry, (min(stop, o) if side == 1 else max(stop, o)), j, k, "stop"
    exit_price = tape[j + 6, 0]
    if not math.isfinite(exit_price):
        raise MissingPrice("Missing exit bar")
    return entry, exit_price, j, j + 6, "time"


def settle(row, tape, request, slip):
    side = request["side"]
    q = request["qty"]
    result = path(row, tape, side)
    if result is None:
        return None
    a, b, j, k, reason = result
    gross = q * side * (b - a)
    cost = costs(q, a, b, side, slip)
    return dict(
        date=row.date,
        symbol=row.symbol,
        signal=clock(int(row.slot)),
        entry_time=clock(j),
        exit_bar=clock(k),
        reason=reason,
        side="long" if side == 1 else "short",
        qty=q,
        entry=a,
        exit=b,
        exposure=q * a,
        risk=request["risk"],
        gross=gross,
        cost=cost,
        pnl=gross - cost,
    )
