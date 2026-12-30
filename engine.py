"""Deterministic, long-only INR paper ledger. There is no live trading interface."""

from math import floor, isfinite

CAP = 5000.0
METHODS = ["Logistic", "Forest", "XGBoost", "LightGBM", "Ensemble"]
CANDIDATES = METHODS + ["Momentum", "Pullback"]
PASSIVE = {"Nifty 50": "NIFTYBEES", "Nasdaq 100": "MON100", "Gold": "GOLDBEES"}
AUTO = "Selector"
CAUTIOUS = "Risk sized"
NAMES = list(PASSIVE) + ["Cash"] + CANDIDATES + [AUTO, CAUTIOUS]


def initial():
    return {
        s: dict(
            cash=CAP,
            holding="",
            units=0,
            equity=CAP,
            history=[CAP],
            target=PASSIVE.get(s, ""),
            risk_vol=0.0,
            choice=s,
            paused=0,
            week="",
            week_open=CAP,
            peak=CAP,
            wait=0,
        )
        for s in NAMES
    }


def fee(v, s, buy):
    base = round(1.18 * v * (0.000030699 + 0.000001 + 0.000000001), 2)
    if buy:
        return base + floor(v * 0.00015 + 0.5)
    taxable = s not in ("MON100", "HNGSNGBEES", "SILVERBEES", "GOLDBEES")
    return base + 14.75 + (floor(0.00001 * v + 0.5) if taxable else 0)


def score(h):
    h = h[-61:]
    peak = h[0]
    dd = 0
    for v in h:
        peak = max(peak, v)
        dd = max(dd, 1 - v / peak)
    return h[-1] / h[0] - 1 - 0.5 * dd


def recommend(name, bars):
    ranked = []
    for s, row in bars.items():
        if not row["eligible"]:
            continue
        if name == "Momentum":
            points = row["r63"]
            if points <= 0 or row["trend63"] <= 0:
                continue
        elif name == "Pullback":
            if row["r5"] > -0.02 or row["rsi14"] > 0.45:
                continue
            points = -row["r5"]
        else:
            points = row[name]
            if not isfinite(points) or points < 0.56:
                continue
        ranked.append((points, s))
    return max(ranked)[1] if ranked else ""


def quantity(budget, p, s, slip, risk_vol=None):
    q = int(min(budget, CAP) / (p * (1 + slip)))
    while q > 0:
        v = q * p
        cost = v * slip + fee(v * (1 + slip), s, True)
        risk = (
            0
            if risk_vol is None
            else v * risk_vol + cost + v * slip + fee(v * (1 - slip), s, False)
        )
        if v + cost <= min(CAP, budget) and risk <= 25:
            break
        q -= 1
    return q


def step(state, day, bars, review, slip=0.0005, final=False):
    """Fill prior instructions at this close. Only then allow a weekly choice."""
    week = day.strftime("%G-%V")
    result = {}
    for name, b in state.items():
        prev = b["equity"]
        if week != b["week"]:
            b["week_open"] = prev
            b["week"] = week
        trade = ""
        action = ""
        q = 0
        cost = 0.0
        gross = 0.0
        target = "" if final else b["target"]
        s = b["holding"]
        if s and s != target:
            r = bars[s]
            if r["tradable"] or final:
                q = b["units"]
                gross = q * r["price"]
                trade = s
                cost = gross * slip + fee(gross * (1 - slip), s, False)
                b["cash"] += gross - cost
                b["units"] = 0
                b["holding"] = ""
                action = "sell" if r["tradable"] else "exit estimate"
            else:
                action = "sell deferred"
        elif not s and target:
            r = bars[target]
            if r["tradable"]:
                q = quantity(
                    b["cash"],
                    r["price"],
                    target,
                    slip,
                    b["risk_vol"] if name == CAUTIOUS else None,
                )
                if q:
                    trade = target
                    gross = q * r["price"]
                    cost = gross * slip + fee(gross * (1 + slip), target, True)
                    assert gross + cost <= CAP + 1e-6
                    b["cash"] -= gross + cost
                    b["units"] = q
                    b["holding"] = target
                    action = "buy"
                else:
                    action = "size skipped"
            else:
                action = "buy skipped"
            if not q:
                b["target"] = ""
        s = b["holding"]
        eq = b["cash"] + (b["units"] * bars[s]["price"] if s else 0)
        assert (
            isfinite(eq)
            and b["cash"] >= -1e-6
            and b["units"] >= 0
            and bool(s) == bool(b["units"])
        )
        b["equity"] = eq
        b["peak"] = max(eq, b["peak"])
        b["history"] = (b["history"] + [eq])[-61:]
        if name == CAUTIOUS and not final:
            if eq - prev <= -50 or eq - b["week_open"] <= -150:
                b["paused"] = 5
                b["target"] = ""
            elif b["paused"] > 0:
                b["paused"] -= 1
        result[name] = dict(
            date=str(day),
            model=name,
            action=action,
            traded=trade,
            quantity=q,
            value=gross,
            cost=cost,
            holding=s,
            units=b["units"],
            cash=b["cash"],
            equity=eq,
            change=eq - prev,
            drawdown=100 * (1 - eq / b["peak"]),
        )
    if review and not final:
        # Candidate accounts only use observations through the current close.
        best = max(["Cash"] + CANDIDATES, key=lambda n: score(state[n]["history"]))
        for n in CANDIDATES:
            state[n]["target"] = recommend(n, bars)
        for n in [AUTO, CAUTIOUS]:
            b = state[n]
            b["choice"] = best if not b["paused"] else "Cash"
            want = state[b["choice"]]["target"]
            b["target"] = want
            b["risk_vol"] = bars[want]["sd21"] if want else 0.0
    for name, b in state.items():
        result[name].update(
            review=review and not final,
            choice=b["choice"],
            target_next="" if final else b["target"],
        )
    return list(result.values())
