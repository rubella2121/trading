"""Offline tests. Integration checks also run when the private research data are present."""

import datetime as dt
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import observe
import shadow
from execution import BASE, CAP, DAY, RISK, STRESS, MissingPrice, costs, order, path
from market import SLOTS, clock, parse, read_tape, signals
from sources import DATA, IST, OUT, REPORT, daily, stamp
from train import choose, load, simulate

DATE = "2026-09-01"


def sample():
    p = pd.DataFrame(
        [
            dict(
                date=DATE,
                symbol=str(i),
                prev=100.0,
                turnover=5000.0,
                typical=0.035,
                shortable=(i % 2 == 0),
            )
            for i in range(6)
        ]
    )
    t = np.tile(np.array([100.0, 100.1, 99.9, 100.0, 40000.0]), (6, 75, 1))
    return p, t


def high_confidence(x, weights=None):
    return x.assign(Ridge_long=70.0, Ridge_short=-2.0)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.p, self.t = sample()
        self.r = SimpleNamespace(
            date=DATE, symbol="0", slot=6, price=100.0, stop=0.005, shortable=True
        )

    def test_prices_are_local_and_ordered(self):
        candle = [stamp(DATE) / 1000 + 555 * 60, 100, 101, 99, 100, 300]
        arr = parse([candle], [DATE])[DATE]
        self.assertEqual(arr[0, 4], 300)
        self.assertTrue(np.isnan(arr[1:]).all())
        with self.assertRaises(ValueError):
            parse([candle, candle], [DATE])

    def test_future_cannot_affect_features_or_selection(self):
        x = signals(self.p, self.t, [6])
        self.t[:, 6:] = np.nan
        y = signals(self.p, self.t, [6])
        pd.testing.assert_frame_equal(x, y)
        self.assertEqual(
            choose(high_confidence(x), "Ridge", CAP, 0, BASE),
            choose(high_confidence(y), "Ridge", CAP, 0, BASE),
        )
        self.t[:2, 0] = np.nan
        self.assertTrue(signals(self.p, self.t, [6]).empty)

    def test_no_fill_before_delay_and_no_extra_hold(self):
        a = self.t[0]
        a[6, 2] = 80.0
        self.assertEqual(path(self.r, a, 1), (100.0, 100.0, 7, 13, "time"))
        a[7, 0] = 101.0
        self.assertIsNone(path(self.r, a, 1))
        self.r.slot = SLOTS[-1]
        self.assertEqual(clock(path(self.r, a, 1)[3]), "14:50")

    def test_stops_with_gaps_on_both_sides(self):
        a = self.t[0]
        a[8] = [96, 101, 95, 100, 10000]
        self.assertEqual(path(self.r, a, 1)[1], 96)
        a[8] = [104, 105, 99, 104, 10000]
        self.assertEqual(path(self.r, a, -1)[1], 104)

    def test_missing_execution(self):
        a = self.t[0]
        a[13] = np.nan
        with self.assertRaises(MissingPrice):
            path(self.r, a, 1)
        a[8] = np.nan
        with self.assertRaises(MissingPrice):
            path(self.r, a, -1)
        a[7] = np.nan
        self.assertIsNone(path(self.r, a, -1))

    def test_sizing_and_direction(self):
        for funds in (120.0, 1500.0, 5000.0, 7200.0):
            for side in (1, -1):
                q = order(self.r, side, funds, 0, BASE)
                self.assertLessEqual(q["risk"], RISK)
                self.assertLessEqual(q["qty"] * 100.4, min(CAP, funds))
        self.assertIsNone(order(self.r, 1, 10, 0, BASE))
        self.assertIsNone(order(self.r, 1, CAP, DAY, BASE))
        self.assertLessEqual(order(self.r, 1, CAP, 47, BASE)["risk"], 3)
        self.r.shortable = False
        self.assertIsNone(order(self.r, -1, CAP, 0, BASE))

    def test_cost_filter_and_daily_limit(self):
        x = high_confidence(signals(self.p, self.t))
        summary, days, fills, _ = simulate(x, self.t, [DATE], "Ridge")
        self.assertEqual(len(fills), 2)
        self.assertLess(fills.exit_bar.iloc[0], fills.signal.iloc[1])
        self.assertAlmostEqual(summary["net"], -fills.cost.sum())
        self.assertAlmostEqual(days.balance.iloc[0], CAP + summary["net"])
        self.assertGreater(costs(45, 100, 100, 1, STRESS), costs(45, 100, 100, 1, BASE))
        x["Ridge_long"] = 10.0
        self.assertIsNone(choose(x, "Ridge", CAP, 0, BASE))
        self.assertIsNotNone(choose(x, "Ridge gross", CAP, 0, BASE))

    def test_forward_rejects_changed_code_and_early_dates(self):
        with patch.object(shadow, "fingerprint", return_value="v3"):
            now = dt.datetime(2026, 12, 31, 12, tzinfo=IST)
            with self.assertRaises(ValueError):
                shadow.process({"signature": "v2"}, [], now)
            j = dict(signature="v3", last=shadow.ORIGIN)
            with self.assertRaises(ValueError):
                shadow.process(j, ["2026-12-31"], now)
            with self.assertRaises(ValueError):
                shadow.process(j, ["2026-12-31", "2026-12-31"], now)
            with self.assertRaises(ValueError):
                shadow.watch("2026-12-31", ["2026-12-31"] * 5)

    def test_observer_simulated_clock(self):
        time = [dt.datetime(2026, 9, 1, 9, tzinfo=IST)]

        def wait(target):
            time[0] = max(time[0], target)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(observe, "PAPER", Path(folder)),
            patch.object(observe, "now", lambda: time[0]),
            patch.object(observe, "wait_until", wait),
            patch.object(observe, "load", return_value=(None, "Ridge")),
            patch.object(observe, "fetch", return_value=[]),
            patch.object(observe, "watch", return_value=self.p),
            patch.object(observe, "predict", high_confidence),
            patch.object(observe, "candle", lambda s, d: self.t[int(s)]),
            redirect_stdout(io.StringIO()),
        ):
            observe.once()
            data = [
                json.loads(line)
                for line in next(Path(folder).glob("*.jsonl")).read_text().splitlines()
            ]
            self.assertEqual(
                [r["event"] for r in data],
                [
                    "paper session",
                    "virtual order",
                    "virtual result",
                    "virtual order",
                    "virtual result",
                    "end",
                ],
            )
            self.assertEqual(data[-1]["completed"], 2)
            self.assertLess(data[-1]["cash"], CAP)
            self.assertLess(data[1]["at"][11:16], data[2]["trade"]["entry_time"])
            with self.assertRaises(FileExistsError):
                observe.once()


@unittest.skipUnless(
    (OUT / "gross_trades.csv").exists() and (DATA / "tape.npz").exists(),
    "Use the research archive or run the study first",
)
class Study(unittest.TestCase):
    def test_picks_use_previous_data(self):
        p, t = read_tape()
        self.assertTrue((p.signal_date < p.date).all())
        self.assertEqual(len(p), 243 * 12)
        self.assertTrue((p.groupby("date").symbol.nunique() == 12).all())
        self.assertEqual(t.shape, (len(p), 75, 5))
        self.assertFalse(p.duplicated(["date", "symbol"]).any())
        self.assertEqual(len(pd.read_csv(DATA / "universe.csv")), 500)
        _, name = load()
        self.assertEqual(name, "Ridge")

    def test_trade_audit(self):
        fills = pd.read_csv(OUT / "gross_trades.csv")
        self.assertEqual(len(fills), 160)
        ranges = daily(sorted(fills.date.unique())).set_index(["date", "SYMBOL"])
        eligible = set(pd.read_csv(DATA / "universe.csv").query("shortable").symbol)
        cash = CAP
        for fill in fills.itertuples():
            ref = ranges.loc[(fill.date, fill.symbol)]
            for price in (fill.entry, fill.exit):
                self.assertTrue(ref.LOW_PRICE - 0.02 <= price <= ref.HIGH_PRICE + 0.02)
            self.assertLessEqual(fill.exposure, min(cash, CAP))
            self.assertLessEqual(fill.risk, RISK)
            self.assertLess(fill.signal, fill.entry_time)
            self.assertLessEqual(fill.exit_bar, "14:50")
            if fill.side == "short":
                self.assertIn(fill.symbol, eligible)
            cash += fill.gross - fill.cost
            self.assertAlmostEqual(cash, fill.balance)
        self.assertAlmostEqual(cash, 4352.13, places=2)
        self.assertEqual(len(pd.read_csv(OUT / "decisions.csv")), 560)
        self.assertEqual(pd.read_csv(REPORT / "daily.csv").trades.sum(), 0)

    def test_forward_replay_and_repeat(self):
        previous = shadow.calendar()[-5:]
        p = shadow.watch(shadow.ORIGIN, previous)
        cache = [
            DATA / f"bars-{s}-{shadow.ORIGIN}-{shadow.ORIGIN}.json.gz" for s in p.symbol
        ]
        if not all(path.exists() for path in cache):
            self.skipTest("30 Dec dry-run data absent")
        now = dt.datetime(2026, 12, 30, 19, tzinfo=IST)
        j = dict(
            signature=shadow.fingerprint(),
            last=previous[-1],
            prior=previous,
            days=[],
            balances=dict(gated=CAP, comparison=CAP),
        )
        with redirect_stdout(io.StringIO()):
            shadow.process(j, [shadow.ORIGIN], now)
            before = json.dumps(j, allow_nan=False)
            shadow.process(j, [shadow.ORIGIN], now)
        self.assertEqual(before, json.dumps(j))
        self.assertEqual(j["balances"]["gated"], CAP)
        self.assertEqual(len(j["days"][0]["results"]["comparison"]["trades"]), 2)


if __name__ == "__main__":
    unittest.main()
