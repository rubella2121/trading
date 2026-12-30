"""Offline checks for data causality, ledger mechanics and the frozen weekly job."""

import copy
import datetime as dt
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import paper
from engine import AUTO, CAUTIOUS, METHODS, fee, initial, quantity, step
from fetch import CUTOFF, ETF, IST
from models import OUT, predict_frozen, training_rows
from signals import labels, panel, raw


class Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.m, cls.a = raw()
        cls.x, cls.f = panel(cls.d, cls.m)

    def test_inputs(self):
        self.assertFalse(self.d.duplicated(["date", "symbol"]).any())
        self.assertTrue((self.a[self.a.date < CUTOFF].gap < 0.005).all())
        self.assertTrue(self.x[self.x.date == CUTOFF].price.notna().all())
        self.assertEqual(len(self.f), 31)

    def test_purge(self):
        labeled = labels(self.x)
        for y in range(2017, 2028):
            t = pd.Timestamp(y, 1, 1)
            a = training_rows(labeled, t)
            self.assertLess(a.end_label.max(), t)
            self.assertGreater(len(a), 0)
        sample = labeled[labeled.symbol == "NIFTYBEES"].reset_index(drop=True)
        self.assertAlmostEqual(
            sample.future[1200], sample.price[1206] / sample.price[1201] - 1
        )

    def test_future_price_isolation(self):
        d = self.d.copy()
        d.loc[d.date > "2025-06-02", "close"] *= 2
        macro = self.m.copy()
        macro.loc["2025-05-20":] *= 4
        y, _ = panel(d, macro)
        pd.testing.assert_frame_equal(
            self.x[self.x.date <= "2025-06-02"], y[y.date <= "2025-06-02"]
        )

    def test_budget(self):
        for fund in ETF:
            for budget in (95, 1000, 5000, 11000):
                for sl in (0.0005, 0.0025):
                    for p in (15.93, 150.0, 2488.0, 5100.0):
                        q = quantity(budget, p, fund, sl)
                        self.assertLessEqual(
                            q * p * (1 + sl) + fee(q * p * (1 + sl), fund, True),
                            min(5000, budget) + 1e-6,
                        )
                        r = quantity(budget, p, fund, sl, 0.02)
                        if r:
                            v = r * p
                            self.assertLessEqual(
                                v * (0.02 + 2 * sl)
                                + fee(v * (1 + sl), fund, True)
                                + fee(v * (1 - sl), fund, False),
                                25,
                            )

    def test_signal_delay(self):
        state = initial()
        for s in state:
            state[s]["target"] = ""
        values = {
            "price": 100,
            "eligible": True,
            "sd21": 0.012,
            "r5": 0.01,
            "r63": 0.1,
            "trend63": 0.1,
            "rsi14": 0.55,
            "tradable": True,
        }
        for n in METHODS:
            values[n] = 0.65
        bars = {"NIFTYBEES": values}
        step(state, dt.date(2026, 12, 18), bars, True)
        self.assertEqual(state["Ensemble"]["units"], 0)
        step(state, dt.date(2026, 12, 21), bars, False)
        self.assertGreater(state["Ensemble"]["units"], 0)
        state["Ensemble"]["target"] = ""
        values["tradable"] = False
        step(state, dt.date(2026, 12, 22), bars, False)
        self.assertGreater(state["Ensemble"]["units"], 0)
        values["tradable"] = True
        step(state, dt.date(2026, 12, 23), bars, False)
        self.assertEqual(state["Ensemble"]["units"], 0)

    def test_frozen_predict(self):
        rows = self.x[self.x.eligible].tail(50)
        p = predict_frozen(rows)
        self.assertTrue(np.isfinite(p).all().all())
        self.assertTrue(((p >= 0) & (p <= 1)).all().all())
        np.testing.assert_allclose(p.Ensemble, p[METHODS[:-1]].mean(axis=1))

    def test_paper_trial_mock_week(self):
        # Historical fixture for mechanics only. Never persist or claim as future results.
        trial = paper.start()
        trial["processed"] = trial["asof"] = "2026-12-18"
        friday = dt.date(2026, 12, 25)
        now = dt.datetime(2026, 12, 25, 20, tzinfo=IST)
        old = self.d[self.d.date <= "2026-12-18"]
        recent = self.d[self.d.date.between("2026-12-21", "2026-12-24")]
        with patch.object(paper, "raw", return_value=(old, self.m, self.a)):
            result = paper.compute(copy.deepcopy(trial), recent, self.m, friday, now)
            self.assertEqual(len(result["reviews"]), 1)
            self.assertEqual(result["asof"], "2026-12-24")
            self.assertEqual(result["accounts"][AUTO]["units"], 0)
            self.assertEqual(result["accounts"][CAUTIOUS]["cash"], 5000)
            with self.assertRaises(ValueError):
                paper.compute(result, recent, self.m, friday, now)
            with self.assertRaises(ValueError):
                paper.compute(trial, recent, self.m.loc[:"2026-10-01"], friday, now)
            json.dumps(result, allow_nan=False)

    def test_ledger(self):
        for bp in (5, 25):
            df = pd.read_csv(OUT / f"ledger_{bp}.csv.gz")
            for n, g in df.groupby("model"):
                self.assertGreaterEqual(g.cash.min(), 0)
                self.assertTrue((g.units >= 0).all())
                self.assertTrue(
                    (
                        g.loc[g.action == "buy", "value"]
                        + g.loc[g.action == "buy", "cost"]
                        <= 5000.0001
                    ).all()
                )
                self.assertAlmostEqual(
                    5000 + g.change.sum(), g.equity.iloc[-1], places=3
                )
                self.assertEqual(g.units.iloc[-1], 0)
                if n == "Cash":
                    self.assertTrue((g.equity == 5000).all())


if __name__ == "__main__":
    unittest.main()
