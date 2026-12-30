"""Chronology, finance and simulated forward-journal regression tests for V2."""

import datetime as dt
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from allocation import CORE, PLANS, RISK, advance, new_book, review, weights
from challenger import PRIVATE, PUBLIC, features, raw, targets, train_year
from fetch import CUTOFF, IST
from v2paper import begin, latest, settle, update_shadow


class ChallengerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.m, _ = raw()
        cls.x = targets(features(cls.d, cls.m))

    def test_label_offsets(self):
        a = self.x[self.x.symbol == "NIFTYBEES"].reset_index(drop=True)
        v = a.price.to_numpy()
        for k in (220, 3500, len(a) - 7):
            ret = v[k + 2 : k + 7] / v[k + 1 : k + 6] - 1
            self.assertAlmostEqual(a.realized[k], np.sqrt((ret**2).mean()))
            self.assertEqual(a.end_label[k], a.date[k + 6])
        self.assertTrue(a.realized.tail(6).isna().all())

    def test_fit_does_not_see_future_data(self):
        cut = "2023-01-01"
        a, meta = train_year(self.x, 2023)
        x = self.x.copy()
        x.loc[x.end_label >= cut, ["win", "realized", "ex5"]] = 100
        b, meta2 = train_year(x, 2023)
        self.assertEqual((a, meta), (b, meta2))
        self.assertLess(meta["last_label"], cut)
        self.assertEqual(meta["n"], 14507)

    def test_signal_time(self):
        d = self.d.copy()
        d.loc[d.date > "2023-12-01", "close"] *= 3
        v = features(d, self.m)
        pd.testing.assert_frame_equal(
            v[v.date <= "2023-12-01"], self.x[v.columns][v.date <= "2023-12-01"]
        )

    def test_serialized_fit_and_cash_limits(self):
        live = latest(self.d, self.m, CUTOFF)
        for name in PLANS:
            b = new_book()
            w = weights(live, name)
            self.assertAlmostEqual(sum(w.values()), 1)
            self.assertTrue(all(0 < k < 0.67 for k in w.values()))
            review(b, live, name, 0.0005)
            self.assertEqual(sum(b["units"].values()), 0)
            shocked = {s: {**live[s], "price": live[s]["price"] * 1.5} for s in CORE}
            r = advance(b, shocked, 0.0005)
            self.assertGreaterEqual(b["cash"], 0)
            self.assertLessEqual(r["spent"], 5000)
        for s in CORE:
            self.assertTrue(0 < live[s]["Risk"] < 0.2 and 0 < live[s]["V2"] < 1)

    def test_scoring_waits_six_sessions_and_never_duplicates(self):
        j = {
            "reviews": [
                {
                    "date": "2027-01-01",
                    "forecasts": {"X": dict(risk=0.01, sd21=0.01, v1=0.5, v2=0.51)},
                }
            ],
            "scored": [],
        }
        p = pd.DataFrame(
            {"X": [100.0, 101.0, 102.0, 102.0, 102.0, 102.0]},
            index=pd.bdate_range("2027-01-04", periods=6).strftime("%Y-%m-%d"),
        )
        settle(j, p.iloc[:5])
        self.assertEqual(len(j["scored"]), 0)
        settle(j, p)
        settle(j, p)
        self.assertEqual(len(j["scored"]), 1)
        self.assertEqual(j["scored"][0]["win"], 1)

    def test_mock_new_week(self):
        # Exercise the real code on a historical fixture, without writing trial files.
        j = begin()
        j["asof"] = "2026-12-18"
        bars = self.d[self.d.date.between("2026-12-21", "2026-12-24")]
        past = self.d[self.d.date <= "2026-12-18"]
        rows = latest(self.d, self.m, "2026-12-24")
        probs = {s: dict(Ensemble=0.5) for s, row in rows.items() if row["eligible"]}
        src = {
            "asof": "2026-12-24",
            "reviews": [
                dict(date="2026-12-24", week="2026-12-25", probabilities=probs)
            ],
            "forward": json.loads(bars.to_json(orient="records")),
        }
        now = dt.datetime(2026, 12, 25, 21, tzinfo=IST)
        with patch("v2paper.raw", return_value=(past, self.m, None)):
            self.assertTrue(update_shadow(j, src, now))
            self.assertFalse(update_shadow(j, src, now))
        self.assertEqual(len(j["entries"]), 12)
        self.assertEqual(len(j["reviews"]), 1)
        self.assertEqual(len(j["scored"]), 0)
        json.dumps(j, allow_nan=False)
        j["signature"] = "changed"
        with self.assertRaises(ValueError):
            update_shadow(j, src, now)

    def test_reconciliation(self):
        for bp in (5, 25):
            a = pd.read_csv(PRIVATE / f"ledger_{bp}.csv.gz")
            for name, g in a.groupby("model"):
                self.assertEqual(len(g), 1238)
                self.assertGreaterEqual(g.cash.min(), 0)
                self.assertAlmostEqual(
                    g.equity.iloc[-1], 5000 + g.received.sum() - g.spent.sum(), places=4
                )
                self.assertAlmostEqual(
                    g.equity.iloc[-1], 5000 + g.change.sum(), places=4
                )
                self.assertTrue((g[list(CORE)].iloc[-1] == 0).all())
        t = pd.read_csv(PUBLIC / "starts.csv")
        self.assertEqual(len(t[t.plan == RISK]), 208)
        self.assertTrue((t.groupby("start").size() == 3).all())
