"""Tests for the design invariants. They need no datasets or network."""

import unittest

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from calibration.config import FN
from calibration.data import prefixes, split
from calibration.evaluate import fit_rules, validate_odds
from calibration.metrics import local_loss, murphy, reliability
from calibration.rules import (
    Platt,
    audit_flips,
    fit_iso,
    fit_platt,
    fixed,
    odds_score,
    review,
    tune,
)
from calibration.simulate import run


class ProtocolTests(unittest.TestCase):
    def test_group_disjoint_and_nested(self):
        y = np.arange(1000) % 7 == 0
        g = np.arange(1000)
        g[4:30] = g[0]
        train, pool, test = split(y.astype(int), g, 27)
        self.assertFalse(set(g[train]) & set(g[pool]))
        self.assertFalse(set(g[test]) & set(g[np.r_[train, pool]]))
        order = prefixes(y[pool], (50, 100, 150), 5)
        self.assertTrue(set(order[:50]) < set(order[:100]) < set(order[:150]))

    def test_threshold_search_against_enumeration(self):
        rng = np.random.default_rng(42)
        for _ in range(120):
            s = rng.integers(0, 8, 50) / 7
            delta = rng.integers(-5, 5, len(s))
            for eligible in (None, s > 0.2):
                allowed = np.ones(len(s), bool) if eligible is None else eligible
                tau = tune(s, delta, eligible)
                if eligible is not None:
                    self.assertGreater(tau, 0)
                act = allowed & (s > tau)
                options = [allowed & (s > t) for t in np.r_[-np.inf, np.unique(s)]]
                self.assertEqual(
                    (delta[act].sum(), act.sum()), min((delta[d].sum(), d.sum()) for d in options)
                )

    def test_endpoints_and_ties(self):
        p = np.array([0.0, 0.2, 0.2, 1.0])
        self.assertEqual(tune(p, np.ones(4)), np.inf)
        self.assertEqual(tune(p, -np.ones(4)), -np.inf)
        self.assertEqual(tune(p, np.zeros(4)), np.inf)
        self.assertEqual(tune(p, np.zeros(4), p > 2), np.inf)
        z = np.array([0.5, np.nextafter(0.5, 1.0)])
        np.testing.assert_array_equal(z > tune(z, np.array([1, -1])), [False, True])

    def test_pav_on_ties_and_tiny_scores(self):
        rng = np.random.default_rng(0)
        for tied in (True, False):
            p = rng.random(600)
            if tied:
                p = np.round(p, 1)
            y = rng.binomial(1, 0.2 + 0.6 * p)
            iso = fit_iso(p, y)
            pred = IsotonicRegression(out_of_bounds="clip").fit(p, y)
            grid = np.linspace(0, 1, 1001)
            np.testing.assert_allclose(iso(grid), pred.predict(grid), atol=1e-12)
            for fn in FN:
                tau = tune(p, 1 - (1 + fn) * y)
                self.assertEqual(
                    fixed(y, iso(p) > 1 / (1 + fn), fn).sum(), fixed(y, p > tau, fn).sum()
                )
        tiny = np.array([1e-60, 1e-59, 1e-58])
        np.testing.assert_array_equal(fit_iso(tiny, np.array([0, 1, 1]))(tiny), [0, 1, 1])

    def test_hand_counterexample_and_exact_boundary(self):
        y = np.r_[np.ones(12), np.zeros(88), np.ones(70), np.zeros(30)]
        p = np.repeat([0.16, 0.40], 100)
        g = np.repeat([0.08, 0.70], 100)
        self.assertEqual(roc_auc_score(y, p), roc_auc_score(y, g))
        self.assertAlmostEqual(((y - p) ** 2).mean(), 0.2036)
        self.assertAlmostEqual(((y - g) ** 2).mean(), 0.1586)
        for c, a, b in [(9, 118, 138), (1, 82, 42)]:
            d0, d1 = p > 1 / (1 + c), g > 1 / (1 + c)
            l0, l1 = fixed(y, d0, c), fixed(y, d1, c)
            self.assertEqual((l0.sum(), l1.sum()), (a, b))
            self.assertEqual(audit_flips(d0, d1, l0, l1)["net"], a - b)
        d = np.array([0.1, 0.10001]) > 0.1
        e = ~d
        self.assertEqual(audit_flips(d, e, np.array([1.0, 0.0]), np.array([0.0, 1.0]))["flips"], 2)

    def test_odds_identity_and_counterexample(self):
        p = np.array([0.2, 0.05, 0.0, 1.0, 0.51, 0.85])
        a = np.array([20.0, 100.0, 8.0, 12.0, 0.0, 5.0])
        for b in (-2.0, 0.20, 2.0):
            validate_odds(p, a, 5, b)
        w = odds_score(p, a, 5)
        self.assertTrue(w[0] < w[1] and p[0] * a[0] < p[1] * a[1])
        q = Platt(2, np.log(8), "test")(p)
        self.assertTrue(q[0] * a[0] > 5 > q[1] * a[1])
        np.testing.assert_allclose(review(np.ones(6), q * a > 5, a, 5)[:2], [5, 100])

    def test_platt_calibration_and_diagnostics(self):
        p = np.repeat([0.2, 0.4, 0.6, 0.8], 100)
        y = np.concatenate([np.arange(100) < n for n in (20, 40, 60, 80)]).astype(int)
        fit = fit_platt(p, y)
        np.testing.assert_allclose([fit.a, fit.b], [1, 0], atol=1e-6)
        self.assertIn("separation", fit_platt(p, (p > 0.5).astype(int)).status)
        self.assertIn("nonpositive", fit_platt(p, 1 - y).status)
        with self.assertRaises(ValueError):
            fit_platt(p, np.zeros(len(y)))
        self.assertEqual(fit_rules(p, y)[0].status, "ok")

    def test_integral_and_bins(self):
        p = np.array([0.0, 0.1, 0.1, 0.6, 0.7, 1.0])
        y = np.array([1, 1, 0, 1, 0, 0])
        self.assertAlmostEqual(local_loss(y, p, 0.5, 0.5), ((p - y) ** 2).mean())
        for scheme in ("width", "quantile"):
            ece, tab = reliability(y, p, scheme)
            self.assertEqual(tab["count"].sum(), len(y))
            self.assertEqual(tab["positives"].sum(), y.sum())
            self.assertTrue(0 <= ece <= 1)
        for fn in FN:
            t = 1 / (fn + 1)
            self.assertAlmostEqual(
                murphy(y, p, np.array([t]))[0], fixed(y, p > t, fn).mean() / (fn + 1)
            )

    def test_oracle_has_zero_regret(self):
        outcomes, gap = run(seeds=[1], nt=400)
        self.assertEqual(outcomes.query("rule=='Oracle'").regret.abs().max(), 0)
        self.assertGreaterEqual(outcomes.regret.min(), -1e-12)
        np.testing.assert_allclose(gap.net, gap.gross_saved - gap.gross_lost)


if __name__ == "__main__":
    unittest.main()
