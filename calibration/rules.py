"""Numerics for fitting probabilities, threshold search and loss accounting."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

from .config import EPS


def clipped(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def clip_rate(p):
    return np.mean((p <= EPS) | (p >= 1 - EPS))


@dataclass(frozen=True)
class Platt:
    a: float
    b: float
    status: str

    def __call__(self, p):
        return expit(self.a * logit(clipped(p)) + self.b)


def fit_platt(p, y):
    """Unpenalized Bernoulli MLE on log odds, with a recorded separation fallback."""
    x = logit(clipped(p))
    if np.unique(y).size < 2:
        raise ValueError("Both classes are required for recalibration")
    pos, neg = x[y == 1], x[y == 0]
    separated = pos.min() >= neg.max() or neg.min() >= pos.max()

    def solve(l2):
        def objective(theta):
            a, b = theta
            z = a * x + b
            r = expit(z) - y
            loss = np.mean(np.logaddexp(0.0, z) - y * z) + l2 * a * a / 2
            return loss, np.array([(r * x).mean() + l2 * a, r.mean()])

        return minimize(
            objective, [1.0, 0.0], jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 500}
        )

    def converged(opt):
        return np.isfinite(opt.x).all() and np.max(np.abs(opt.jac)) <= 1e-7

    status = "ok"
    fit = None if separated else solve(0.0)
    if separated or not converged(fit):
        status = "separation_ridge" if separated else "nonconvergence_ridge"
        fit = solve(1e-6)
        if not converged(fit):
            raise ArithmeticError(f"Platt failed after fallback: {fit.message}")
    a, b = fit.x
    if a <= 0:
        status += "_nonpositive"
    return Platt(a, b, status)


def fit_iso(p, y):
    """Pool exact ties only, then linearly interpolate the PAV knots in p space."""
    unique, ix, count = np.unique(p, return_inverse=True, return_counts=True)
    freq = np.bincount(ix, weights=y) / count
    # Some GNB probabilities are distinct yet closer than sklearn's absolute
    # merging tolerance. Ranks preserve exact ordering for PAV, not for interpolation.
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    iso.fit(np.arange(len(unique), dtype=float), freq, sample_weight=count)
    knots = unique[iso.X_thresholds_.astype(int)]
    values = iso.y_thresholds_

    def predict(s):
        return np.interp(s, knots, values)

    return predict


def tune(score, delta, eligible=None):
    """Minimize the sum of incremental losses for score > tau, seeking fewer actions.

    delta is action loss minus inaction loss. Use integer cents on real amounts.
    If eligible is given only those rows are admissible and tau must be positive.
    """
    restricted = eligible is not None
    if restricted:
        mask = eligible & (score > 0)
        score, delta = score[mask], delta[mask]
    if not len(score):
        return np.inf
    order = np.argsort(-score, kind="stable")
    s = score[order]
    ends = np.r_[0, np.flatnonzero(s[:-1] != s[1:]) + 1, len(s)]
    changes = np.r_[0, np.cumsum(delta[order])][ends]
    k = ends[np.argmin(changes)]
    if not k:
        return np.inf
    if k == len(s):
        return s[-1] / 2 if restricted else -np.inf
    lo, hi = s[k], s[k - 1]
    midpoint = lo + (hi - lo) * 0.5
    # Adjacent machine floats can round a midpoint up to the included group.
    return midpoint if midpoint < hi else lo


def fixed(y, d, fn):
    """Also valid for true conditional risk q in the simulation."""
    return np.where(d, 1 - y, fn * y)


def review(y, d, amount, fee):
    return np.where(d, fee, amount * y)


def odds_score(p, amount, fee):
    u = clipped(p)
    return (u / (1 - u)) * (amount - fee)


def audit_flips(d0, d1, l0, l1, amount=None):
    flip = d0 != d1
    diff = (l0 - l1)[flip]
    gain = diff[diff > 0].sum()
    harm = -diff[diff < 0].sum()
    net = gain - harm
    assert np.isclose(net, l0.sum() - l1.sum(), rtol=1e-11, atol=1e-8)
    peak = diff[np.argmax(np.abs(diff))] if len(diff) else 0.0
    return dict(
        flips=int(flip.sum()),
        flip_rate=flip.mean(),
        to_action=int((~d0 & d1).sum()),
        to_pass=int((d0 & ~d1).sum()),
        helpful=int((diff > 0).sum()),
        harmful=int((diff < 0).sum()),
        neutral=int((diff == 0).sum()),
        gross_saved=gain,
        gross_lost=harm,
        net=net,
        saving=net / len(d0),
        peak=peak,
        saving_without_peak=(net - peak) / len(d0),
        disputed_amount=amount[flip].sum() if amount is not None else np.nan,
    )
