"""Reliability bins and threshold losses with consistent strict cutoffs."""

import numpy as np
from sklearn.metrics import roc_auc_score

from .config import FN
from .rules import clip_rate, clipped

GRID = np.unique(
    np.round(
        np.r_[np.linspace(0, 1, 201), np.geomspace(0.00001, 0.1, 101), [1 / (1 + k) for k in FN]],
        12,
    )
)


def reliability(y, p, scheme, bins=15):
    if scheme == "width":
        edges = np.linspace(0.0, 1.0, bins + 1)
    elif scheme == "quantile":
        edges = np.quantile(p, np.linspace(0.0, 1.0, bins + 1))
    else:
        raise ValueError(scheme)
    # Quantile ties stay together. Empty bands remain explicit.
    ix = np.searchsorted(edges[1:-1], p, side="right")
    count = np.bincount(ix, minlength=bins)
    pos = np.bincount(ix, weights=y, minlength=bins).astype(int)
    probs = np.bincount(ix, weights=p, minlength=bins)
    denom = np.where(count > 0, count, np.nan)
    ece = np.abs(pos - probs).sum() / len(p)
    return ece, dict(
        scheme=scheme,
        bin=np.arange(1, bins + 1),
        lo=edges[:-1],
        hi=edges[1:],
        count=count,
        positives=pos,
        predicted=probs / denom,
        observed=pos / denom,
    )


def metrics(y, p):
    s = clipped(p)
    result = dict(
        auc=roc_auc_score(y, p),
        brier=((y - p) ** 2).mean(),
        logloss=-np.mean(y * np.log(s) + (1 - y) * np.log1p(-s)),
        clip_test=clip_rate(p),
        boundary=np.mean((p == 0) | (p == 1)),
        distinct=len(np.unique(p)),
    )
    tables = []
    for scheme in ("width", "quantile"):
        result["ece_" + scheme], table = reliability(y, p, scheme)
        tables.append(table)
    return result, tables


def murphy(y, p, grid=GRID):
    ix = np.argsort(p)
    k = np.searchsorted(p[ix], grid, side="right")
    fn = np.r_[0, np.cumsum(y[ix])][k]
    fp = len(y) - y.sum() - (k - fn)
    return (grid * fp + (1 - grid) * fn) / len(y)


def local_loss(y, p, t, half_width=0.01):
    """Exact 2 integral of elementary loss over [t-.01, t+.01] truncated to [0,1]."""
    l, h = max(0.0, t - half_width), min(1.0, t + half_width)
    u = np.clip(p, l, h)
    return np.mean((1 - y) * (u * u - l * l) + y * ((1 - u) ** 2 - (1 - h) ** 2))
