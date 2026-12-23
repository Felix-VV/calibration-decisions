"""Recompute every archived decision from the stored actions, plus sensitivity checks."""

import numpy as np
import pandas as pd

from .config import CACHE, FEES, MODELS, OUT, SIZES
from .rules import Platt, fit_iso, fixed, review, tune
from .summarize import read, summarize


def literal_odds(s, a, fee, y, p, at):
    """Diagnostic only. Exact p=1 is always selected and p=0 never selected.

    For finite positive odds use the same midpoint rule as the primary experiment.
    A cutoff above all finite fitted scores is represented by max(finite).
    """
    ok = (a > fee) & (s > 0) & (s < 1)
    if not ok.any():
        return (at > fee) & (p == 1)
    score = s[ok] / (1 - s[ok]) * (a[ok] - fee)
    delta = fee * 100 - y[ok] * np.rint(a[ok] * 100).astype(np.int64)
    t = tune(score, delta, np.ones(len(score), dtype=bool))
    if np.isinf(t):
        t = score.max()
    act = (at > fee) & (p == 1)
    valid = (at > fee) & (p > 0) & (p < 1)
    u = p[valid]
    act[valid] = u / (1 - u) * (at[valid] - fee) > t
    return act


def main():
    costs = read("costs")
    fits = read("fits").set_index(["dataset", "seed", "model", "n"])
    rows, sensitivity = [], []
    total = 0
    for (name, seed), run in costs.groupby(["dataset", "seed"]):
        with np.load(CACHE / f"{name}-{seed}.npz") as f:
            rec = dict(f)
        k = int(rec["n_pool"])
        y, amount = rec["y"], rec["amount"]
        yt, at = y[k:], amount[k:]
        with np.load(CACHE / f"actions-{name}-{seed}.npz") as archive:
            for r in run.itertuples():
                key = f"{r.model}_{r.n}_{r.scenario}_{r.cost}_{r.rule}"
                d = np.unpackbits(archive[key], count=len(yt)).astype(bool)
                assert d.sum() == r.actions
                realized = (
                    fixed(yt, d, r.cost) if r.scenario == "fixed" else review(yt, d, at, r.cost)
                )
                assert abs(realized.mean() - r.mean_cost) < 1e-12
                total += 1
        if name != "fraud":
            continue
        band = np.digitize(at, [10, 50, 200])
        for model in MODELS:
            for n in SIZES[name]:
                fit = fits.loc[name, seed, model, n]
                s, p = rec[model][:n], rec[model][k:]
                pp = Platt(fit.slope, fit.intercept, fit.status)(p)
                pi = fit_iso(s, y[:n])(p)
                for j, label in enumerate(["[0,10)", "[10,50)", "[50,200)", "[200,infinity)"]):
                    select = band == j
                    for method, u in [("Raw", p), ("Platt", pp), ("Iso", pi)]:
                        rows.append(
                            dict(
                                seed=seed,
                                model=model,
                                n=n,
                                method=method,
                                band=label,
                                count=select.sum(),
                                positives=yt[select].sum(),
                                observed=yt[select].mean(),
                                predicted=u[select].mean(),
                                residual=(u[select] - yt[select]).mean(),
                            )
                        )
                for fee in FEES:
                    d = literal_odds(s, amount[:n], fee, y[:n], p, at)
                    value = review(yt, d, at, fee).mean()
                    main_cost = run.loc[
                        (run.model == model)
                        & (run.n == n)
                        & (run.rule == "D+")
                        & (run.cost == fee),
                        "mean_cost",
                    ].item()
                    c = review(yt, pp * at > fee, at, fee).mean()
                    sensitivity.append(
                        dict(
                            model=model,
                            n=n,
                            seed=seed,
                            fee=fee,
                            literal_cost=value,
                            clipped_cost=main_cost,
                            literal_minus_platt=value - c,
                            clipped_minus_platt=main_cost - c,
                        )
                    )
    assert total == 6960
    by_amount = pd.DataFrame(rows)
    by_amount.to_csv(OUT / "amount_bands.csv", index=False)
    summarize(
        by_amount,
        ["model", "n", "method", "band"],
        ["count", "positives", "observed", "predicted", "residual"],
        "amount_bands",
    )
    alt = pd.DataFrame(sensitivity)
    alt.to_csv(OUT / "odds_sensitivity.csv", index=False)
    summarize(
        alt,
        ["model", "n", "fee"],
        ["literal_cost", "clipped_cost", "literal_minus_platt", "clipped_minus_platt"],
        "odds_sensitivity",
    )
    pooled = (
        read("h2_points")
        .groupby(["cost", "post_pos", "seed"], as_index=False)[["saving", "saving_without_peak"]]
        .mean()
    )
    summarize(pooled, ["cost", "post_pos"], ["saving", "saving_without_peak"], "by_budget")
    summarize(
        pooled.groupby(["cost", "seed"], as_index=False)[["saving", "saving_without_peak"]].mean(),
        ["cost"],
        ["saving", "saving_without_peak"],
        "by_fee",
    )
    print("Reconciled", total, "held-out cost rows with archived actions.")


if __name__ == "__main__":
    main()
