"""Run Exp 1–4 on immutable scores. Tune on the post-hoc prefix only."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .config import CACHE, FEES, FN, MODELS, OUT, SEEDS, SIZES
from .metrics import GRID, local_loss, metrics, murphy
from .rules import (
    Platt,
    audit_flips,
    clip_rate,
    fit_iso,
    fit_platt,
    fixed,
    odds_score,
    review,
    tune,
)

FIXED_PAIRS = (("R1", "R2"), ("R1", "R3"), ("R1", "R4"), ("R4", "R2"), ("R4", "R3"), ("R3", "R2"))
REVIEW_PAIRS = (
    ("A", "B"),
    ("A", "D"),
    ("B", "C-Platt"),
    ("B", "C-Iso"),
    ("B", "D"),
    ("D", "D+"),
    ("D", "C-Platt"),
    ("D", "C-Iso"),
    ("D+", "C-Platt"),
    ("D+", "C-Iso"),
)


def fit_rules(s, y, amount=None):
    """All label-dependent choices are made here, before test evaluation."""
    platt = fit_platt(s, y)
    iso = fit_iso(s, y)
    fitted = iso(s)
    cuts = {}
    for fn in FN:
        tau = tune(s, 1 - (1 + fn) * y)
        cost = fixed(y, s > tau, fn).sum()
        pav = fixed(y, fitted > 1 / (1 + fn), fn).sum()
        assert cost == pav, (fn, cost, pav)
        cuts[fn] = tau
    review_cuts = {}
    if amount is not None:
        for fee in FEES:
            # Work in cents on real transactions so ties compare exactly.
            cents = np.rint(amount * 100).astype(np.int64)
            assert np.allclose(amount, cents / 100, atol=1e-8, rtol=0)
            delta = fee * 100 - y * cents
            review_cuts[fee] = {
                "A": tune(s, delta),
                "D": tune(s * amount, delta),
                "D+": tune(odds_score(s, amount, fee), delta, amount > fee),
            }
    return platt, iso, cuts, review_cuts


def fixed_rules(p, pp, pi, fn, tau):
    t = 1 / (1 + fn)
    return {
        "R1": (p > t, t, "Raw"),
        "R2": (pp > t, t, "Platt"),
        "R3": (pi > t, t, "Iso"),
        "R4": (p > tau, tau, "Raw"),
    }


def review_rules(p, pp, pi, a, fee, cuts):
    z = odds_score(p, a, fee)
    assert cuts["D+"] > 0
    return {
        "A": (p > cuts["A"], cuts["A"], "Raw"),
        "B": (p * a > fee, fee, "Raw"),
        "C-Platt": (pp * a > fee, fee, "Platt"),
        "C-Iso": (pi * a > fee, fee, "Iso"),
        "D": (p * a > cuts["D"], cuts["D"], "Raw"),
        "D+": ((a > fee) & (z > cuts["D+"]), cuts["D+"], "Raw"),
    }


def validate_odds(p, amount, fee, b):
    match = (amount > fee) & (odds_score(p, amount, fee) > fee * np.exp(-b))
    direct = Platt(1.0, b, "check")(p) * amount > fee
    np.testing.assert_array_equal(match, direct)


def compare(tables, key, actions, y, amount, probabilities, packed):
    fixed_case = key["scenario"] == "fixed"
    cost = key["cost"]
    losses = {}
    for rule, (d, tau, method) in actions.items():
        loss = fixed(y, d, cost) if fixed_case else review(y, d, amount, cost)
        losses[rule] = loss
        item = dict(
            **key,
            rule=rule,
            method=method,
            cut=tau,
            mean_cost=loss.mean(),
            actions=d.sum(),
            fp=(d & (y == 0)).sum(),
            fn=(~d & (y == 1)).sum(),
            missed_amount=np.nan if fixed_case else (amount[~d] * y[~d]).sum(),
            local_loss=local_loss(y, probabilities[method], 1 / (1 + cost))
            if fixed_case and rule != "R4"
            else np.nan,
        )
        tables["costs"].append(item)
        packed[f"{key['model']}_{key['n']}_{key['scenario']}_{cost}_{rule}"] = np.packbits(d)
    for base, cand in FIXED_PAIRS if fixed_case else REVIEW_PAIRS:
        effects = audit_flips(
            actions[base][0],
            actions[cand][0],
            losses[base],
            losses[cand],
            None if fixed_case else amount,
        )
        tables["contrasts"].append(dict(**key, baseline=base, candidate=cand, **effects))


def evaluate_split(name, seed, tables):
    with np.load(CACHE / f"{name}-{seed}.npz") as f:
        record = dict(f)
    split = int(record["n_pool"])
    y, amount = record["y"], record["amount"]
    yt, at = y[split:], amount[split:]
    assert record["seed"] == seed and record["dataset"] == name
    assert len(np.unique(np.r_[record["row_id"], record["train_id"]])) == len(y) + len(
        record["train_y"]
    )
    common = dict(dataset=name, seed=seed, n_test=len(yt), test_pos=yt.sum())
    for n in SIZES[name]:
        tables["splits"].append(
            dict(
                **common,
                n_train=len(record["train_y"]),
                train_pos=record["train_y"].sum(),
                n_pool=split,
                pool_pos=y[:split].sum(),
                n=n,
                post_pos=y[:n].sum(),
            )
        )
    packed = dict(n_test=len(yt))
    for label in MODELS:
        score = record[label]
        pt = score[split:]
        for n in SIZES[name]:
            s, v = score[:n], y[:n]
            pl, iso, cuts, fees = fit_rules(s, v, amount[:n] if name == "fraud" else None)
            pp, pi = pl(pt), iso(pt)
            prob = {"Raw": pt, "Platt": pp, "Iso": pi}
            key = dict(
                **common,
                model=label,
                n=n,
                post_pos=v.sum(),
                slope=pl.a,
                intercept=pl.b,
                status=pl.status,
                clip_fit=clip_rate(s),
            )
            tables["fits"].append(
                dict(
                    **key,
                    iso_fit_boundary=np.mean(np.isin(iso(s), [0, 1])),
                    iso_test_boundary=np.mean(np.isin(pi, [0, 1])),
                    raw_clip_test=clip_rate(pt),
                )
            )
            for method, p in prob.items():
                values, bins = metrics(yt, p)
                meta = dict(dataset=name, seed=seed, model=label, n=n, method=method)
                tables["probabilities"].append(dict(**key, method=method, **values))
                for group in bins:
                    tables["bins"].append(pd.DataFrame({**meta, **group}))
                tables["murphy"].append(
                    pd.DataFrame({**meta, "threshold": GRID, "loss": murphy(yt, p)})
                )
                if method == "Raw":
                    raw_auc, raw_distinct = values["auc"], values["distinct"]
                if method == "Platt" and pl.a > 0:
                    order = np.argsort(pt)
                    assert np.all(np.diff(pp[order]) >= 0)
                    if values["distinct"] == raw_distinct:
                        assert abs(raw_auc - values["auc"]) < 1e-12
            for fn, tau in cuts.items():
                actions = fixed_rules(pt, pp, pi, fn, tau)
                compare(
                    tables, dict(**key, scenario="fixed", cost=fn), actions, yt, at, prob, packed
                )
            for fee, thresholds in fees.items():
                validate_odds(pt, at, fee, pl.b)
                actions = review_rules(pt, pp, pi, at, fee, thresholds)
                compare(
                    tables, dict(**key, scenario="review", cost=fee), actions, yt, at, prob, packed
                )
    np.savez_compressed(CACHE / f"actions-{name}-{seed}.npz", **packed)


def main():
    OUT.mkdir(exist_ok=True)
    tables = defaultdict(list)
    for name in SIZES:
        for seed in SEEDS:
            print("Evaluating", name, seed, flush=True)
            evaluate_split(name, seed, tables)
    for name, rows in tables.items():
        if name in ("bins", "murphy"):
            pd.concat(rows, ignore_index=True).to_csv(
                OUT / (name + ".csv.gz"), index=False, compression={"method": "gzip", "mtime": 0}
            )
        else:
            pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
