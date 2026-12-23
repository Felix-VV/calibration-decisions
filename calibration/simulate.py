"""Known-risk simulation. Only development outcomes are sampled."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .config import FEES, FN, OUT, SEEDS, SIZES
from .evaluate import (
    FIXED_PAIRS,
    REVIEW_PAIRS,
    fit_rules,
    fixed_rules,
    review_rules,
    validate_odds,
)
from .rules import audit_flips, fixed, review

CASES = {
    "scale": lambda q: q / 2.5,
    "soft": lambda q: expit(0.5 * logit(q)),
    "sharp": lambda q: expit(2 * logit(q)),
}


def run(seeds=SEEDS, nt=50000):
    records, flips = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        q = expit(rng.normal(-2, 1.3, 5000))
        y = rng.binomial(1, q)
        qt = expit(rng.normal(-2, 1.3, nt))
        # An independent stream preserves the scalar teaching example exactly.
        cash = np.random.default_rng([seed, 929]).lognormal(np.log(40), 1.0, 5000 + nt)
        cash = np.round(cash, 2)
        at = cash[5000:]
        for case, transform in CASES.items():
            raw, p = transform(q), transform(qt)
            for n in SIZES["default"]:
                pl, iso, cuts, fees = fit_rules(raw[:n], y[:n], cash[:n])
                pp, pi = pl(p), iso(p)
                for scenario in ("fixed", "review"):
                    const = scenario == "fixed"
                    for cost in FN if const else FEES:
                        key = dict(
                            seed=seed,
                            distortion=case,
                            n=n,
                            post_pos=y[:n].sum(),
                            scenario=scenario,
                            cost=cost,
                            slope=pl.a,
                            intercept=pl.b,
                            status=pl.status,
                        )
                        if const:
                            rules = fixed_rules(p, pp, pi, cost, cuts[cost])
                            oracle = np.minimum(1 - qt, cost * qt)
                            rules["Oracle"] = (qt > 1 / (1 + cost), 1 / (1 + cost), "True")
                        else:
                            validate_odds(p, at, cost, pl.b)
                            rules = review_rules(p, pp, pi, at, cost, fees[cost])
                            oracle = np.minimum(cost, qt * at)
                            rules["Oracle"] = (qt * at > cost, cost, "True")
                        losses = {}
                        for label, (act, threshold, method) in rules.items():
                            loss = fixed(qt, act, cost) if const else review(qt, act, at, cost)
                            losses[label] = loss
                            regret = (loss - oracle).mean()
                            assert regret >= -1e-12
                            if label == "Oracle":
                                np.testing.assert_allclose(loss, oracle, atol=1e-12)
                            records.append(
                                dict(
                                    **key,
                                    rule=label,
                                    method=method,
                                    cut=threshold,
                                    expected_cost=loss.mean(),
                                    regret=regret,
                                )
                            )
                        for base, cand in FIXED_PAIRS if const else REVIEW_PAIRS:
                            effects = audit_flips(
                                rules[base][0],
                                rules[cand][0],
                                losses[base],
                                losses[cand],
                                None if const else at,
                            )
                            flips.append(dict(**key, baseline=base, candidate=cand, **effects))
    return pd.DataFrame(records), pd.DataFrame(flips)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    records, contrasts = run()
    records.to_csv(OUT / "simulation.csv", index=False)
    contrasts.to_csv(OUT / "simulation_contrasts.csv", index=False)
    print("Exp 0: mean regret per 1,000, FP = 1, FN = 9")
    sub = records.query("scenario == 'fixed' and cost == 9")
    print(
        (sub.pivot_table(index=["distortion", "n"], columns="rule", values="regret") * 1000).round(
            3
        )
    )
