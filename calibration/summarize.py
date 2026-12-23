"""Locked contrasts, summaries and descriptive rank associations."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import OUT, SEEDS

KEY = ["dataset", "model", "n", "post_pos"]
BY = KEY + ["scenario", "cost"]
PAIRS = BY + ["baseline", "candidate"]
SUMMARY = OUT / "summary"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def summarize(frame, keys, cols, dest):
    # First form within-seed contrasts. SD is across repetitions (ddof=1).
    g = frame.groupby(keys, sort=True, observed=True)
    stats = g[cols].agg(["mean", "std"])
    stats.columns = ["_".join(v) for v in stats.columns]
    stats.insert(0, "splits", g.size())
    stats.reset_index().to_csv(SUMMARY / (dest + ".csv"), index=False)


def h1(prob, contrasts):
    # Reuse of predictions and seeds makes ordinary correlation p-values invalid.
    key = KEY + ["seed"]
    values = ["logloss", "brier"]
    raw = prob.query("method == 'Raw'")[key + values]
    change = prob.query("method != 'Raw'").merge(raw, on=key, suffixes=("", "_raw"), validate="m:1")
    for v in values:
        change["gain_" + v] = change[v + "_raw"] - change[v]
    change["candidate"] = change.method.map({"Platt": "R2", "Iso": "R3"})
    paired = contrasts.query("baseline == 'R1' and candidate in ['R2','R3']")
    x = paired.merge(
        change[key + ["candidate", "gain_brier", "gain_logloss"]],
        on=key + ["candidate"],
        validate="m:1",
    )
    x.to_csv(OUT / "score_cost_changes.csv", index=False)
    rows = []
    for (name, cost, seed), group in x[x.cost.isin((19, 99))].groupby(["dataset", "cost", "seed"]):
        assert len(group) == 24
        rb = spearmanr(group.gain_brier, group.saving).statistic
        rl = spearmanr(group.gain_logloss, group.saving).statistic
        rows.append(
            dict(
                dataset=name, cost=cost, seed=seed, rho_brier=rb, rho_logloss=rl, difference=rl - rb
            )
        )
    rs = pd.DataFrame(rows)
    rs.to_csv(OUT / "h1_by_seed.csv", index=False)
    summarize(rs, ["dataset", "cost"], ["rho_brier", "rho_logloss", "difference"], "h1")


def h2(contrasts):
    x = contrasts.query("baseline == 'D+' and candidate == 'C-Platt' and slope>0").copy()
    x["distance"] = np.log(x.slope).abs()
    x.to_csv(OUT / "h2_points.csv", index=False)
    rows = []
    for cost, z in x.groupby("cost"):
        for subset, group in [("all", z), ("unpenalized", z[z.status == "ok"])]:
            for m, block in [("all", group), *group.groupby("model")]:
                for n, g in [("all", block), *block.groupby("n")]:
                    if len(g) < 3 or min(g.distance.nunique(), g.saving.nunique()) < 2:
                        rho = np.nan
                    else:
                        rho = spearmanr(g.distance, g.saving).statistic
                    rows.append(
                        dict(
                            fee=cost,
                            subset=subset,
                            model=m,
                            n=n,
                            points=len(g),
                            rho=rho,
                            mean_saving=g.saving.mean(),
                            median_saving=g.saving.median(),
                            mean_without_largest_abs_flip=g.saving_without_peak.mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(SUMMARY / "h2.csv", index=False)


def main():
    SUMMARY.mkdir(exist_ok=True, parents=True)
    prob, cost, contrasts = (read(v) for v in ("probabilities", "costs", "contrasts"))
    fits = read("fits")
    assert len(prob) == 720 and len(fits) == 240
    assert len(cost) == 6960 and len(contrasts) == 10800
    assert cost.groupby(BY + ["rule"]).size().eq(len(SEEDS)).all()
    assert not cost.duplicated(BY + ["rule", "seed"]).any()
    assert contrasts.groupby(PAIRS).size().eq(len(SEEDS)).all()
    assert np.allclose(contrasts.net, contrasts.gross_saved - contrasts.gross_lost)
    assert (contrasts.flips == contrasts.helpful + contrasts.harmful + contrasts.neutral).all()
    check = cost.pivot(index=BY + ["seed"], columns="rule", values="mean_cost")
    for (baseline, candidate), g in contrasts.groupby(["baseline", "candidate"]):
        left = g.set_index(BY + ["seed"]).saving
        paired = (check[baseline] - check[candidate]).reindex(left.index)
        np.testing.assert_allclose(left, paired, atol=1e-12)
    summarize(
        prob,
        KEY + ["method"],
        [
            "auc",
            "brier",
            "logloss",
            "ece_width",
            "ece_quantile",
            "clip_test",
            "boundary",
            "distinct",
        ],
        "probabilities",
    )
    summarize(
        fits, KEY, ["slope", "intercept", "clip_fit", "raw_clip_test", "iso_test_boundary"], "fits"
    )
    fits.groupby(KEY + ["status"]).size().rename("splits").reset_index().to_csv(
        SUMMARY / "fit_status.csv", index=False
    )
    summarize(
        cost,
        BY + ["rule", "method"],
        ["mean_cost", "actions", "fp", "fn", "missed_amount", "local_loss"],
        "costs",
    )
    summarize(
        contrasts,
        PAIRS,
        [
            "saving",
            "flips",
            "flip_rate",
            "helpful",
            "harmful",
            "neutral",
            "to_action",
            "to_pass",
            "gross_saved",
            "gross_lost",
            "disputed_amount",
            "saving_without_peak",
        ],
        "contrasts",
    )
    sensitive = contrasts.query("candidate in ['C-Platt','R2'] and status == 'ok'")
    summarize(sensitive, PAIRS, ["saving"], "unpenalized_only")
    groups = contrasts.query("baseline=='R4' and candidate=='R2'").groupby(BY)
    groups.saving.agg(["mean", "std", "min", "median", "max"]).reset_index().to_csv(
        SUMMARY / "h3.csv", index=False
    )
    h1(prob, contrasts)
    h2(contrasts)
    simkey = ["distortion", "n", "scenario", "cost"]
    summarize(
        read("simulation"),
        simkey + ["rule"],
        ["slope", "post_pos", "expected_cost", "regret"],
        "simulation",
    )
    summarize(
        read("simulation_contrasts"),
        simkey + ["baseline", "candidate"],
        ["saving", "flips", "helpful", "harmful"],
        "simulation_contrasts",
    )
    print("All paired costs reconciled.", len(cost), "test costs,", len(contrasts), "contrasts.")
    print("Fit flags:", fits.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
