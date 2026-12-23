# Reading the outputs

The primary key for a real-data fit is dataset, model, seed and n. The post-hoc positive count is post_pos. A cost row further identifies scenario, cost and rule. Use method to join the probability metrics. Raw predictions recur across budgets by design. They are counted once for baseline comparisons.

| Table under results/ | Meaning |
| --- | --- |
| splits.csv | Training, post-hoc pool, selected subset and test counts for all 60 split-budget pairs |
| fits.csv | 240 logistic slopes, intercepts, flags, clipping and isotonic boundary frequencies |
| probabilities.csv | 720 held-out records, including raw probabilities repeated at each budget |
| costs.csv | 4,800 fixed + 2,160 review records. mean_cost is per case. actions, fp and fn are totals |
| contrasts.csv | 10,800 baseline–candidate pairings. saving = net / n_test. gross_saved and gross_lost are positive totals |
| score_cost_changes.csv | Raw-to-calibrated changes for 2,400 fixed-cost comparisons |
| bins.csv.gz | Both 15-bin schemes. Counts, positives, boundaries, expected and observed frequencies. Empty bins have no rate |
| murphy.csv.gz | Mean elementary loss at every plotted threshold, including all five fixed decision points |
| h1_by_seed.csv, h2_points.csv | Underlying split correlations and individual log-slope comparisons |
| simulation.csv, simulation_contrasts.csv | Exact conditional expected losses on generated risks and paired flip accounting |
| amount_bands.csv, odds_sensitivity.csv | Post-analysis checks on calibration by amount and on clipping in the odds comparison |

## Scores and ties

ROC AUC gives a tie half weight. Brier uses unmodified predictions. Natural-log loss, Platt logits and the primary D+ odds use the interval [10⁻¹⁰, 1 − 10⁻¹⁰]. This can merge distinct scores even when a fitted slope is positive. Both 15-bin ECEs use the sample-weighted absolute gap. A prediction on a shared edge goes right, including tied quantiles. The final bin includes one. Reliability plots aggregate counts by bin index over splits. ECE is calculated separately within each split.

In Exp 4a, cost k means a false positive costs 1 and a false negative costs k. R1, R2 and R3 compare raw, Platt and isotonic probabilities with 1/(1+k). R4 tunes a cutoff on the raw score. Strict equality means no action. The local loss is twice the exact elementary-loss integral within one percentage point of the theoretical threshold, bounded by [0,1]. It is undefined for the tuned rule because that rule does not supply a probability curve.

In Exp 4b, cost is the fee F per review. Each reviewed transaction costs F. An unreviewed fraud costs the original amount A. A, D and D+ tune their own cut on p, pA and odds(p)(A−F), respectively. D+ requires A>F and a strictly positive cut. B, C-Platt and C-Iso compare raw, Platt and isotonic expected amounts against F. A ignores amount at the decision stage, while the base score uses it. Costs on real transactions use integer cents when tuning to avoid numerical tie breaking.

Tuning sorts distinct score groups and scans cumulative changes in O(n log n). The first minimum favours fewer actions. Thresholds use the midpoint, falling back to the excluded score for adjacent floats. Unrestricted constant policies have cuts +inf or −inf. D+ can take all admissible rows by halving the smallest positive training score. In the literal-odds sensitivity, exact 0 never acts and exact 1 always acts when A>F. Its endpoints are a different policy convention, so interpret it as a numerical sensitivity check.

## Hypotheses

- H1 compares two Spearman correlations within each seed, dataset and cost at 1% and 5%. Each uses 24 paired changes (four models, three budgets, two calibrators). The summary gives log-loss correlation minus Brier correlation and its split SD.
- H2 uses D+ cost minus C-Platt cost against |ln a|. Reported pooled rank correlations are descriptive. Separate model, budget and unpenalized subsets appear in summary/h2.csv. summary/by_budget.csv averages four paired model differences inside each seed. summary/by_fee.csv also averages budgets before computing SD.
- H3 uses R4 cost minus R2 cost within a split. summary/h3.csv gives mean, SD, worst, median and best. Use the paired R4–R3 entries to inspect PAV on new observations.
- saving_without_peak removes the signed contribution of the single largest absolute changed loss per comparison. The denominator remains the original number of test rows. It diagnoses concentration, without changing the primary estimator.

## Reconstruct a single decision

Each data/scores/DATASET-SEED.npz stores training IDs and labels separately from pool and test. In row_id, y, amount and each model vector the first n_pool rows are post-hoc rows in nested order. The remainder is test. Default uses source IDs. Fraud uses zero-based source row positions. The action keys below refer to the identical test order.

```python
import numpy as np
from pathlib import Path
root = Path("data/scores")
with np.load(root / "fraud-0.npz") as scores, np.load(root / "actions-fraud-0.npz") as actions:
    k = int(scores["n_pool"])
    y = scores["y"][k:]
    flags = np.unpackbits(actions["LR_60000_fixed_99_R3"], count=len(y)).astype(bool)
    print(np.where(flags, 1-y, 99*y).mean())
```

## Exp 0

Each seed draws 5,000 latent logits from N(−2, 1.3²), generates Bernoulli outcomes and uses nested random prefixes of 500, 2,000 and 5,000. Another 50,000 independent logits yield test risks. The same risks are distorted by q/2.5, sigmoid(0.5 logit q) or sigmoid(2 logit q). The review extension uses independent lognormal amounts with log mean ln 40 and log SD 1, rounded to cents. The oracle computes the cheaper expected action using q. Scoring uses q directly, so the oracle's regret is exactly zero. The test probabilities never enter calibration or threshold selection.
