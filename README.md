# When Does Better Probability Calibration Lead to Better Decisions?

Individual Advanced Machine Learning project · DSBA · Ziyue WANG

This study compares three ways of using a labelled post-hoc sample. One can fit a logistic recalibration, learn a monotone curve, or directly tune a decision threshold. A frozen score and the same labels are used for each comparison. The fourth option is to keep the raw probabilities. Both the fixed-cost and review-cost experiments are evaluated on a separate test split.

## Where to start

Open [review.ipynb](review.ipynb), which has saved outputs and renders directly on GitHub. The figures are in [results/figures/](results/figures/) and the aggregated tables in [results/](results/). [RESULTS.md](RESULTS.md) explains every table, unit and rule name.

To change the decision setting in section 4 or 6, open the notebook in a Jupyter-compatible editor with the project environment selected. Install `ipykernel` if needed. All cells run from the committed tables except the "Independent check from case-level actions" cell in section 4, which needs the score cache. Skip that cell or complete a full run first.

## Reproduce the study

Use Python 3.12. The reference run used CPython 3.12.13 on Apple silicon, four workers and the exact versions in `requirements-lock.txt`. A macOS installation of XGBoost needs the OpenMP runtime (`brew install libomp` if absent). For a clean installation, run the following from the project root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python run.py
```

With uv, the corresponding setup is `uv venv --python 3.12 .venv` followed by `uv pip install -r requirements-lock.txt`. The shorter `requirements.txt` lists direct dependencies. For Windows use the environment's Python executable in `.venv/Scripts/`. Some numerical differences across CPUs, solvers and library builds are possible.

| Command | Purpose |
| --- | --- |
| `python run.py` | Test, simulate, acquire and verify data, refit all 80 models, evaluate, reconcile costs and render all charts |
| `python run.py --from-scores` | Skip data retrieval and training. Requires all 20 frozen score archives from this protocol, which a full run creates under `data/scores/` |
| `python run.py --figures-only` | Recreate the figures from the saved statistical tables |
| `python -m unittest discover -s tests -v` | Run fast deterministic tests without raw data |
| `python -m calibration.train --reuse` | Continue an interrupted training run without overwriting complete score files |
| `python -m calibration.audit` | Recompute all reported policy costs from bit-packed test actions and run two sensitivity checks. Also needs `data/scores/` |

Full runs regenerate derived data and outputs. Preserve a copy before making changes. Never reuse frozen scores after changing data, features, training settings or split logic. Assertions are part of the validation. Run Python without `-O`.

## Data and provenance

The loader reads two archives under `data/raw/`. On a fresh checkout it downloads missing files from the links below and verifies SHA-256 before parsing. Manually downloaded files may also be placed there under the listed names. The file names, URLs, members and checksums are in `calibration/data.py`.

| File | Origin and target | Raw records | Positive |
| --- | --- | ---: | ---: |
| [default.zip](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip) | [I. Yeh, UCI, Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), CC BY 4.0, next-month default | 30,000 | 6,636 |
| [creditcard.zip](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.zip) | [ULB Machine Learning Group, Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), [TensorFlow tutorial mirror](https://www.tensorflow.org/guide/data), Class = 1 | 284,807 | 492 |

This repository contains no original archives or case-level records. Raw inputs and score caches stay in `data/`, which Git ignores. The original amount is used as a cost in its recorded units. All fees are hypothetical.

## Protocol

1. Hash complete predictor vectors after removing the identifier and target. Keep equal feature vectors together across train, pool and test, including 21 Default groups with differing labels. The 56 repeat predictors in Default and 1,081 in Fraud stay in the data. Assign repeated groups first and fill exact per-label quotas with singletons. Validate group disjointness and stratification within a row.
2. For seeds 0 through 9, use train / post-hoc / test sizes of 15,000 / 7,500 / 7,500 and 142,403 / 71,201 / 71,203. Shuffle class indices once and take stratified nested prefixes of 500, 2,000, 5,000 (111, 442, 1,106 defaults) or 5,000, 20,000, 60,000 (9, 35, 104 frauds). Unused pool rows stay unused.
3. Fit preprocessing on the training set only. No missing values were found. Default uses one-hot sex, education and marriage with separate observed codes. Other variables are standardized. Fraud uses standardized Time, V1–V28 and log(1 + Amount). There is no class reweighting, resampling, hyperparameter search or test-based choice of cutoff.
4. Fit LR (L2, C=1), Gaussian NB, a 100-tree random forest (minimum leaf 3) and histogram XGBoost (200 rounds, depth 4, learning rate 0.06). All share the same rows. Only the pool and test receive prediction scores.
5. For each frozen model and label budget, independently fit Platt, isotonic and all tuned decision rules on the exact same prefix. Platt fits a free slope and intercept by minimizing mean Bernoulli log loss on clipped log odds. Separation or failed convergence triggers a flagged slope penalty of 0.5 × 10⁻⁶ × a². Unpenalized-only summaries accompany the main analysis. Nonpositive slopes would be flagged and omitted only from log-slope plots. PAV merges exact score ties with their multiplicity and interpolates between its original probability knots.
6. Apply each locked rule to the same test set. Subtract costs within seed and report mean and sample SD over seeds. Positive saving always favours the candidate. A row can recur in other splits. The SD quantifies variation under this exercise. There are no independent-sample significance tests.

## Files and results

- `calibration/config.py` fixes seeds, post-hoc sizes, ratios and fees. The remaining modules separate data, training, calibration and loss rules, probability metrics, real-data evaluation, simulation, summaries, audits and plotting.
- `tests/test_protocol.py` checks the two hand examples, strict decisions at ties, exhaustive tuning, PAV optimality, odds equivalence, the oracle and flip reconciliation.
- `results/*.csv` and `results/*.csv.gz` hold the per-split tables. `results/summary/` contains means, sample SDs, fit flags and hypothesis tables. See [RESULTS.md](RESULTS.md) for units, group keys and diagnostic conventions.
- `results/figures/diagnostics.pdf` contains 24 model-by-budget panels. `budgets.pdf` compares probability metrics. `h3.pdf` covers both datasets and all five cost ratios. The other three PDFs are the report panels.

## AI use

Claude and ChatGPT assisted with research design and mathematical review. ChatGPT generated and debugged the implementation, ran the experiments, analysed outputs, created figures and drafted and edited the report. The three roles are declared at the top of the paper. These files do not attest to an independent human review.

## Further reading

- [Niculescu-Mizil and Caruana (2005)](https://icml.cc/Conferences/2005/proceedings/papers/079_GoodProbabilities_NiculescuMizilCaruana.pdf) on classifier probability distortions.
- [Fawcett and Niculescu-Mizil (2007)](https://doi.org/10.1007/s10994-007-5011-0) on the PAV and ROC convex hull equivalence.
- [Ehm, Gneiting, Jordan and Krüger (2016)](https://doi.org/10.1111/rssb.12154) on elementary scores and forecast rankings.
