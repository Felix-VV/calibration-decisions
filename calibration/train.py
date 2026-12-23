"""Freeze a scorer once per dataset and split. Only held-out rows are scored."""

import argparse
import time
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .config import CACHE, MODELS, SEEDS, SIZES
from .data import load, prefixes, split


def estimators(seed, jobs):
    return {
        "LR": LogisticRegression(C=1.0, solver="lbfgs", max_iter=1500, tol=1e-7),
        "GNB": GaussianNB(var_smoothing=1e-9),
        "RF": RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=seed,
            n_jobs=jobs,
        ),
        "XGB": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.06,
            tree_method="hist",
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=jobs,
        ),
    }


def train(name, jobs=4, reuse=False, seeds=SEEDS):
    frame, y, ids, amount, groups = load(name)
    CACHE.mkdir(parents=True, exist_ok=True)
    categorical = ["SEX", "EDUCATION", "MARRIAGE"] if name == "default" else []
    numeric = [col for col in frame if col not in categorical]
    for seed in seeds:
        file = CACHE / f"{name}-{seed}.npz"
        if reuse and file.exists():
            continue
        tic = time.perf_counter()
        tr, pool, test = split(y, groups, seed)
        pool = pool[prefixes(y[pool], SIZES[name], seed)]
        ev = np.r_[pool, test]
        prep = ColumnTransformer(
            [
                ("num", StandardScaler(), numeric),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ]
        )
        xtrain = prep.fit_transform(frame.iloc[tr])
        xeval = prep.transform(frame.iloc[ev])
        # Training membership is archived separately. No in-sample scores enter evaluation.
        record = dict(
            train_id=ids[tr],
            train_y=y[tr],
            row_id=ids[ev],
            y=y[ev],
            amount=amount[ev],
            n_pool=len(pool),
            seed=seed,
            dataset=name,
        )
        with warnings.catch_warnings(), threadpool_limits(limits=1, user_api="blas"):
            warnings.simplefilter("error", ConvergenceWarning)
            for label, model in estimators(seed, jobs).items():
                model.fit(xtrain, y[tr])
                assert model.classes_.tolist() == [0, 1]
                # One reduction order at inference avoids threading noise in RF ties.
                if label == "RF":
                    model.n_jobs = 1
                p = model.predict_proba(xeval)[:, 1].astype(float)
                assert np.all((0 <= p) & (p <= 1))
                record[label] = p
                print(f"{name} seed={seed} {label} {time.perf_counter() - tic:.1f}s", flush=True)
        assert set(MODELS).issubset(record)
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **record)
        tmp.replace(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="Reuse complete frozen scores")
    parser.add_argument("--datasets", nargs="+", choices=list(SIZES), default=list(SIZES))
    args = parser.parse_args()
    for dataset in args.datasets:
        train(dataset, args.jobs, args.reuse)
