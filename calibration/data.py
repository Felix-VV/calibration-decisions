"""Fetch the two original archives, check identity and stratify feature groups."""

from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .config import DATA, SIZES

SOURCES = {
    "default": (
        "default.zip",
        "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
    ),
    "fraud": (
        "creditcard.zip",
        "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.zip",
        "afc4d82cd3fe3c984e68987fd4c03617b9293448b393c32a6c3b76f59ae7f3f3",
    ),
}


def archive(name):
    DATA.mkdir(parents=True, exist_ok=True)
    file, url, expected = SOURCES[name]
    path = DATA / file
    if not path.exists():
        with urlopen(url, timeout=180) as src:
            content = src.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"{url} has changed. Check the source before updating its hash.")
        path.write_bytes(content)
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Bad SHA256 for {path.name}. Check source and download again.")
    return path


def load(name):
    path = archive(name)
    if name == "default":
        with ZipFile(path) as z:
            frame = pd.read_excel(
                BytesIO(z.read("default of credit card clients.xls")), header=1, engine="xlrd"
            )
        ids = frame.pop("ID").to_numpy()
        y = frame.pop("default payment next month").to_numpy()
        amount = np.zeros(len(y))
        assert frame.shape == (30000, 23) and y.sum() == 6636
    else:
        frame = pd.read_csv(path, float_precision="round_trip")
        ids = np.arange(len(frame))
        y = frame.pop("Class").to_numpy()
        amount = frame["Amount"].to_numpy(copy=True)
        assert frame.shape == (284807, 30) and y.sum() == 492
        assert amount.min() >= 0 and frame.Time.min() == 0
    assert np.isin(y, [0, 1]).all() and len(np.unique(ids)) == len(y)
    assert np.isfinite(frame.to_numpy()).all()
    # Group on all observed predictors only. Different outcomes may share an x.
    groups = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    assert pd.Series(groups).duplicated().sum() == frame.duplicated().sum()
    print(
        name,
        "rows",
        len(y),
        "positives",
        y.sum(),
        "repeated feature vectors",
        frame.duplicated().sum(),
        "identical (X,y) repeats",
        frame.assign(y=y).duplicated().sum(),
        flush=True,
    )
    if name == "fraud":
        frame["Amount"] = np.log1p(amount)
    return frame, y.astype(int), ids, amount, groups


def split(y, groups, seed):
    """Allocate repeated groups first, fill exact per-label quotas with singletons."""
    rng = np.random.default_rng(seed)
    n = len(y)
    per_part = np.array([n // 2, n // 4, n - n // 2 - n // 4])
    pos = np.rint(per_part * y.mean()).astype(int)
    pos[-1] += y.sum() - pos.sum()
    remaining = np.column_stack((per_part - pos, pos))
    assignment = np.full(n, -1, dtype=np.int8)
    repeated = pd.Series(groups).duplicated(keep=False).to_numpy()
    reps = np.flatnonzero(repeated)
    if reps.size:
        rows = reps[np.argsort(groups[reps], kind="stable")]
        blocks = np.split(rows, np.flatnonzero(np.diff(groups[rows])) + 1)
        for i in rng.permutation(len(blocks)):
            block = blocks[i]
            counts = np.bincount(y[block], minlength=2)
            weights = np.all(remaining >= counts, axis=1) * per_part
            if not np.any(weights):
                raise ValueError("Group too large for stratified split")
            part = rng.choice(3, p=weights / weights.sum())
            assignment[block] = part
            remaining[part] -= counts
    for label in (0, 1):
        rows = rng.permutation(np.flatnonzero(~repeated & (y == label)))
        assignment[rows] = np.repeat(np.arange(3), remaining[:, label])
    parts = [np.flatnonzero(assignment == j) for j in range(3)]
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(n))
    assert all(abs(y[ix].sum() - len(ix) * y.mean()) <= 1 for ix in parts)
    assert sum(len(np.unique(groups[ix])) for ix in parts) == len(np.unique(groups))
    return parts


def prefixes(y, sizes, seed):
    """Return one permutation of the pool. Its three prefixes are stratified."""
    rng = np.random.default_rng([seed, 7301])
    by_class = [rng.permutation(np.flatnonzero(y == label)) for label in (0, 1)]
    offset = np.zeros(2, dtype=int)
    out = []
    for n in (*sizes, len(y)):
        k = round(n * y.mean())
        end = np.array([n - k, k])
        chunk = np.concatenate([ix[l:r] for ix, l, r in zip(by_class, offset, end)])
        out.extend(rng.permutation(chunk))
        offset = end
    out = np.asarray(out)
    assert np.array_equal(np.sort(out), np.arange(len(y)))
    assert all(abs(y[out[:n]].sum() - n * y.mean()) <= 0.5 for n in sizes)
    assert all(set(out[:a]) < set(out[:b]) for a, b in zip(sizes, sizes[1:]))
    return out


if __name__ == "__main__":
    for key in SIZES:
        load(key)
