"""Fixed protocol. No setting is selected on test data."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "scores"
OUT = ROOT / "results"
SEEDS = range(10)
SIZES = {"default": (500, 2000, 5000), "fraud": (5000, 20000, 60000)}
MODELS = ("LR", "GNB", "RF", "XGB")
METHODS = ("Raw", "Platt", "Iso")
FN = (1, 4, 9, 19, 99)
FEES = (2, 5, 10)
EPS = 1e-10
