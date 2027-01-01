"""Paths, datasets and JSON input/output."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
DOMAINS = ("face", "music")
DATASETS = ("REA", "SIM")
LABELS = ("valence", "arousal")
BASES = ("ce", "mcdropout", "ensemble", "cpml")
SEEDS = (42, 43, 44, 45, 46)
NUM_CLASSES = 5
SPLITS = ("train", "val", "test")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=indent,
                  separators=None if indent else (",", ":"))


class Data:
    """One label of one dataset as arrays, in the sample order of the JSON file.

    stimulus, rater  integer indices
    y, y2            first and second label (0-4); y2 is NaN where there is no second label
    gt               true label distributions, shape (samples, 5); None for REA
    folds            {fold: {split: sample indices}}
    """

    def __init__(self, domain, dataset, label):
        folder = DATA_DIR / domain
        raw = read_json(folder / f"{dataset}.json")
        samples = list(raw["samples"].values())
        self.domain = domain
        self.stimulus_ids = list(raw["meta"]["stimuli"])
        self.rater_ids = list(raw["meta"]["raters"])
        stim = {s: i for i, s in enumerate(self.stimulus_ids)}
        rater = {r: i for i, r in enumerate(self.rater_ids)}
        self.stimulus = np.array([stim[s["stimulus"]] for s in samples])
        self.rater = np.array([rater[s["rater"]] for s in samples])
        self.y = np.array([s[label] for s in samples])
        self.y2 = np.array([s[f"{label}2"] for s in samples], dtype=float)
        self.gt = np.array([s[f"true_dist_{label}"] for s in samples]) if dataset == "SIM" else None
        folds = read_json(folder / "splits.json")["folds"]
        self.folds = {fold: {part: np.flatnonzero(np.isin(self.stimulus, [stim[s] for s in ids]))
                             for part, ids in split.items()}
                      for fold, split in folds.items()}

    def features(self):
        features = read_json(DATA_DIR / self.domain / "features.json")["features"]
        return np.array([features[s] for s in self.stimulus_ids], dtype=np.float32)


@lru_cache(maxsize=4)
def load_data(domain, dataset, label):
    return Data(domain, dataset, label)


def has_data(domain):
    return (DATA_DIR / domain / "REA.json").exists()


def datasets_of(domain):
    """IEMOCAP (speech) has real labels only."""
    return ("REA",) if domain == "speech" else DATASETS


def result_name(method, seed):
    return f"{method}_s{seed}"


def result_path(domain, dataset, label, name):
    return OUTPUT_DIR / "results" / domain / dataset / label / f"{name}.json"


def load_result(domain, dataset, label, name):
    path = result_path(domain, dataset, label, name)
    if not path.exists():
        raise SystemExit(f"{path.relative_to(ROOT)} does not exist; run train.py first")
    return read_json(path)


def add_selection(parser):
    parser.add_argument("--domain", nargs="+", choices=DOMAINS + ("speech",), default=list(DOMAINS))
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--label", nargs="+", choices=LABELS, default=list(LABELS))
