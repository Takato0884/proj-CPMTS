"""Create the datasets and the 5-fold splits from raw-data/ as JSON.

    python src/create_dataset.py                    # face and music
    python src/create_dataset.py --domain speech    # IEMOCAP (Appendix G)

Output (data/<domain>/):
    REA.json              observed labels
    SIM.json              labels sampled from the true distributions, with those distributions
    splits.json           stimulus ids of train / val / test for each fold
    selected_raters.json  rater subsets for the validation-size analysis (face only, Fig. 6)

Labels are 0-4. A sample id is "<stimulus id>_<rater id>"; a missing second rating is null.
Raters appear only as sequential numbers.
"""
import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import data_io

DIMS = ("valence", "arousal")
NUM_CLASSES = 5
NUM_FOLDS = 5
# Stimuli with fewer second ratings than this have no usable TRR and are never put in a validation set.
MIN_REPEATS = 3
TEMP_RANGE = (0.05, 20.0)
RATER_NUMS = (5, 30, 50, 100, 200)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    data_io.write_json(path, obj)
    print(f"  wrote {path}")


def load_ratings(raw_dir, domain):
    """{dim: {(rater, stimulus): [first, second]}} (second may be absent) and the stimulus files."""
    ratings = {dim: defaultdict(list) for dim in DIMS}
    files = {}
    if domain == "face":
        for dim in DIMS:
            rows = read_csv(raw_dir / f"face/ratings/{dim}.csv")
            for r in sorted(rows, key=lambda r: int(r["trial"])):
                ratings[dim][r["subj_id"], r["stimulus_id"]].append(int(r["response"]))
                files[r["stimulus_id"]] = r["stimulus_id"] + ".jpg"
    else:
        rows = read_csv(raw_dir / "music/ratings/ratings.csv")
        for r in sorted(rows, key=lambda r: int(r["round"])):
            for dim in DIMS:
                ratings[dim][r["subj_id"], r["clip_id"]].append(int(r[dim]) - 1)
            files[r["clip_id"]] = r["file"]
    return ratings, files


def load_irt(raw_dir, domain, dim, ratings):
    """{(rater, stimulus): 5-point distribution}, the posterior mean of the IRT model."""
    rows = read_csv(raw_dir / f"{domain}/irt/{dim}_pred_probs.csv")
    # The IRT rows are in the same order as the rating rows.
    if domain == "face":
        keys = [(r["subj_id"], r["stimulus_id"], int(r["response"]))
                for r in read_csv(raw_dir / f"face/ratings/{dim}.csv")]
    else:
        keys = [(r["subj_id"], r["clip_id"], int(r[dim]) - 1)
                for r in read_csv(raw_dir / "music/ratings/ratings.csv")]
    assert len(rows) == len(keys)
    dist = {}
    for row, (rater, stim, response) in zip(rows, keys):
        assert int(row["response"]) == response, "IRT rows and rating rows are misaligned"
        p = np.array([float(row[f"pred_probs_{k + 1}"]) for k in range(NUM_CLASSES)])
        p = np.clip(p, 1e-12, None)
        dist[rater, stim] = p / p.sum()
    assert dist.keys() == ratings.keys()
    return dist


def scale(p, temperature):
    """Temperature scaling of distributions: softmax(log p / T)."""
    z = np.log(p) / temperature
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def expected_trr(p, temperature):
    """Probability that two independent draws agree, averaged over rater-stimulus pairs."""
    return float((scale(p, temperature) ** 2).sum(axis=-1).mean())


def fit_temperature(objective, target):
    """T minimising (objective(T) - target)^2. objective decreases in T, so bisect on log T."""
    lo, hi = np.log(TEMP_RANGE)
    if objective(np.exp(lo)) <= target:
        return float(np.exp(lo))
    if objective(np.exp(hi)) >= target:
        return float(np.exp(hi))
    for _ in range(50):
        mid = (lo + hi) / 2
        if objective(np.exp(mid)) > target:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


def group_repeats(ratings):
    """{stimulus: [raters who rated it twice]}"""
    raters = defaultdict(list)
    for (rater, stim), labels in ratings.items():
        if len(labels) == 2:
            raters[stim].append(rater)
    return raters


def stimulus_trr(ratings):
    return {s: float(np.mean([ratings[r, s][0] == ratings[r, s][1] for r in raters]))
            for s, raters in group_repeats(ratings).items()}


def mean_trr(ratings):
    """Mean TRR over the stimuli with at least MIN_REPEATS second ratings."""
    repeats, trr = group_repeats(ratings), stimulus_trr(ratings)
    return float(np.mean([trr[s] for s in trr if len(repeats[s]) >= MIN_REPEATS]))


def fit_gt(ratings, irt):
    """True distributions: one temperature per stimulus so that the synthetic TRR matches the real one.

    Stimuli with fewer than MIN_REPEATS second ratings keep the IRT distribution (temperature 1).
    """
    repeats, trr = group_repeats(ratings), stimulus_trr(ratings)
    p = {s: np.stack([irt[r, s] for r in raters]) for s, raters in repeats.items()}
    usable = sorted(s for s in repeats if len(repeats[s]) >= MIN_REPEATS)
    temps = {s: 1.0 for _, s in ratings}
    for s in usable:
        temps[s] = fit_temperature(lambda t: expected_trr(p[s], t), trr[s])
    gt = {(r, s): scale(q, temps[s]) for (r, s), q in irt.items()}
    return gt, temps, usable


def sample_labels(ratings, gt, rng):
    """Draw first labels for all pairs, and second labels only where the real data has one."""
    out = {}
    for key in sorted(ratings):
        out[key] = rng.choice(NUM_CLASSES, size=len(ratings[key]), p=gt[key]).tolist()
    return out


def make_splits(stim_ids, eligible, rng):
    """Rotate five stimulus-level folds: fold i is test, fold i+1 is validation, the rest train.

    Validation keeps only eligible stimuli; the others in that fold go to train.
    """
    folds = [sorted(f.tolist()) for f in np.array_split(rng.permutation(stim_ids), NUM_FOLDS)]
    splits = {}
    for i in range(NUM_FOLDS):
        test = folds[i]
        val = [s for s in folds[(i + 1) % NUM_FOLDS] if s in eligible]
        used = set(test) | set(val)
        splits[f"fold{i + 1}"] = {"train": [s for s in stim_ids if s not in used],
                                  "val": val, "test": test}
    return splits


def select_raters(rater_ids, rng):
    """{number of raters: {fold: rater ids}}; smaller subsets are contained in larger ones."""
    orders = {f"fold{i + 1}": rng.permutation(rater_ids).tolist() for i in range(NUM_FOLDS)}
    return {f"{n:03d}": {fold: sorted(order[:n]) for fold, order in orders.items()}
            for n in RATER_NUMS}


def number_raters(raw_dir, domain, raters):
    """{original id: sequential number}.

    The face ids sort by the date of participation, so they are shuffled with a seed taken from the
    raw ratings before numbering.
    """
    if domain == "face":
        digest = hashlib.sha256((raw_dir / "face/ratings/valence.csv").read_bytes()).digest()
        raters = np.random.default_rng(int.from_bytes(digest, "big")).permutation(raters).tolist()
    return {r: f"{i:03d}" for i, r in enumerate(raters)}


def build_samples(labels, rater_id, stim_id, gt=None):
    samples = {}
    for rater, stim in sorted(labels["valence"], key=lambda k: (stim_id[k[1]], rater_id[k[0]])):
        sample = {"stimulus": stim_id[stim], "rater": rater_id[rater]}
        for dim in DIMS:
            y = labels[dim][rater, stim]
            sample[dim] = y[0]
            sample[dim + "2"] = y[1] if len(y) == 2 else None
            if gt is not None:
                sample[f"true_dist_{dim}"] = [round(float(v), 8) for v in gt[dim][rater, stim]]
        samples[f"{stim_id[stim]}_{rater_id[rater]}"] = sample
    return samples


def create(domain, raw_dir, out_dir, seed):
    print(f"[{domain}]")
    split_rng, label_rng, rater_rng = (np.random.default_rng(s)
                                       for s in np.random.SeedSequence(seed).spawn(3))
    ratings, files = load_ratings(raw_dir, domain)
    assert ratings["valence"].keys() == ratings["arousal"].keys()
    assert all(len(y) in (1, 2) for dim in DIMS for y in ratings[dim].values())

    raters = sorted({r for r, _ in ratings["valence"]},
                    key=lambda r: (int(r) if r.isdigit() else 0, r))
    stimuli = sorted(files)
    rater_id = number_raters(raw_dir, domain, raters)
    stim_id = {s: f"{i:03d}" for i, s in enumerate(stimuli)}

    gt, sim, temp_meta, eligible = {}, {}, {}, set(stimuli)
    for dim in DIMS:
        irt = load_irt(raw_dir, domain, dim, ratings[dim])
        gt[dim], temps, usable = fit_gt(ratings[dim], irt)
        sim[dim] = sample_labels(ratings[dim], gt[dim], label_rng)
        eligible &= set(usable)
        values = [temps[s] for s in usable]
        at_limit = sum(np.isclose(v, TEMP_RANGE).any() for v in values)
        temp_meta[dim] = {"unscaled_below_min_repeats": 1.0,
                          "per_stimulus": {stim_id[s]: temps[s] for s in stimuli}}
        print(f"  {dim}: TRR real {mean_trr(ratings[dim]):.3f}, synthetic {mean_trr(sim[dim]):.3f}"
              f" | T median {np.median(values):.2f},"
              f" at limit {at_limit}/{len(values)}, below {MIN_REPEATS} repeats"
              f" {len(stimuli) - len(usable)}")

    out = out_dir / domain
    meta = {"domain": domain, "num_raters": len(raters), "num_stimuli": len(stimuli),
            "label_range": [0, NUM_CLASSES - 1],
            "stimuli": {stim_id[s]: files[s] for s in stimuli},
            "raters": sorted(rater_id.values())}
    write_json(out / "REA.json", {"meta": meta, "samples": build_samples(ratings, rater_id, stim_id)})
    write_json(out / "SIM.json",
               {"meta": {**meta, "seed": seed, "min_repeats": MIN_REPEATS,
                         "temperature_range": TEMP_RANGE, "temperature": temp_meta},
                "samples": build_samples(sim, rater_id, stim_id, gt)})

    splits = make_splits([stim_id[s] for s in stimuli], {stim_id[s] for s in eligible}, split_rng)
    write_json(out / "splits.json",
               {"meta": {"seed": seed, "unit": "stimulus", "min_repeats_val": MIN_REPEATS},
                "folds": splits})
    per_stim = Counter(stim_id[s] for _, s in ratings["valence"])
    for fold, split in splits.items():
        print(f"  {fold}: " + ", ".join(
            f"{k} {len(v)} stimuli / {sum(per_stim[s] for s in v)} samples" for k, v in split.items()))

    if domain == "face":
        write_json(out / "selected_raters.json",
                   {"meta": {"seed": seed}, "raters": select_raters(sorted(rater_id.values()), rater_rng)})


UTTERANCE_LINE = re.compile(r"^\[[\d.]+ - [\d.]+\]\t(Ses0\d[FM]_\S+)\t")
# "val 6; act 6" marks a missing rating. Dominance is not used.
ATTRIBUTE_LINE = re.compile(r"^A-(E\d+):\tval (\d+); act (\d+);")


def load_iemocap(root):
    """{utterance: {evaluator: (valence, arousal)}} from the external evaluators (0-4).

    The actors' self-assessments (A-F*, A-M*) are skipped.
    """
    ratings, skipped = defaultdict(dict), 0
    for path in sorted(root.glob("Session*/dialog/EmoEvaluation/*.txt")):
        if path.name.startswith("._"):
            continue  # macOS metadata
        utterance = None
        for line in path.read_text(errors="replace").splitlines():
            if m := UTTERANCE_LINE.match(line):
                utterance = m.group(1)
            elif utterance and (m := ATTRIBUTE_LINE.match(line)):
                val, aro = int(m.group(2)), int(m.group(3))
                if 1 <= val <= NUM_CLASSES and 1 <= aro <= NUM_CLASSES:
                    ratings[utterance][m.group(1)] = (val - 1, aro - 1)
                else:
                    skipped += 1
    return ratings, skipped


def create_speech(raw_dir, out_dir):
    """Between-rater label distributions of IEMOCAP.

    Stimulus: utterance. Sample: one rating of one external evaluator. All samples share the rater
    "pool", so the model predicts the between-rater label distribution of the utterance.
    "<label>2" is the label of the next evaluator of the same utterance, cyclically (A->B, B->C, C->A),
    so metrics.trr(y, y2) is the between-rater agreement and counts each pair of evaluators once.
    Utterances with fewer than two evaluators are dropped.
    Folds are sessions: fold i tests on session i and validates on session i+1.
    """
    print("[speech]")
    root = raw_dir / "speech"
    ratings, skipped = load_iemocap(root)
    single = [u for u, r in ratings.items() if len(r) < 2]
    utterances = sorted(u for u, r in ratings.items() if len(r) >= 2)
    per_count = Counter(len(ratings[u]) for u in utterances)
    print(f"  {len(ratings)} utterances; dropped {len(single)} with one evaluator and {skipped} missing ratings;"
          f" kept {len(utterances)} utterances, {sum(k * v for k, v in per_count.items())} ratings,"
          f" {per_count[2] / len(utterances):.1%} with two evaluators")

    samples = {}
    for u in utterances:
        evaluators = sorted(ratings[u], key=lambda e: int(e[1:]))
        for i, e in enumerate(evaluators):
            other = evaluators[(i + 1) % len(evaluators)]
            sample = {"stimulus": u, "rater": "pool", "evaluator": e}
            for d, dim in enumerate(DIMS):
                sample[dim] = ratings[u][e][d]
                sample[dim + "2"] = ratings[u][other][d]
            samples[f"{u}_{e}"] = sample

    files = {}
    for u in utterances:
        path = Path(f"Session{int(u[3:5])}/sentences/wav/{u.rsplit('_', 1)[0]}/{u}.wav")
        assert (root / path).exists(), f"missing {path}"
        files[u] = str(path)
    meta = {"domain": "speech", "source": "IEMOCAP (external evaluators, attribute ratings)",
            "num_raters": 1, "num_stimuli": len(utterances), "label_range": [0, NUM_CLASSES - 1],
            "evaluators_per_utterance": {str(k): v for k, v in sorted(per_count.items())},
            "stimuli": files, "raters": ["pool"]}
    out = out_dir / "speech"
    write_json(out / "REA.json", {"meta": meta, "samples": samples})

    sessions = [[u for u in utterances if int(u[3:5]) == s] for s in range(1, NUM_FOLDS + 1)]
    splits = {}
    for i in range(NUM_FOLDS):
        test, val = sessions[i], sessions[(i + 1) % NUM_FOLDS]
        splits[f"fold{i + 1}"] = {"train": sorted(u for j, s in enumerate(sessions)
                                                  if j not in (i, (i + 1) % NUM_FOLDS) for u in s),
                                  "val": val, "test": test}
    write_json(out / "splits.json",
               {"meta": {"unit": "session", "rule": "test = session i, val = session i+1"},
                "folds": splits})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", nargs="+", choices=["face", "music", "speech"], default=["face", "music"])
    parser.add_argument("--raw-dir", type=Path, default=data_io.ROOT / "raw-data")
    parser.add_argument("--out-dir", type=Path, default=data_io.DATA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for domain in args.domain:
        if domain == "speech":
            create_speech(args.raw_dir.resolve(), args.out_dir.resolve())
        else:
            create(domain, args.raw_dir.resolve(), args.out_dir.resolve(), args.seed)


if __name__ == "__main__":
    main()
