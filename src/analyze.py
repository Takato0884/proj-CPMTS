"""The remaining table, figures and numbers of the paper.

    python src/analyze.py trr          # Table II (and the between-rater agreement of IEMOCAP, Appendix G)
    python src/analyze.py labels       # Fig. 3: label distributions
    python src/analyze.py history      # Fig. 5: needs the run made with train.py --track (see run_all.sh)
    python src/analyze.py val-size     # Fig. 6: size of the validation set
    python src/analyze.py seeds        # Appendix F and Fig. 7: training seeds 42-46 of CE
    python src/analyze.py evaluators   # Appendix G.4: two most frequent evaluators of IEMOCAP
    python src/analyze.py all

Writes output/figures/<name>.png and the numbers as <name>.json.
"""
import argparse
import random
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import data_io
import metrics
from calibration import evaluate_fold, fit_temperature

FIGURES = data_io.OUTPUT_DIR / "figures"
BLUE, ORANGE, AQUA, YELLOW, RED, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#dc3b4f", "#8c8c8c"
LABEL_STYLE = {"valence": (BLUE, "o"), "arousal": (RED, "s")}
DOMAIN_TITLE = {"face": "Facial images", "music": "Music"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": "#e5e5e5", "axes.edgecolor": "#9c9c9c",
                     "text.color": "#191919", "axes.labelcolor": "#191919", "legend.frameon": False})


def save(name, numbers, fig=None):
    data_io.write_json(FIGURES / f"{name}.json", numbers, indent=1)
    if fig is not None:
        fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def analyze_trr():
    out = {}
    for domain in [d for d in data_io.DOMAINS + ("speech",) if data_io.has_data(d)]:
        for dataset in data_io.datasets_of(domain):
            for label in data_io.LABELS:
                data = data_io.load_data(domain, dataset, label)
                out[f"{domain}/{dataset}/{label}"] = value = metrics.trr(data.y, data.y2)
                print(f"{domain:6} {dataset} {label:7} {'BRA' if domain == 'speech' else 'TRR'} {value:.3f}")
    save("trr", out)


def analyze_labels():
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True, layout="constrained")
    out = {}
    for ax, domain in zip(axes, data_io.DOMAINS):
        for i, label in enumerate(data_io.LABELS):
            y = data_io.load_data(domain, "REA", label).y
            share = np.bincount(y, minlength=data_io.NUM_CLASSES) / len(y)
            ax.bar(np.arange(1, 6) + (i - 0.5) * 0.4, share, 0.36, color=LABEL_STYLE[label][0], label=label.capitalize())
            out[f"{domain}/{label}"] = share.tolist()
        ax.set(title=DOMAIN_TITLE[domain], xlabel="Rating", xticks=range(1, 6))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Proportion of ratings")
    axes[0].legend()
    save("labels", out, fig)


def analyze_history():
    # TMU is drawn as a wide, light band so that EMU, which should overlap it, stays visible.
    series = {"tmu": ("TMU (true)", GRAY, "-", 6.0, 0.45), "qwk": ("QWK", AQUA, "-", 3.0, 1.0),
              "emu": ("EMU (estimated)", YELLOW, "--", 3.0, 1.0), "mue": ("MUE", ORANGE, "-.", 3.0, 1.0)}
    legend_order = ("qwk", "tmu", "emu", "mue")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    out, handles = {}, {}
    for ax, label in zip(axes, data_io.LABELS):
        folds = [f["history"] for f in data_io.load_result("face", "SIM", label, "ce_history")["folds"].values()]
        epochs = min(len(h) for h in folds)
        curves = {key: np.mean([[e[key] for e in h[:epochs]] for h in folds], axis=0) for key in series}
        for key, (text, color, style, width, alpha) in series.items():
            handles[key], = ax.plot(range(1, epochs + 1), curves[key], style, color=color, linewidth=width,
                                    alpha=alpha, solid_capstyle="round", clip_on=False, zorder=3, label=text)
            out[f"{label}/{key}"] = curves[key].tolist()
        r = np.corrcoef(curves["emu"], curves["tmu"])[0, 1]
        print(f"{label}: Pearson r(EMU, TMU) {r:.3f}, mean MUE {curves['mue'].mean():.3f}")
        ax.set_title(label.capitalize(), fontsize=13)
        ax.set(xlabel="Epoch", xlim=(0, epochs + 1))
        ax.set_ylim(0, 0.8)
    axes[0].set_ylabel("Metric after CPMTS (test set)")
    fig.get_layout_engine().set(wspace=0.06)
    fig.legend([handles[k] for k in legend_order], [series[k][0] for k in legend_order],
               loc="outside upper center", ncols=4, frameon=False, handlelength=3)
    save("history", out, fig)


def analyze_val_size():
    """MUE of CE+CPMTS when only part of the validation set gives the temperature and the TRR."""
    raters_by_num = data_io.read_json(data_io.DATA_DIR / "face" / "selected_raters.json")["raters"]
    rater_nums, stimulus_nums = [5, 30, 50, 100, 200, 304], [5, 10, 15, 20, 24]
    out = {}
    for label in data_io.LABELS:
        data = data_io.load_data("face", "SIM", label)
        folds = data_io.load_result("face", "SIM", label, data_io.result_name("ce", 42))["folds"]

        def mue(fold, num_raters, num_stimuli):
            val, test, saved = data.folds[fold]["val"], data.folds[fold]["test"], folds[fold]
            keep = np.ones(len(val), dtype=bool)
            if num_raters < len(data.rater_ids):
                chosen = set(raters_by_num[f"{num_raters:03d}"][fold])
                keep &= np.array([data.rater_ids[r] in chosen for r in data.rater[val]])
            stimuli = sorted(set(data.stimulus[val].tolist()))
            if num_stimuli < len(stimuli):
                keep &= np.isin(data.stimulus[val], random.Random(42).sample(stimuli, num_stimuli))
            subset = val[keep]
            t = fit_temperature(np.array(saved["val"])[keep], data.y[subset])
            q = metrics.softmax(np.array(saved["test"]) / t)
            return metrics.evaluate(data.y[test], q, metrics.trr(data.y[subset], data.y2[subset]), data.gt[test])["mue"]

        out[f"raters/{label}"] = {n: [mue(f, n, 24) for f in folds] for n in rater_nums}
        out[f"stimuli/{label}"] = {n: [mue(f, 100, n) for f in folds] for n in stimulus_nums}

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    for ax, kind in zip(axes, ("raters", "stimuli")):
        for label in data_io.LABELS:
            x, values = zip(*out[f"{kind}/{label}"].items())
            mean, sd = np.mean(values, axis=1), np.std(values, axis=1)
            print(f"{kind:7} {label:7} " + ", ".join(f"{n}: {m:.3f}" for n, m in zip(x, mean)))
            color, marker = LABEL_STYLE[label]
            ax.plot(x, mean, marker=marker, color=color, linewidth=2, markersize=6, label=label.capitalize())
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
        ax.set_xlabel(f"Number of {kind} in the validation set")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("MUE")
    axes[0].legend()
    save("val_size", out, fig)


def plot_seeds(metric_panels, seeds):
    """CE (gray) and CE+CPMTS (label color) for each seed; one row per metric, one panel per condition."""
    fig, axes = plt.subplots(len(metric_panels), 4, figsize=(12, 3.2 * len(metric_panels) + 0.3),
                             layout="constrained", squeeze=False)
    for i, (row, (ylabel, panels)) in enumerate(zip(axes, metric_panels.items())):
        for ax, (key, values) in zip(row, panels.items()):
            domain, label = key.split("/")
            ax.vlines(seeds, values["cpmts"], values["none"], color="#c8c8c8", linewidth=2, zorder=1)
            ax.plot(seeds, values["none"], "o", color=GRAY, markersize=8, zorder=2)
            ax.plot(seeds, values["cpmts"], "o", color=LABEL_STYLE[label][0], markersize=8,
                    markeredgecolor="white", zorder=4)
            ax.set_title(f"{DOMAIN_TITLE[domain]} / {label.capitalize()}", fontsize=11)
            ax.set(xticks=seeds, xlabel="Training seed" if i == len(axes) - 1 else None)
            # one y range per metric and domain, so that valence and arousal are comparable
            same = [x for k, v in panels.items() if k.startswith(domain) for m in ("none", "cpmts") for x in v[m]]
            if ylabel == "TMU":  # small changes on a large level
                pad = 0.1 * (max(same) - min(same))
                ax.set_ylim(min(same) - pad, max(same) + pad)
            else:
                ax.set_ylim(0, 1.08 * max(same))
            ax.grid(axis="x", visible=False)
        row[0].set_ylabel(ylabel, fontsize=13, fontweight="bold", labelpad=10,
                          bbox=dict(boxstyle="round,pad=0.35", facecolor="#fde9b0", edgecolor="none"))
    fig.align_ylabels(axes[:, 0])
    handles = [plt.Line2D([], [], marker="o", color=c, linestyle="", markersize=8)
               for c in (GRAY, LABEL_STYLE["valence"][0], LABEL_STYLE["arousal"][0])]
    fig.legend(handles, ["CE", "+CPMTS (valence)", "+CPMTS (arousal)"], loc="outside upper center", ncols=3)
    return fig


def analyze_seeds():
    """CE trained with each seed and four post-hoc methods; each value is the mean over the five folds."""
    seeds, methods = data_io.SEEDS, ("none", "temp", "cpmts_rater", "cpmts")
    out, ranks = {}, []
    for dataset in data_io.DATASETS:
        for domain in data_io.DOMAINS:
            for label in data_io.LABELS:
                key = f"{dataset}/{domain}/{label}"
                data = data_io.load_data(domain, dataset, label)
                out[key] = {m: defaultdict(list) for m in methods}
                for seed in seeds:
                    result = data_io.load_result(domain, dataset, label, data_io.result_name("ce", seed))
                    for m in methods:
                        rows = [evaluate_fold(m, data, data.folds[f], saved) for f, saved in result["folds"].items()]
                        for metric in ("ece", "tmu", "mue") if dataset == "SIM" else ("ece",):
                            out[key][m][metric].append(float(np.mean([r[metric] for r in rows])))
                for metric, values in out[key]["cpmts"].items():
                    ce, cp = np.array(out[key]["none"][metric]), np.array(values)
                    print(f"{key:20} {metric.upper()}: CE {ce.mean():.3f} ± {ce.std():.3f} [{ce.min():.3f}, {ce.max():.3f}],"
                          f" +CPMTS {cp.mean():.3f} ± {cp.std():.3f} [{cp.min():.3f}, {cp.max():.3f}],"
                          f" lower in {(cp < ce).sum()}/{len(seeds)} seeds")
                    for i, seed in enumerate(seeds):
                        rank = sorted(methods, key=lambda m: out[key][m][metric][i]).index("cpmts") + 1
                        ranks.append(rank)
                        if rank > 2:
                            print(f"  seed {seed}: CPMTS ranked {rank} ("
                                  + ", ".join(f"{m} {out[key][m][metric][i]:.4f}" for m in methods) + ")")
    print(f"CPMTS was best or second best in {sum(r <= 2 for r in ranks)} of {len(ranks)} "
          "seed-condition-metric combinations")
    panels = {name: {f"{d}/{lab}": {m: out[f"SIM/{d}/{lab}"][m][metric] for m in ("none", "cpmts")}
                     for d in data_io.DOMAINS for lab in data_io.LABELS}
              for name, metric in (("ECE", "ece"), ("TMU", "tmu"), ("MUE", "mue"))}
    save("seeds", {"seeds": seeds, **out}, plot_seeds(panels, np.array(seeds)))


def analyze_evaluators():
    """How much the two most frequent IEMOCAP evaluators differ, on the utterances both rated."""
    samples = data_io.read_json(data_io.DATA_DIR / "speech" / "REA.json")["samples"].values()
    ratings = defaultdict(dict)
    for s in samples:
        ratings[s["evaluator"]][s["stimulus"]] = s
    a, b = sorted(ratings, key=lambda e: -len(ratings[e]))[:2]
    shared = sorted(ratings[a].keys() & ratings[b].keys())
    out = {"evaluators": [a, b], "shared_utterances": len(shared)}
    print(f"{a} and {b} both rated {len(shared)} utterances")
    for label in data_io.LABELS:
        ya = np.array([ratings[a][u][label] for u in shared])
        yb = np.array([ratings[b][u][label] for u in shared])
        # Lower bound of the mean of (1/4) sum_k (p^a_k - p^b_k)^2 from the marginal distributions alone
        marginal_gap = (np.bincount(ya, minlength=5) - np.bincount(yb, minlength=5)) / len(shared)
        gap = 0.25 * float((marginal_gap ** 2).sum())
        out[label] = {"mean_difference": float(ya.mean() - yb.mean()), "bra_bias_lower_bound": gap}
        print(f"{label:7}: mean rating {a} - {b} = {ya.mean() - yb.mean():+.2f}, lower bound of the BRA bias {gap:.3f}")
    save("evaluators", out)


COMMANDS = {"trr": analyze_trr, "labels": analyze_labels, "history": analyze_history,
            "val-size": analyze_val_size, "seeds": analyze_seeds, "evaluators": analyze_evaluators}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=[*COMMANDS, "all"])
    args = parser.parse_args()
    for name in COMMANDS if args.target == "all" else [args.target]:
        print(f"[{name}]")
        if name == "evaluators" and args.target == "all" and not data_io.has_data("speech"):
            print("skipped: data/speech is missing")
            continue
        COMMANDS[name]()


if __name__ == "__main__":
    main()
