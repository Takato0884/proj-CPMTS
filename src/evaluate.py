"""Result tables: mean ± SD over the five folds.

    python src/evaluate.py                # every table
    python src/evaluate.py posthoc        # one table

real       Table III: base models with and without CPMTS (real data)
synthetic  Table IV: the same on the synthetic data, with the label-based reference
posthoc    Table V: post-hoc methods applied to CE
iemocap    Table VI (Appendix G): between-rater label distributions of IEMOCAP

Writes output/tables/<table>.md and <table>.json.
"""
import argparse

import numpy as np

import data_io
from calibration import evaluate_fold

SEED = 42
POSTHOC = {"none": "CE", "temp": "+Temp.", "cpmts_rater": "+CPMTS (rater)", "cpmts": "+CPMTS",
           "cpmts_loo": "+CPMTS (w/o self-rating)", "oracle": "+Oracle"}


def evaluate_result(domain, dataset, label, base, method, seed=SEED):
    """{metric: [value of each fold]} of one base model after one calibration method."""
    data = data_io.load_data(domain, dataset, label)
    result = data_io.load_result(domain, dataset, label, data_io.result_name(base, seed))
    rows = [evaluate_fold(method, data, data.folds[fold], saved) for fold, saved in result["folds"].items()]
    return {k: [row[k] for row in rows] for k in rows[0]}


def cell(values):
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def markdown(title, columns, rows):
    lines = [f"### {title}", "", "| model | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    lines += [f"| {name} | " + " | ".join(cell(r[c]) if c in r else "–" for c in columns) + " |"
              for name, r in rows.items()]
    return lines + [""]


def base_tables(domain, dataset, label):
    rows = {}
    for base in data_io.BASES:
        rows[base] = evaluate_result(domain, dataset, label, base, "none")
        rows[f"{base}+cpmts"] = evaluate_result(domain, dataset, label, base, "cpmts")
    return rows


def table_real():
    out, lines = {}, []
    for label in data_io.LABELS:
        for domain in data_io.DOMAINS:
            rows = base_tables(domain, "REA", label)
            out[f"{domain}/{label}"] = rows
            lines += markdown(f"{domain} / {label}", ("ece", "qwk", "f1"), rows)
    return out, lines


def table_synthetic():
    out, lines = {}, []
    for label in data_io.LABELS:
        for domain in data_io.DOMAINS:
            rows = base_tables(domain, "SIM", label)
            for base in data_io.BASES:  # label-based reference, without post-hoc calibration
                rows[f"{base} (label-based)"] = {"mue": rows[base]["mue_label_based"]}
            out[f"{domain}/{label}"] = rows
            lines += markdown(f"{domain} / {label}", ("mue", "tmu", "ece", "qwk", "f1"), rows)
    return out, lines


def table_posthoc():
    out, lines = {}, []
    for dataset in data_io.DATASETS:
        columns = ("ece",) if dataset == "REA" else ("mue", "tmu", "ece")
        for label in data_io.LABELS:
            for domain in data_io.DOMAINS:
                methods = [m for m in POSTHOC if dataset == "SIM" or m != "oracle"]
                rows = {POSTHOC[m]: evaluate_result(domain, dataset, label, "ce", m) for m in methods}
                out[f"{dataset}/{domain}/{label}"] = rows
                lines += markdown(f"{dataset} / {domain} / {label}", columns, rows)
    return out, lines


def table_iemocap():
    out, lines, pairs = {}, [], []
    for label in data_io.LABELS:
        rows = base_tables("speech", "REA", label)
        rows["ce+temp"] = evaluate_result("speech", "REA", label, "ce", "temp")
        rows["label-based"] = {"mue": rows["ce"]["mue_label_based"]}
        out[label] = rows
        lines += markdown(label, ("mue", "tmu", "ece", "qwk", "f1"), rows)
        tmu_ref = [np.mean(r["tmu"]) for r in rows.values() if "tmu" in r]
        lines += [f"mean TMU_ref (column 'tmu') ranges from {min(tmu_ref):.3f} to {max(tmu_ref):.3f}", ""]
        for base in data_io.BASES:
            pairs += list(zip(rows[base]["mue"], rows[f"{base}+cpmts"]["mue"]))
    worse = [(b, c) for b, c in pairs if c >= b]
    lines.append(f"CPMTS reduced the MUE in {len(pairs) - len(worse)} of {len(pairs)} fold-condition combinations")
    if worse:
        lines.append(f"otherwise the MUE before CPMTS was at most {max(b for b, _ in worse):.3f} "
                     f"and increased by at most {max(c - b for b, c in worse):.3f}")
    return out, lines


TABLES = {"real": table_real, "synthetic": table_synthetic, "posthoc": table_posthoc, "iemocap": table_iemocap}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", nargs="*", choices=list(TABLES), help="default: every table")
    args = parser.parse_args()
    folder = data_io.OUTPUT_DIR / "tables"
    for name in args.table or TABLES:
        if name == "iemocap" and not args.table and not data_io.has_data("speech"):
            print("## iemocap\n\nskipped: data/speech is missing\n")
            continue
        out, lines = TABLES[name]()
        text = "\n".join(lines)
        print(f"## {name}\n\n{text}\n")
        data_io.write_json(folder / f"{name}.json", out, indent=1)
        (folder / f"{name}.md").write_text(f"# {name}: mean ± SD over folds\n\n{text}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
