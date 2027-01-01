"""Train the base models with 5-fold cross-validation and save their validation and test logits.

    python src/train.py                                        # every base model, seed 42
    python src/train.py --method ce --seed 43                  # another training seed (Appendix F)
    python src/train.py --domain speech --dataset REA          # IEMOCAP (Appendix G)

Results: output/results/<domain>/<dataset>/<label>/<method>_s<seed>.json, logits of the epoch with
the best validation QWK. Existing results are skipped unless --overwrite is given.
"""
import argparse
import time

import numpy as np
import torch
from torch.nn import functional as F

import data_io
import metrics
from calibration import evaluate_fold
from model import MLP, cpm_loss

METHODS = {
    "ce": {},
    "mcdropout": {"dropout": 0.5, "passes": 30},
    "ensemble": {"members": 10, "bagging": True},
    "cpml": {"cpm_weight": 50.0},
}


@torch.no_grad()
def predict(model, inputs, members, passes, chunk=4096):
    """Log of the mean probability over members and dropout passes; the logits for a single model."""
    model.eval()
    out = []
    for start in range(0, inputs.size, chunk):
        x = inputs(torch.arange(start, min(start + chunk, inputs.size), device=inputs.device))
        x = x.unsqueeze(0).expand(members, -1, -1)
        if members == passes == 1:
            out.append(model(x)[0])
        else:
            prob = sum(F.softmax(model(x, sample_dropout=passes > 1), -1).mean(0) for _ in range(passes))
            out.append((prob / passes).clamp_min(1e-12).log())
    return torch.cat(out).double().cpu().numpy()


class Inputs:
    """Builds [stimulus embedding, one-hot rater] on the device for the given samples of one split."""

    def __init__(self, data, features, index, device):
        self.device, self.size = device, len(index)
        self.features, self.num_raters = features, len(data.rater_ids)
        self.stimulus = torch.tensor(data.stimulus[index], device=device)
        self.rater = torch.tensor(data.rater[index], device=device)
        self.y = torch.tensor(data.y[index], device=device)

    def __call__(self, i):
        return torch.cat([self.features[self.stimulus[i]],
                          F.one_hot(self.rater[i], self.num_raters).float()], dim=-1)


def train_fold(data, features, split, cfg, seed, device):
    torch.manual_seed(seed)
    inputs = {part: Inputs(data, features, split[part], device) for part in data_io.SPLITS}
    train, members = inputs["train"], cfg["members"]
    model = MLP(features.shape[1] + len(data.rater_ids), cfg["hidden_dim"], data_io.NUM_CLASSES,
                cfg["dropout"], members).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # With bagging, every member keeps one bootstrap sample of the training set.
    pool = (torch.randint(train.size, (members, train.size), device=device) if cfg["bagging"]
            else torch.arange(train.size, device=device).expand(members, -1))

    history, best, best_score, waited = [], None, -np.inf, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = pool.gather(1, torch.rand(members, train.size, device=device).argsort(1))
        for batch in order.split(cfg["batch_size"], dim=1):
            logits, target = model(train(batch)), train.y[batch]
            loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none").mean(1).sum()
            if cfg["cpm_weight"]:
                loss = loss + cfg["cpm_weight"] * cpm_loss(F.softmax(logits, -1), target).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        logits = {part: predict(model, inputs[part], members, cfg["passes"]) for part in ("val", "test")}
        score = metrics.qwk(data.y[split["val"]], logits["val"])
        if cfg["track"]:  # Fig. 5: test metrics after CPMTS at every epoch
            history.append(evaluate_fold("cpmts", data, split, logits))

        if score > best_score:
            best, best_score, waited = (epoch, logits), score, 0
        elif epoch > cfg["warmup"]:
            waited += 1  # patience is counted only after the warm-up
        if cfg["patience"] and waited == cfg["patience"]:
            break

    epoch, logits = best
    out = {"epoch": epoch, **{part: np.round(v, 5).tolist() for part, v in logits.items()}}
    if cfg["track"]:
        out["history"] = history
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data_io.add_selection(parser)
    parser.add_argument("--method", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", help="result name (default: <method>_s<seed>)")
    parser.add_argument("--epochs", type=int, default=200, help="maximum number of epochs")
    parser.add_argument("--patience", type=int, default=10, help="0 disables early stopping")
    parser.add_argument("--warmup", type=int, default=20, help="epochs not counted toward the patience")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--weight-decay", type=float, default=1e-8)
    parser.add_argument("--track", action="store_true", help="store the test metrics of every epoch (Fig. 5)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.name and len(args.method) > 1:
        parser.error("--name needs a single --method")

    for domain in args.domain:
        features = None
        for dataset in [d for d in args.dataset if d in data_io.datasets_of(domain)]:
            for label in args.label:
                for method in args.method:
                    name = args.name or data_io.result_name(method, args.seed)
                    path = data_io.result_path(domain, dataset, label, name)
                    if path.exists() and not args.overwrite:
                        print(f"skip {path.relative_to(data_io.ROOT)} (exists)")
                        continue
                    cfg = {"method": method, "members": 1, "passes": 1, "dropout": 0.0, "cpm_weight": 0.0,
                           "bagging": False, **METHODS[method],
                           **{k: getattr(args, k) for k in ("seed", "epochs", "patience", "warmup", "lr",
                                                            "batch_size", "hidden_dim", "weight_decay", "track")}}
                    data = data_io.load_data(domain, dataset, label)
                    if features is None:
                        features = torch.tensor(data.features(), device=args.device)
                    start, folds = time.time(), {}
                    for i, (fold, split) in enumerate(data.folds.items()):
                        fold_seed = int(np.random.SeedSequence([args.seed, i]).generate_state(1)[0])
                        folds[fold] = train_fold(data, features, split, cfg, fold_seed, args.device)
                    data_io.write_json(path, {"config": cfg, "folds": folds})
                    epochs = [f["epoch"] for f in folds.values()]
                    print(f"{domain}/{dataset}/{label}/{name}: best epochs {epochs}, {time.time() - start:.0f}s",
                          flush=True)


if __name__ == "__main__":
    main()
