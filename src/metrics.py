"""Evaluation metrics. q and gt are arrays of distributions, shape (samples, classes)."""
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score


def softmax(logits):
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def trr(y, y2):
    """Test-retest reliability over the samples that have a second label (Eq. 1).

    For IEMOCAP, y2 is the label of another rater, so this is the between-rater agreement.
    """
    has_second = ~np.isnan(y2)
    return float((y[has_second] == y2[has_second]).mean())


def ece(y, q, bins=10):
    """Expected calibration error with equal-width bins."""
    confidence = q.max(axis=1)
    correct = q.argmax(axis=1) == y
    index = np.clip((confidence * bins).astype(int), 0, bins - 1)
    return float(sum(abs(correct[index == b].mean() - confidence[index == b].mean())
                     * (index == b).mean() for b in np.unique(index)))


def qwk(y, q):
    return float(cohen_kappa_score(y, q.argmax(axis=1), weights="quadratic"))


def evaluate(y, q, val_trr, gt=None, test_trr=None):
    """Metrics on the test set.

    val_trr   TRR of the validation set; an array gives one value per test sample
    gt        true distributions (SIM): TMU from Eq. 12
    test_trr  between-rater agreement of the test set (IEMOCAP): TMU_ref from the test labels
    """
    pred_cp = float((q * q).sum(axis=1).mean())
    cross_cp = float(q[np.arange(len(y)), y].mean())
    val_trr = float(np.mean(val_trr))
    out = {"ece": ece(y, q), "qwk": qwk(y, q),
           "f1": float(f1_score(y, q.argmax(axis=1), average="macro", labels=range(q.shape[1]), zero_division=0)),
           "emu": val_trr - pred_cp}
    if gt is not None:
        tmu = float(((gt - q) ** 2).sum(axis=1).mean())
    elif test_trr is not None:
        tmu = test_trr - 2 * cross_cp + pred_cp
    else:
        return out
    out["tmu"] = tmu
    out["mue"] = abs(tmu - out["emu"])
    out["mue_label_based"] = abs(tmu - (val_trr - 2 * cross_cp + pred_cp))
    return out
