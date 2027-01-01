"""Post-hoc temperature scaling: fitted on the validation set and applied to the test set.

none         no calibration
temp         one temperature minimizing the cross-entropy (Temp.)
cpmts        one temperature satisfying the CPM condition (CPMTS, Eq. 8)
cpmts_rater  one CPMTS temperature per rater, from that rater's validation samples
cpmts_loo    CPMTS without self-rating: temperature and TRR for each test rater without that rater's validation samples
oracle       CPMTS with the true distributions in place of the observed labels (SIM only)
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

import metrics

RANGE = (0.05, 20.0)
GRID = np.geomspace(*RANGE, 200)


def _gap(logits, target, temperature):
    """Pred-CP minus Cross-CP."""
    q = metrics.softmax(logits / temperature)
    return float((q * q).sum(1).mean() - (q * target).sum(1).mean())


def _nll(logits, target, temperature):
    return float(-(target * np.log(np.clip(metrics.softmax(logits / temperature), 1e-12, None))).sum(1).mean())


def fit_temperature(logits, y, method="cpmts", gt=None):
    target = gt if method == "oracle" else np.eye(logits.shape[1])[y]
    if method == "temp":
        result = minimize_scalar(lambda t: _nll(logits, target, np.exp(t)),
                                 bounds=np.log(RANGE), method="bounded", options={"xatol": 1e-5})
        return float(np.exp(result.x))
    # The gap is positive for overconfident predictions and also vanishes as T grows without
    # bound, so take the first zero crossing rather than any minimum.
    gaps = [_gap(logits, target, t) for t in GRID]
    for low, high, a, b in zip(GRID, GRID[1:], gaps, gaps[1:]):
        if a > 0 >= b:
            return float(brentq(lambda t: _gap(logits, target, t), low, high))
    return float(GRID[int(np.argmin(np.abs(gaps)))])


def calibrate(method, data, split, logits):
    """Calibrated test distributions and the validation TRR used for the estimate.

    logits: {"val": array, "test": array}. The TRR is an array (one value per test sample) for cpmts_loo.
    """
    val, test = split["val"], split["test"]
    lv, lt = np.array(logits["val"]), np.array(logits["test"])
    y, y2 = data.y[val], data.y2[val]
    val_trr = metrics.trr(y, y2)
    if method == "none":
        return metrics.softmax(lt), val_trr
    if method in ("temp", "cpmts", "oracle"):
        t = fit_temperature(lv, y, method, None if data.gt is None else data.gt[val])
        return metrics.softmax(lt / t), val_trr

    rv, rt = data.rater[val], data.rater[test]
    scaled, trr_test = lt.copy(), np.full(len(lt), val_trr)
    for r in np.unique(rt):
        own = rv == r
        if method == "cpmts_rater":
            # a rater without validation samples gets the temperature of all raters
            t = fit_temperature(lv[own], y[own]) if own.any() else fit_temperature(lv, y)
        elif method == "cpmts_loo":
            t = fit_temperature(lv[~own], y[~own])
            trr_test[rt == r] = metrics.trr(y[~own], y2[~own])
        else:
            raise ValueError(method)
        scaled[rt == r] = lt[rt == r] / t
    return metrics.softmax(scaled), trr_test


def evaluate_fold(method, data, split, logits):
    """Test metrics of one fold after calibration."""
    test = split["test"]
    q, val_trr = calibrate(method, data, split, logits)
    gt = None if data.gt is None else data.gt[test]
    test_trr = metrics.trr(data.y[test], data.y2[test]) if data.domain == "speech" else None
    return metrics.evaluate(data.y[test], q, val_trr, gt, test_trr)
