"""Accuracy metrics used in the paper."""
import numpy as np


def confusion(water, truth, valid):
    """Pixel counts and overall water metrics inside the valid evaluation mask."""
    tp = int((water & truth & valid).sum())
    fp = int((water & ~truth & valid).sum())
    fn = int((~water & truth & valid).sum())
    tn = int((~water & ~truth & valid).sum())
    return dict(iou=tp / max(tp + fp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), tp=tp, fp=fp, fn=fn, tn=tn)


def rmse6(pred, target, valid):
    """Six-band root-mean-square reflectance error over all valid pixels (water and land)."""
    mse = np.array([np.mean((pred[b][valid].astype('float64') - target[b][valid]) ** 2) for b in range(6)])
    return float(np.sqrt(mse.mean()))


def change_strata(water, truth, valid, reference_valid, reference_water):
    """Metrics for newly inundated pixels.

    Only pixels that are valid at both dates and were land in the reference Landsat image
    (MNDWI <= 0) are considered.  new_n is the number of newly inundated label pixels,
    new_recall the share of them mapped as water, stable_land_fp the number of stable-land
    pixels mapped as water, and new_iou = hits / (new_n + stable_land_fp).
    """
    land = valid & reference_valid & ~reference_water
    n = int((land & truth).sum())
    hit = int((water & land & truth).sum())
    fp = int((water & land & ~truth).sum())
    return dict(new_n=n, new_hit=hit, new_recall=hit / max(n, 1), stable_land_fp=fp, new_iou=hit / max(n + fp, 1))
