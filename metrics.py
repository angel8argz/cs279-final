"""Scoring a predicted label image against ground truth.

- dice_iou: foreground (semantic) overlap.
- iou_matrix + match: one-to-one object matching. Hungarian assignment
  (scipy.optimize.linear_sum_assignment) on the IoU matrix, keeping pairs with
  IoU >= threshold. For thresholds >= 0.5 a match is unique anyway; the
  assignment just makes that explicit.
- instance_scores: TP/FP/FN and F1 = 2TP / (2TP + FP + FN) per threshold.
- morph_errors: for matched objects, predicted minus true area, eccentricity,
  solidity, plus centroid displacement (scikit-image regionprops).
- nn_distance: median nearest-neighbour centroid distance in one image
  (scipy cKDTree), a simple spatial-organization summary.
- drop_small: remove objects under a size, for size-filtered scoring.
- gt_match_flags: per true nucleus, its area and whether it was matched.

Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def _sequential(labels):
    """Map labels to 0..N without gaps (numpy only)."""
    labels = np.asarray(labels)
    vals, inv = np.unique(labels, return_inverse=True)
    if vals[0] != 0:                       # no background pixels at all
        vals = np.concatenate([[0], vals])
        inv = inv + 1
    return inv.reshape(labels.shape), len(vals) - 1


def drop_small(labels, min_area):
    """Remove objects smaller than min_area px^2 and relabel 1..N.
    Used for size-filtered scoring, applied the same way to GT and predictions."""
    if not min_area:
        return np.asarray(labels)
    labels, _ = _sequential(labels)
    small = np.bincount(labels.ravel()) < min_area
    small[0] = False
    labels = np.where(small[labels], 0, labels)
    return _sequential(labels)[0]


def gt_match_flags(pred, gt, thr=0.5):
    """Per true nucleus: (area px^2, matched at IoU >= thr). For misses-by-size."""
    iou, _, gt_s = iou_matrix(pred, gt)
    hit = np.zeros(iou.shape[0], bool)
    for g, _, _ in match(iou, thr):
        hit[g] = True
    return np.bincount(gt_s.ravel())[1:], hit


def dice_iou(pred, gt):
    p, g = np.asarray(pred) > 0, np.asarray(gt) > 0
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    denom = p.sum() + g.sum()
    dice = 2 * inter / denom if denom else 1.0
    iou = inter / union if union else 1.0
    return float(dice), float(iou)


def iou_matrix(pred, gt):
    """IoU[i, j] between gt object i+1 and pred object j+1 (labels made sequential)."""
    pred, n_pred = _sequential(pred)
    gt, n_gt = _sequential(gt)
    overlap = np.bincount(gt.ravel() * (n_pred + 1) + pred.ravel(),
                          minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)
    area_gt = overlap.sum(axis=1, keepdims=True)
    area_pred = overlap.sum(axis=0, keepdims=True)
    union = area_gt + area_pred - overlap
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, overlap / union, 0.0)
    return iou[1:, 1:], pred, gt


def match(iou, thr):
    """List of (gt_index, pred_index, iou) with iou >= thr, one-to-one (0-based)."""
    if iou.size == 0:
        return []
    rows, cols = linear_sum_assignment(-iou)
    return [(r, c, iou[r, c]) for r, c in zip(rows, cols) if iou[r, c] >= thr]


def instance_scores(pred, gt, thresholds=(0.5, 0.75)):
    iou, _, _ = iou_matrix(pred, gt)
    n_gt, n_pred = iou.shape
    out = dict(n_gt=n_gt, n_pred=n_pred, count_err=n_pred - n_gt)
    for thr in thresholds:
        tp = len(match(iou, thr))
        fp, fn = n_pred - tp, n_gt - tp
        denom = 2 * tp + fp + fn
        tag = f"{int(round(thr * 100))}"
        out[f"tp_{tag}"], out[f"fp_{tag}"], out[f"fn_{tag}"] = tp, fp, fn
        out[f"f1_{tag}"] = 2 * tp / denom if denom else 1.0
    return out


def morph_errors(pred, gt, thr=0.5):
    """One row per matched object: true value and pred - true error."""
    from skimage.measure import regionprops   # lazy: core metrics need only numpy/scipy

    iou, pred_s, gt_s = iou_matrix(pred, gt)
    pairs = match(iou, thr)
    if not pairs:
        return []
    gp = {r.label: r for r in regionprops(gt_s)}
    pp = {r.label: r for r in regionprops(pred_s)}
    rows = []
    for gi, pi, v in pairs:
        g, p = gp[gi + 1], pp[pi + 1]
        rows.append(dict(
            iou=float(v),
            area_true=float(g.area), area_err=float(p.area - g.area),
            area_rel_err=float((p.area - g.area) / g.area),
            ecc_true=float(g.eccentricity), ecc_err=float(p.eccentricity - g.eccentricity),
            solidity_true=float(g.solidity), solidity_err=float(p.solidity - g.solidity),
            centroid_err=float(np.hypot(*(np.subtract(p.centroid, g.centroid)))),
        ))
    return rows


def centroids(labels):
    labels, n = _sequential(labels)
    if n == 0:
        return np.zeros((0, 2))
    idx = np.indices(labels.shape).reshape(2, -1)
    lab = labels.ravel()
    counts = np.bincount(lab, minlength=n + 1)[1:]
    cy = np.bincount(lab, weights=idx[0], minlength=n + 1)[1:] / counts
    cx = np.bincount(lab, weights=idx[1], minlength=n + 1)[1:] / counts
    return np.stack([cy, cx], axis=1)


def nn_distance(labels):
    """Median distance from each object's centroid to its nearest neighbour (px)."""
    c = centroids(labels)
    if len(c) < 2:
        return float("nan")
    d, _ = cKDTree(c).query(c, k=2)
    return float(np.median(d[:, 1]))
