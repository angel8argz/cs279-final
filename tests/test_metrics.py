"""test_metrics.py: sanity checks for metrics.py.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

Every test builds a tiny label image out of squares, where we can work out
the right answer by hand (for example, a 10x10 square shifted 2 px has
IoU 80/120). If the scoring code is wrong, every result in the project is
wrong, so we wanted these checked before trusting any numbers.

Run: pytest  (or: python tests/test_metrics.py)
Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import sys
from pathlib import Path

import numpy as np

# let the tests import our modules from the folder above
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import (dice_iou, drop_small, gt_match_flags, instance_scores,  # noqa: E402
                     iou_matrix, nn_distance)


def square(shape, r0, c0, size, label=1, out=None):
    """Draw a size x size square with value label (on a new image, or on out)."""
    out = np.zeros(shape, np.int32) if out is None else out
    out[r0:r0 + size, c0:c0 + size] = label
    return out


def test_identical_masks_score_perfectly():
    gt = square((50, 50), 5, 5, 10, 1)
    square((50, 50), 30, 30, 10, 2, gt)
    s = instance_scores(gt.copy(), gt)
    assert s["f1_50"] == 1.0 and s["f1_75"] == 1.0 and s["count_err"] == 0
    assert dice_iou(gt, gt) == (1.0, 1.0)


def test_label_values_do_not_matter():
    gt = square((50, 50), 5, 5, 10, 1)
    pred = square((50, 50), 5, 5, 10, 77)
    assert instance_scores(pred, gt)["f1_75"] == 1.0


def test_shifted_square_has_expected_iou():
    gt = square((40, 40), 10, 10, 10)
    pred = square((40, 40), 10, 12, 10)          # shift 2 px: overlap 80, union 120
    iou, _, _ = iou_matrix(pred, gt)
    assert np.isclose(iou[0, 0], 80 / 120)
    s = instance_scores(pred, gt)
    assert s["f1_50"] == 1.0 and s["f1_75"] == 0.0


def test_split_object():
    gt = square((30, 30), 5, 5, 10)
    pred = np.zeros_like(gt)
    pred[5:15, 5:8] = 1                          # 30% of the nucleus
    pred[5:15, 8:15] = 2                         # 70% of the nucleus
    s = instance_scores(pred, gt)
    assert (s["tp_50"], s["fp_50"], s["fn_50"]) == (1, 1, 0)
    assert np.isclose(s["f1_50"], 2 / 3)
    assert (s["tp_75"], s["fp_75"], s["fn_75"]) == (0, 2, 1) and s["f1_75"] == 0.0


def test_merged_objects():
    gt = np.zeros((30, 40), np.int32)
    for k, c0 in enumerate((5, 15, 25), 1):      # three touching nuclei
        square(gt.shape, 5, c0, 10, k, gt)
    pred = (gt > 0).astype(np.int32)             # merged into one: each IoU = 1/3
    s = instance_scores(pred, gt)
    assert (s["tp_50"], s["fp_50"], s["fn_50"]) == (0, 1, 3)
    assert dice_iou(pred, gt) == (1.0, 1.0)      # Dice cannot see the merge


def test_empty_prediction():
    gt = square((20, 20), 2, 2, 5)
    s = instance_scores(np.zeros_like(gt), gt)
    assert s["f1_50"] == 0.0 and s["count_err"] == -1


def test_drop_small_removes_only_small_objects():
    lab = square((40, 40), 2, 2, 10, 5)          # 100 px
    square((40, 40), 20, 20, 3, 9, lab)          # 9 px
    out = drop_small(lab, 30)
    assert out.max() == 1 and (out > 0).sum() == 100
    assert drop_small(lab, 0) is not None and (drop_small(lab, 0) > 0).sum() == 109


def test_gt_match_flags():
    gt = square((40, 40), 2, 2, 10, 1)
    square((40, 40), 20, 20, 10, 2, gt)
    pred = square((40, 40), 2, 2, 10, 1)         # finds only the first nucleus
    areas, hit = gt_match_flags(pred, gt, 0.5)
    assert list(areas) == [100, 100] and list(hit) == [True, False]


def test_nn_distance():
    lab = np.zeros((40, 40), np.int32)
    lab[5, 5], lab[5, 15], lab[30, 30] = 1, 2, 3  # nearest distances 10, 10, ~29.2
    assert np.isclose(nn_distance(lab), 10.0)


# lets us run the tests without pytest
if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
