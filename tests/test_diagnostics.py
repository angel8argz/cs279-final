"""test_diagnostics.py: checks diagnostics.classify(), which sorts every missed
nucleus into a reason (merged, outlined too poorly, not detected).

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

We hand-build one small image with one example of each outcome, so we know
exactly what the answer should be.

Run: pytest  (or: python tests/test_diagnostics.py)
Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import sys
from pathlib import Path

import numpy as np

# let the tests import our modules from the folder above
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics import OUTCOMES, classify  # noqa: E402


def test_classify_each_outcome():
    gt = np.zeros((60, 80), np.int32)
    pred = np.zeros_like(gt)
    gt[2:12, 2:12] = 1                           # found exactly
    pred[2:12, 2:12] = 1
    for k, c0 in enumerate((5, 15, 25), 2):      # three touching nuclei ...
        gt[20:30, c0:c0 + 10] = k
    pred[20:30, 5:35] = 2                        # ... drawn as one outline
    gt[40:50, 40:50] = 5
    pred[40:50, 40:43] = 3                       # 30% of nucleus 5: IoU 0.3
    gt[40:50, 60:70] = 6                         # no prediction at all

    objects, preds = classify(pred, gt)
    found, merged, poor, missed = OUTCOMES
    assert list(objects.area) == [100] * 6
    assert list(objects.outcome) == [found, merged, merged, merged, poor, missed]
    assert list(preds.matched) == [True, False, False]
    assert list(preds.gt_covered) == [1, 3, 1]


def test_classify_empty_prediction():
    gt = np.zeros((20, 20), np.int32)
    gt[2:8, 2:8] = 1
    objects, preds = classify(np.zeros_like(gt), gt)
    assert list(objects.outcome) == [OUTCOMES[3]] and len(preds) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
