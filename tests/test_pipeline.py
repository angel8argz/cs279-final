"""test_pipeline.py: checks for preprocessing.py and the classical segmenter.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

Uses a fake image (six bright disks on a noisy background), so it needs
scikit-image but not Cellpose or the dataset, and runs in a few seconds.
The point: if the classical method can't find six clean, separate disks,
something is broken before we even look at real data.

Run: pytest
Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import sys
from pathlib import Path

import numpy as np

# let the tests import our modules from the folder above
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import instance_scores  # noqa: E402
from preprocessing import CONDITIONS  # noqa: E402
from run_experiments import to_gt_shape  # noqa: E402
from segmenters import classical  # noqa: E402


def synthetic(seed=0):
    """Six separated disks (r = 12) on a noisy background, plus the true labels."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:200, :260]
    gt = np.zeros((200, 260), np.int32)
    centers = [(40, 40), (40, 130), (40, 220), (150, 40), (150, 130), (150, 220)]
    for k, (cy, cx) in enumerate(centers, 1):
        gt[(yy - cy) ** 2 + (xx - cx) ** 2 <= 12 ** 2] = k
    img = 200 + 1000 * (gt > 0) + rng.normal(0, 40, gt.shape)
    return img.astype(np.float32), gt


def test_every_condition_returns_finite_2d():
    img, _ = synthetic()
    for name, fn in CONDITIONS.items():
        out = fn(img)
        assert out.ndim == 2 and np.isfinite(out).all(), name


def test_rescale_mask_returns_to_gt_shape():
    img, gt = synthetic()
    small = CONDITIONS["rescale"](img)
    assert small.shape == (100, 130)
    back = to_gt_shape(classical(small), gt.shape)
    assert back.shape == gt.shape


def test_classical_finds_separated_disks():
    img, gt = synthetic()
    s = instance_scores(classical(img), gt)
    assert s["n_pred"] == 6 and s["f1_50"] == 1.0
