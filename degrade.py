"""degrade.py: OPTIONAL robustness experiment that makes the images worse on purpose.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

Idea: the BBBC039 images are already clean, so preprocessing may have little
to fix. These degradations are applied BEFORE preprocessing, to test whether
preprocessing matters more on harder images. This is not part of our main
results; it only runs with `python run_experiments.py --degrade noise|illum`.

noise: additive Gaussian noise, sigma = 10% of the image's 1-99.8 percentile range.
illum: additive linear background ramp across the image width, amplitude 50%
       of that range (uneven illumination; hurts a single global threshold).

Seeded per image (config.SEED + image index), so every run sees the same noise.
Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import numpy as np

import config

NOISE_FRAC = 0.10
ILLUM_FRAC = 0.50


def _range(img):
    """Brightness range of the image (1st to 99.8th percentile), so the amount
    of degradation scales with how bright each image is."""
    lo, hi = np.percentile(img, [1, 99.8])
    return float(hi - lo)


def add_noise(img, rng):
    noisy = img + rng.normal(0.0, NOISE_FRAC * _range(img), img.shape)
    return np.clip(noisy, 0, None).astype(np.float32)


def add_illum(img, rng=None):
    # ramp goes from 0 at the left edge to 1 at the right edge (rng is unused;
    # it is only there so both functions take the same arguments)
    ramp = np.linspace(0.0, 1.0, img.shape[1], dtype=np.float32)[None, :]
    return (img + ILLUM_FRAC * _range(img) * ramp).astype(np.float32)


DEGRADATIONS = {"noise": add_noise, "illum": add_illum}


def degrade(img, kind, image_index):
    """Apply one degradation ("noise" or "illum") to image number image_index."""
    rng = np.random.default_rng(config.SEED + image_index)
    return DEGRADATIONS[kind](img, rng)
