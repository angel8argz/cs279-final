"""OPTIONAL robustness experiment: synthetic degradations applied BEFORE
preprocessing, to test whether preprocessing matters more on harder images.

noise: additive Gaussian noise, sigma = 10% of the image's 1-99.8 percentile range.
illum: additive linear background ramp across the image width, amplitude 50%
       of that range (uneven illumination; hurts a single global threshold).

Seeded per image (config.SEED + image index), so every run sees the same noise.
Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.
"""
import numpy as np

import config

NOISE_FRAC = 0.10
ILLUM_FRAC = 0.50


def _range(img):
    lo, hi = np.percentile(img, [1, 99.8])
    return float(hi - lo)


def add_noise(img, rng):
    noisy = img + rng.normal(0.0, NOISE_FRAC * _range(img), img.shape)
    return np.clip(noisy, 0, None).astype(np.float32)


def add_illum(img, rng=None):
    ramp = np.linspace(0.0, 1.0, img.shape[1], dtype=np.float32)[None, :]
    return (img + ILLUM_FRAC * _range(img) * ramp).astype(np.float32)


DEGRADATIONS = {"noise": add_noise, "illum": add_illum}


def degrade(img, kind, image_index):
    rng = np.random.default_rng(config.SEED + image_index)
    return DEGRADATIONS[kind](img, rng)
