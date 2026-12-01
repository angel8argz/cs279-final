"""Preprocessing conditions. One function per condition, image in -> image out.

Built on scikit-image (van der Walt et al. 2014): filters.gaussian,
restoration.denoise_nl_means / estimate_sigma, transform.rescale.
Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.

All functions take and return float32 2-D arrays. `rescale` changes the image
shape; run_experiments.py resizes the predicted mask back to the GT shape
(nearest neighbour) before scoring.
"""
import numpy as np
from skimage import filters, restoration, transform

import config

P = config.PREPROC


def raw(img):
    return img.astype(np.float32)


def percentile_norm(img, lo=P["norm_lo"], hi=P["norm_hi"]):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-8), 0, 1).astype(np.float32)


def bg_subtract(img, sigma=P["bg_sigma"]):
    """Subtract a heavily blurred copy (Gaussian background estimate)."""
    bg = filters.gaussian(img, sigma=sigma, preserve_range=True)
    return np.clip(img - bg, 0, None).astype(np.float32)


def denoise_gauss(img, sigma=P["gauss_sigma"]):
    return filters.gaussian(img, sigma=sigma, preserve_range=True).astype(np.float32)


def denoise_nlm(img, h_factor=P["nlm_h_factor"]):
    sig = float(np.mean(restoration.estimate_sigma(img)))
    out = restoration.denoise_nl_means(img, h=h_factor * sig, sigma=sig,
                                       patch_size=5, patch_distance=6,
                                       fast_mode=True, preserve_range=True)
    return out.astype(np.float32)


def rescale(img, factor=P["rescale_factor"]):
    out = transform.rescale(img, factor, anti_aliasing=True, preserve_range=True)
    return out.astype(np.float32)


def combined(img):
    """Background subtraction -> Gaussian denoise -> percentile normalization."""
    return percentile_norm(denoise_gauss(bg_subtract(img)))


CONDITIONS = {
    "raw": raw,
    "norm": percentile_norm,
    "bgsub": bg_subtract,
    "gauss": denoise_gauss,
    "nlm": denoise_nlm,
    "rescale": rescale,
    "combined": combined,
}
