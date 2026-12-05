"""preprocessing.py: the 7 preprocessing conditions we compare.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

Each condition is one function that takes an image and returns an image
(float32, 2-D). The CONDITIONS dict at the bottom is what
run_experiments.py loops over:
    raw       no change; the baseline every other condition is compared to
    norm      stretch intensities so the 1st-99.8th percentiles span 0-1
    bgsub     subtract a heavily blurred copy of the image (background estimate)
    gauss     light Gaussian blur to reduce noise
    nlm       non-local means denoising
    rescale   shrink the image to half size
    combined  bgsub -> gauss -> norm, one after the other
The parameter values are in config.PREPROC.

rescale is the only one that changes the image size. run_experiments.py
resizes the predicted mask back to the ground-truth size (nearest neighbour)
before scoring.

Built on scikit-image (van der Walt et al. 2014): filters.gaussian,
restoration.denoise_nl_means / estimate_sigma, transform.rescale.
Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import numpy as np
from skimage import filters, restoration, transform

import config

P = config.PREPROC


def raw(img):
    """No preprocessing (the baseline)."""
    return img.astype(np.float32)


def percentile_norm(img, lo=P["norm_lo"], hi=P["norm_hi"]):
    """Map the lo-th percentile to 0 and the hi-th to 1, then clip. Using
    percentiles instead of min/max means a few very bright pixels don't
    squash everything else."""
    a, b = np.percentile(img, [lo, hi])
    # the 1e-8 avoids dividing by zero on a completely flat image
    return np.clip((img - a) / (b - a + 1e-8), 0, 1).astype(np.float32)


def bg_subtract(img, sigma=P["bg_sigma"]):
    """Subtract a heavily blurred copy (Gaussian background estimate)."""
    bg = filters.gaussian(img, sigma=sigma, preserve_range=True)
    # pixels darker than the background estimate would go negative; set them to 0
    return np.clip(img - bg, 0, None).astype(np.float32)


def denoise_gauss(img, sigma=P["gauss_sigma"]):
    """Small Gaussian blur (sigma = 1 px) to smooth out pixel noise."""
    return filters.gaussian(img, sigma=sigma, preserve_range=True).astype(np.float32)


def denoise_nlm(img, h_factor=P["nlm_h_factor"]):
    """Non-local means: averages each small patch with similar-looking patches
    nearby, so it removes noise but keeps edges sharper than a plain blur."""
    # estimate the noise level first, so the filter strength h adapts to each image
    sig = float(np.mean(restoration.estimate_sigma(img)))
    out = restoration.denoise_nl_means(img, h=h_factor * sig, sigma=sig,
                                       patch_size=5, patch_distance=6,
                                       fast_mode=True, preserve_range=True)
    return out.astype(np.float32)


def rescale(img, factor=P["rescale_factor"]):
    """Shrink the image (factor 0.5 = half the width and height). This mimics
    imaging at lower resolution, and it makes segmentation faster."""
    # anti_aliasing blurs a little before shrinking, so edges don't get jagged
    out = transform.rescale(img, factor, anti_aliasing=True, preserve_range=True)
    return out.astype(np.float32)


def combined(img):
    """Background subtraction -> Gaussian denoise -> percentile normalization."""
    return percentile_norm(denoise_gauss(bg_subtract(img)))


# Condition name -> function. This order is also the order of every table and figure.
CONDITIONS = {
    "raw": raw,
    "norm": percentile_norm,
    "bgsub": bg_subtract,
    "gauss": denoise_gauss,
    "nlm": denoise_nlm,
    "rescale": rescale,
    "combined": combined,
}
