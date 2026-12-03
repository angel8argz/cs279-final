"""The two FIXED segmenters. Parameters come from config.py and never change.

classical(): Gaussian smoothing -> Otsu threshold -> hole filling ->
    Euclidean distance transform -> peak_local_max seeds -> marker watershed.
    Standard scikit-image recipe, adapted from the scikit-image gallery example
    "Watershed segmentation" (scikit-image.org/docs/stable/auto_examples/
    segmentation/plot_watershed.html). Changes from the example: Otsu
    threshold instead of a synthetic mask, hole filling, unseeded components
    kept as their own objects, small-object removal.
cellpose_seg(): pretrained Cellpose model (Stringer et al. 2021; Pachitariu &
    Stringer 2022), default settings except a fixed diameter and the size
    floor (min_size, cellprob_threshold), chosen on the validation split.

Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.
"""
from importlib.metadata import version

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, segmentation
from skimage.segmentation import relabel_sequential

import config


def _remove_small(labels, min_size):
    sizes = np.bincount(labels.ravel())
    small = sizes < min_size
    small[0] = False
    labels = labels.copy()
    labels[small[labels]] = 0
    return relabel_sequential(labels)[0]


def classical(img, sigma=config.CLASSICAL["sigma"],
              min_distance=config.CLASSICAL["min_distance"],
              min_size=config.CLASSICAL["min_size"]):
    sm = filters.gaussian(img, sigma=sigma, preserve_range=True)
    fg = sm > filters.threshold_otsu(sm)
    fg = ndi.binary_fill_holes(fg)
    if not fg.any():
        return np.zeros(img.shape, np.int32)

    dist = ndi.distance_transform_edt(fg)
    components = measure.label(fg)
    peaks = feature.peak_local_max(dist, min_distance=min_distance,
                                   labels=components, exclude_border=False)
    markers = np.zeros(fg.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = segmentation.watershed(-dist, markers, mask=fg).astype(np.int32)

    # foreground components that received no seed would be dropped by the
    # watershed; keep each as one object instead
    leftover = measure.label(fg & (labels == 0))
    labels[leftover > 0] = leftover[leftover > 0] + labels.max()
    return _remove_small(labels, min_size).astype(np.int32)


# ---- Cellpose -------------------------------------------------------------
_MODEL = None
CELLPOSE_VERSION = None


def _cellpose_model():
    global _MODEL, CELLPOSE_VERSION
    if _MODEL is None:
        from cellpose import models
        CELLPOSE_VERSION = version("cellpose")
        if int(CELLPOSE_VERSION.split(".")[0]) >= 4:
            # Cellpose-SAM: a single generalist model ("cpsam")
            _MODEL = models.CellposeModel(gpu=config.CELLPOSE_GPU)
        else:
            _MODEL = models.CellposeModel(gpu=config.CELLPOSE_GPU, model_type="nuclei")
    return _MODEL


def cellpose_seg(img, diameter=config.CELLPOSE_DIAMETER,
                 min_size=config.CELLPOSE_MIN_SIZE, cellprob_threshold=config.CELLPOSE_CELLPROB):
    model = _cellpose_model()
    kwargs = dict(diameter=diameter, min_size=min_size, cellprob_threshold=cellprob_threshold)
    if int(CELLPOSE_VERSION.split(".")[0]) < 4:
        kwargs["channels"] = [0, 0]          # grayscale input
    masks = model.eval(img, **kwargs)[0]     # all other settings left at defaults
    return np.asarray(masks, dtype=np.int32)


SEGMENTERS = {"classical": classical, "cellpose": cellpose_seg}
