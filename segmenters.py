"""segmenters.py: the two segmenters we test. Both stay FIXED for the whole project.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

Each segmenter takes an image and returns a label image (0 = background,
1..N = one id per nucleus). Their parameters come from config.py and are the
same for every preprocessing condition.

classical(): a standard non-deep-learning pipeline:
    Gaussian smoothing -> Otsu threshold -> hole filling ->
    distance transform -> seeds at the distance peaks -> watershed.
    Adapted from the scikit-image gallery example "Watershed segmentation"
    (scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html).
    What we changed from the example: an Otsu threshold instead of a
    synthetic mask, hole filling, keeping unseeded blobs as their own objects,
    and removing tiny objects.
cellpose_seg(): the pretrained Cellpose "nuclei" model (Stringer et al. 2021;
    Pachitariu & Stringer 2022). Default settings, except a fixed diameter and
    the size floor (min_size, cellprob_threshold), chosen on the validation
    split. We ran Cellpose 3.1.1.3.

Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
from importlib.metadata import version

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, segmentation
from skimage.segmentation import relabel_sequential

import config


def _remove_small(labels, min_size):
    """Erase objects under min_size pixels, then renumber the rest 1..N."""
    sizes = np.bincount(labels.ravel())    # sizes[k] = pixel count of object k
    small = sizes < min_size
    small[0] = False                       # never "remove" the background
    labels = labels.copy()
    labels[small[labels]] = 0
    return relabel_sequential(labels)[0]


def classical(img, sigma=config.CLASSICAL["sigma"],
              min_distance=config.CLASSICAL["min_distance"],
              min_size=config.CLASSICAL["min_size"]):
    """Otsu threshold + distance-transform watershed. Returns int32 labels."""
    # 1. smooth first, so pixel noise doesn't turn into tiny foreground specks
    sm = filters.gaussian(img, sigma=sigma, preserve_range=True)
    # 2. Otsu picks one global threshold that best separates bright from dark
    fg = sm > filters.threshold_otsu(sm)
    fg = ndi.binary_fill_holes(fg)         # fill dark spots inside nuclei
    if not fg.any():
        return np.zeros(img.shape, np.int32)

    # 3. split touching nuclei. The distance transform is largest at the centre
    #    of each round blob, so its peaks make good seeds (one per nucleus).
    #    min_distance stops two seeds from landing in the same nucleus.
    dist = ndi.distance_transform_edt(fg)
    components = measure.label(fg)
    peaks = feature.peak_local_max(dist, min_distance=min_distance,
                                   labels=components, exclude_border=False)
    markers = np.zeros(fg.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # 4. watershed grows each seed outward. It fills from low to high, so we
    #    flip the distance map (-dist) to make the nucleus centres the lowest points.
    labels = segmentation.watershed(-dist, markers, mask=fg).astype(np.int32)

    # foreground components that received no seed would be dropped by the
    # watershed; keep each as one object instead
    leftover = measure.label(fg & (labels == 0))
    labels[leftover > 0] = leftover[leftover > 0] + labels.max()
    # 5. drop tiny objects (min_size px^2), which are almost always noise
    return _remove_small(labels, min_size).astype(np.int32)


# ---- Cellpose -------------------------------------------------------------
# Loading the model is slow, so we load it once on first use and keep it here.
_MODEL = None
CELLPOSE_VERSION = None


def _cellpose_model():
    """Load the pretrained Cellpose model the first time; reuse it after that."""
    global _MODEL, CELLPOSE_VERSION
    if _MODEL is None:
        from cellpose import models
        CELLPOSE_VERSION = version("cellpose")
        if int(CELLPOSE_VERSION.split(".")[0]) >= 4:
            # Cellpose-SAM: a single generalist model ("cpsam")
            _MODEL = models.CellposeModel(gpu=config.CELLPOSE_GPU)
        else:
            # Cellpose 3 (what we used): the pretrained model made for nuclei
            _MODEL = models.CellposeModel(gpu=config.CELLPOSE_GPU, model_type="nuclei")
    return _MODEL


def cellpose_seg(img, diameter=config.CELLPOSE_DIAMETER,
                 min_size=config.CELLPOSE_MIN_SIZE, cellprob_threshold=config.CELLPOSE_CELLPROB):
    """Run pretrained Cellpose on one image. Returns int32 labels.
    diameter is the expected nucleus size in pixels; Cellpose rescales the
    image internally so nuclei look the size its model was trained on."""
    model = _cellpose_model()
    kwargs = dict(diameter=diameter, min_size=min_size, cellprob_threshold=cellprob_threshold)
    if int(CELLPOSE_VERSION.split(".")[0]) < 4:
        kwargs["channels"] = [0, 0]          # grayscale input
    masks = model.eval(img, **kwargs)[0]     # all other settings left at defaults
    return np.asarray(masks, dtype=np.int32)


# Segmenter name -> function; run_experiments.py loops over this.
SEGMENTERS = {"classical": classical, "cellpose": cellpose_seg}
