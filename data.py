"""data.py: loads the BBBC039 images and their ground-truth (answer key) masks.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

Dataset: BBBC039v1 (Caicedo et al. 2019), from the Broad Bioimage Benchmark
Collection: https://bbbc.broadinstitute.org/BBBC039
Images are read with tifffile, masks with scikit-image (van der Walt et al. 2014).

The masks were the tricky part. Each PNG is a "map-colored" label image: it
uses only a few values (1, 2, 3 in the red channel), chosen so that touching
nuclei get different values. So one value is NOT one nucleus. Each connected
blob of one value is one nucleus. Our first version got this wrong and found
only 2-3 "nuclei" per image. decode_mask() labels the blobs of each value
separately (8-connectivity, like the dataset authors' own loader). Example:
IXMtest_A09_s1 has 127 blobs of value 1 + 29 of value 2 = 156 nuclei.
check_data.py re-checks this.

Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage import io

import config


def split_ids(split=config.EVAL_SPLIT):
    """Image ids (file stems) listed in metadata/<split>.txt, in file order."""
    path = Path(config.META_DIR) / f"{split}.txt"
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    return [Path(ln).stem for ln in lines]


def read_image(image_id):
    """One 16-bit Hoechst image as float32. We do not rescale the intensities
    here, because changing them is the job of the preprocessing conditions."""
    img = tifffile.imread(Path(config.IMAGE_DIR) / f"{image_id}.tif")
    if img.ndim == 3:                    # safety: keep the first channel only
        img = img[..., 0] if img.shape[-1] <= 4 else img[0]
    return img.astype(np.float32)        # keep raw intensity scale


def mask_values(m):
    """PNG array -> one integer per pixel from the RGB channels (alpha ignored)."""
    if m.ndim == 3:
        # pack R, G, B into one number so that each distinct color gets its own value
        m = m[..., :3].astype(np.int64)
        return (m[..., 0] << 16) | (m[..., 1] << 8) | m[..., 2]
    return m.astype(np.int64)


def decode_mask(m):
    """PNG annotation array -> int32 instance labels (0 = background).
    Each connected region of one mask value becomes its own nucleus."""
    flat = mask_values(m)
    labels = np.zeros(flat.shape, np.int32)
    n = 0                                # nuclei labeled so far
    for v in np.unique(flat):
        if v == 0:                       # 0 is background
            continue
        # find the separate blobs of this value; the 3x3 structure means
        # diagonal pixels count as touching (8-connectivity)
        lab, k = ndi.label(flat == v, structure=np.ones((3, 3)))
        labels[lab > 0] = lab[lab > 0] + n   # shift by n so ids never repeat
        n += k
    return labels


def read_mask(image_id):
    """Ground-truth labels for one image (0 = background, 1..N = nuclei)."""
    return decode_mask(io.imread(Path(config.MASK_DIR) / f"{image_id}.png"))


def load_pairs(split=config.EVAL_SPLIT, n=None):
    """Yield (image_id, image float32, gt int32 labels)."""
    ids = split_ids(split)
    for image_id in ids[:n] if n else ids:
        yield image_id, read_image(image_id), read_mask(image_id)
