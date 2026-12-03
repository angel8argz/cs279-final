"""Load BBBC039 image / ground-truth pairs.

Dataset: BBBC039v1, Caicedo et al. 2019, Broad Bioimage Benchmark Collection
(https://bbbc.broadinstitute.org/BBBC039). Cite it in References.
Uses tifffile and scikit-image (van der Walt et al. 2014) for I/O.
Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.

Mask decoding: the PNGs are RGBA "map-colored" label images. Only a few
values are used (1, 2, 3 in the red channel), assigned so that touching
nuclei get different values; each connected region of one value is one
nucleus (checked on the downloaded files: IXMtest_A09_s1 has 127 regions of
value 1 + 29 of value 2 = 156 nuclei). decode_mask labels the connected
regions of each value separately (8-connectivity, as skimage.measure.label
does in the dataset authors' own loader). check_data.py re-checks this.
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
    img = tifffile.imread(Path(config.IMAGE_DIR) / f"{image_id}.tif")
    if img.ndim == 3:                    # safety: keep the first channel only
        img = img[..., 0] if img.shape[-1] <= 4 else img[0]
    return img.astype(np.float32)        # keep raw intensity scale


def mask_values(m):
    """PNG array -> one integer per pixel from the RGB channels (alpha ignored)."""
    if m.ndim == 3:
        m = m[..., :3].astype(np.int64)
        return (m[..., 0] << 16) | (m[..., 1] << 8) | m[..., 2]
    return m.astype(np.int64)


def decode_mask(m):
    """PNG annotation array -> int32 instance labels (0 = background).
    Each connected region of one mask value becomes its own nucleus."""
    flat = mask_values(m)
    labels = np.zeros(flat.shape, np.int32)
    n = 0
    for v in np.unique(flat):
        if v == 0:
            continue
        lab, k = ndi.label(flat == v, structure=np.ones((3, 3)))
        labels[lab > 0] = lab[lab > 0] + n
        n += k
    return labels


def read_mask(image_id):
    return decode_mask(io.imread(Path(config.MASK_DIR) / f"{image_id}.png"))


def load_pairs(split=config.EVAL_SPLIT, n=None):
    """Yield (image_id, image float32, gt int32 labels)."""
    ids = split_ids(split)
    for image_id in ids[:n] if n else ids:
        yield image_id, read_image(image_id), read_mask(image_id)
