"""Load BBBC039 image / ground-truth pairs.

Dataset: BBBC039v1, Caicedo et al. 2019, Broad Bioimage Benchmark Collection
(https://bbbc.broadinstitute.org/BBBC039). Cite it in References.
Uses tifffile and scikit-image (van der Walt et al. 2014) for I/O.
Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.

Mask decoding: each annotated nucleus has its own color/value in the PNG.
We turn every distinct non-zero RGB color into one instance label. Run
check_data.py once after downloading to confirm this matches the files.
"""
from pathlib import Path

import numpy as np
import tifffile
from skimage import io
from skimage.segmentation import relabel_sequential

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


def decode_mask(m):
    """PNG annotation array -> int32 instance labels (0 = background)."""
    if m.ndim == 3:
        m = m[..., :3].astype(np.int64)
        flat = (m[..., 0] << 16) | (m[..., 1] << 8) | m[..., 2]
    else:
        flat = m.astype(np.int64)
    labels, _, _ = relabel_sequential(flat)
    return labels.astype(np.int32)


def read_mask(image_id):
    return decode_mask(io.imread(Path(config.MASK_DIR) / f"{image_id}.png"))


def load_pairs(split=config.EVAL_SPLIT, n=None):
    """Yield (image_id, image float32, gt int32 labels)."""
    ids = split_ids(split)
    for image_id in ids[:n] if n else ids:
        yield image_id, read_image(image_id), read_mask(image_id)
