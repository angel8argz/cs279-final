"""Paths, image subset, and FROZEN parameters for every experiment.

CS 279 final project (Theresa Jiao, Angel Ochoa Rodriguez).
Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team;
see the report's AI Use section.

Rule: nothing in SEGMENTER PARAMETERS may change between preprocessing
conditions. Only the preprocessing step varies.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---- data (BBBC039, Broad Bioimage Benchmark Collection) -------------------
DATA_RAW = ROOT / "data" / "raw"          # unzip images.zip, masks.zip, metadata.zip here
IMAGE_DIR = DATA_RAW / "images"           # 16-bit .tif, Hoechst (DNA) channel
MASK_DIR = DATA_RAW / "masks"             # .png instance annotations
META_DIR = DATA_RAW / "metadata"          # training.txt / validation.txt / test.txt

EVAL_SPLIT = "test"       # 50 images; the evaluation subset
CALIB_SPLIT = "training"  # used ONLY to pick the Cellpose diameter (check_data.py)
TUNE_SPLIT = "validation" # used ONLY to choose the size floors below (tune.py)

# ---- outputs --------------------------------------------------------------
RESULTS_DIR = ROOT / "results"
MASK_CACHE = RESULTS_DIR / "masks"        # cached predicted masks (.npz) -> resumable
FIG_DIR = ROOT / "figures"
TABLE_DIR = ROOT / "tables"

SEED = 279

# ---- SEGMENTER PARAMETERS (frozen) ----------------------------------------
# Classical: Gaussian smooth -> Otsu -> distance transform -> watershed.
CLASSICAL = dict(
    sigma=2.0,          # pre-threshold smoothing (px)
    min_distance=7,     # min separation between watershed seeds (px)
    min_size=30,        # drop objects smaller than this (px^2) after watershed.
                        #   tune.py (validation split, Dec 2): 30 beat 20/10/5/0 on
                        #   F1@0.5, so it is kept. See CHANGES.md.
)

# Cellpose: pretrained model, defaults except a fixed diameter and the size floor.
# Set CELLPOSE_DIAMETER from the median GT diameter on the TRAINING split
# (python check_data.py prints it), never from the test images.
CELLPOSE_DIAMETER = 28.3  # median GT diameter, training split (check_data.py, Dec 2)
CELLPOSE_MIN_SIZE = 15    # drop masks smaller than this (px^2); Cellpose default 15
CELLPOSE_CELLPROB = 0.0   # cell-probability threshold; Cellpose default 0
# tune.py (validation split, Dec 2) tried min_size 15/8/0 x cellprob 0/-1/-2/-3:
# the defaults scored best on F1@0.5, so they are kept. See CHANGES.md.
CELLPOSE_GPU = False      # CPU keeps runs reproducible; set True to try Apple MPS / CUDA


def seg_params_tag(seg):
    """Short string naming a segmenter's settings. Cached masks live in a folder
    with this name, so changing any setting never reuses masks made with old ones."""
    if seg == "classical":
        c = CLASSICAL
        return f"s{c['sigma']}_d{c['min_distance']}_m{c['min_size']}"
    return f"d{CELLPOSE_DIAMETER}_m{CELLPOSE_MIN_SIZE}_p{CELLPOSE_CELLPROB}"


def mask_path(tag, seg, cond, image_id):
    """Cache file for one predicted mask (tag = "clean" or a degradation name)."""
    return MASK_CACHE / tag / seg / seg_params_tag(seg) / cond / f"{image_id}.npz"

# ---- PREPROCESSING PARAMETERS ---------------------------------------------
PREPROC = dict(
    norm_lo=1.0, norm_hi=99.8,     # percentile normalization
    bg_sigma=50.0,                 # Gaussian background estimate (px), >> nucleus size
    gauss_sigma=1.0,               # Gaussian denoising (px)
    nlm_h_factor=0.8,              # NLM strength = factor * estimated noise sigma
    rescale_factor=0.5,            # spatial downsampling
)

# ---- evaluation -----------------------------------------------------------
IOU_THRESHOLDS = (0.5, 0.75)       # instance F1 reported at these
MORPH_IOU = 0.5                    # objects matched at this IoU feed morphology errors
# Size-filtered scoring (sensitivity analysis): `run_experiments.py --min-area 30`
# drops objects smaller than this from BOTH ground truth and predictions before
# scoring. 30 px^2 is < 5% of a typical nucleus (~690 px^2); fixed before
# looking at its effect on results.
EVAL_MIN_AREA = 30
MISS_SIZE_BINS = (0, 30, 100, 300)  # GT area bins (px^2) for the misses-by-size table
