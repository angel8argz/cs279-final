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
    min_size=30,        # drop objects smaller than this (px^2) after watershed
)

# Cellpose: pretrained model, defaults except a fixed diameter.
# Set CELLPOSE_DIAMETER from the median GT diameter on the TRAINING split
# (python check_data.py prints it), never from the test images.
CELLPOSE_DIAMETER = 28.3  # median GT diameter, training split (check_data.py, Dec 2)
CELLPOSE_GPU = False      # CPU keeps runs reproducible; set True to try Apple MPS / CUDA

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
