# CS 279 Final Project: Effect of Preprocessing on Nuclear Segmentation

Theresa Jiao (tjiao) and Angel Ochoa Rodriguez (angel8a).
Due **Fri Dec 4, 2026, 11:59 PM** on Gradescope. No late days.
Submit `writeup.pdf` and `code.zip`, and tag both members.

## The question

Does cleaning up a fluorescence microscope image before segmenting it change how
well nuclei are found and measured?

Biologists often preprocess images out of habit. If a step quietly shrinks
nuclei or merges neighbours, every measurement made afterwards inherits that
error. The two segmenters may react differently:
- The threshold-based classical method should be sensitive to uneven background.
- Cellpose normalizes its input and was trained on varied images, so it may
  barely react.

A null result ("preprocessing didn't help Cellpose") is fine if it is explained.

## Setup

- **Data:** BBBC039v1 (U2OS cells, Hoechst DNA stain), the 50 images in the
  official test split. Every image has hand-drawn nucleus masks as ground truth.
  The training split is used only to set the Cellpose diameter.
- **Segmenters (frozen):**
  1. Classical: Gaussian smooth, Otsu threshold, distance transform, watershed.
  2. Cellpose: pretrained `nuclei` model, default settings plus a fixed diameter.
- **Preprocessing conditions (7):** `raw`, `norm` (percentile normalization),
  `bgsub` (Gaussian background subtraction), `gauss` (Gaussian denoise),
  `nlm` (non-local means), `rescale` (0.5×), `combined` (bgsub, then gauss,
  then norm).
- **Grid:** 50 images × 7 conditions × 2 segmenters.
- **Optional:** synthetic noise or uneven illumination added before
  preprocessing (`--degrade`). This is the first thing to cut if time runs short.

## What gets measured

1. **Detection:** Dice and IoU (foreground overlap), and instance F1 at IoU 0.5
   and 0.75. F1 catches merges and splits that Dice misses.
2. **Morphology of matched nuclei:** area, eccentricity, and solidity error
   (predicted minus true), and centroid displacement.
3. **Spatial organization:** median nearest-neighbour distance between nuclei,
   predicted vs. true. This is the link to the class theme.
4. **Statistics:** Wilcoxon signed-rank test of each condition vs. raw on
   per-image scores, Holm-corrected within each segmenter × metric. Report
   median differences, not only p-values.

## Code layout

| File | Role |
|---|---|
| `config.py` | Paths, image subset, and all frozen parameters |
| `data.py` | BBBC039 loading; each distinct PNG color becomes one instance label |
| `preprocessing.py` | The 7 conditions (`CONDITIONS` dict) |
| `segmenters.py` | `classical()` and `cellpose_seg()`; works with Cellpose 3 and 4 |
| `metrics.py` | Dice/IoU, Hungarian matching, F1, morphology, nearest-neighbour distance |
| `run_experiments.py` | Runs the grid and writes `results/results.csv` and `results/morph.csv` |
| `analyze.py` | Builds `tables/` and `figures/` from the CSVs; never re-segments |
| `degrade.py` | Optional synthetic degradations |
| `check_data.py` | One-time dataset check; prints the diameter for `config.py` |
| `tests/` | Unit tests on synthetic images |
| `make_zip.sh` | Builds `code.zip` for Gradescope |

## Commands

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
pytest
python check_data.py                               # then set CELLPOSE_DIAMETER in config.py
python run_experiments.py --n 3 --conditions raw   # smoke test; writes *_partial.csv
python run_experiments.py                          # full grid
python analyze.py
sh make_zip.sh
```

The data download commands are in `README.txt`. Files go in `data/raw/`
(images/, masks/, metadata/). Predicted masks are cached in `results/masks/`,
so runs can resume; `--force` recomputes them.

## Rules

- **Segmenter parameters never change between conditions.** Only the
  preprocessing varies. On `rescale`, Cellpose is still told the full-size
  diameter. That is deliberate.
- Masks predicted on rescaled images are resized back to the ground-truth
  shape with nearest-neighbour interpolation before scoring.
- Score everything against ground truth, not only against raw.
- **The report prose must be written by Theresa and Angel.** Claude may plan,
  write and debug code, check logic, and explain results. Claude must not
  draft report text.
- Every code file has a header citing its libraries and noting AI assistance.
  The report needs an AI Use section.
- Cite in Methods and References: BBBC039 (Caicedo et al. 2019; Ljosa et al.
  2012), Cellpose (Stringer et al. 2021; Pachitariu & Stringer 2022),
  scikit-image (van der Walt et al. 2014), and the scikit-image watershed
  gallery example the classical pipeline adapts.

## Report requirements (from the handout)

- 3–5 pages, 12-pt, double-spaced, 1-inch margins. Figures, tables,
  references, and contributions don't count toward the limit.
- Sections: Introduction, Background, Methods, Results and Analysis,
  Contributions, References, AI Use.
- Results must cover: what the software does and how, why it was chosen,
  whether the results are physically reasonable, what was learned, and next
  steps.

## Things to check when interpreting

- Cellpose's `nuclei` training set may overlap with BBBC039. Check the Cellpose
  paper before reading too much into its scores.
- Percentile normalization shouldn't change Otsu's threshold result, and
  Cellpose normalizes internally. Expect little effect from `norm` for either
  segmenter.
- Check that areas are plausible and that smoothing doesn't cause systematic
  shrinkage.

## Status (as of Dec 2, 2026)

- All code is written. The metric tests pass, and `analyze.py` was checked on
  made-up data.
- Not yet done: installing the environment, downloading BBBC039, running
  `check_data.py`, the real runs, and the overlay figures.
- `data.decode_mask` is based on remembered BBBC039 mask encoding, so confirm
  it with `check_data.py` first.
