CS 279 Final Project: Effect of preprocessing on nuclear segmentation
Theresa Jiao (tjiao), Angel Ochoa Rodriguez (angel8a)

What this code does
-------------------
Takes 50 fluorescence images of U2OS nuclei (BBBC039 test split) and applies 7
preprocessing conditions to each: raw, percentile normalization, Gaussian
background subtraction, Gaussian denoising, non-local-means denoising, 0.5x
rescaling, and a combined pipeline. Each preprocessed image is segmented by two
fixed segmenters (classical Otsu + watershed, and pretrained Cellpose), and the
result is scored against the ground-truth masks: Dice/IoU, instance F1 at IoU
0.5 and 0.75, object counts, per-nucleus morphology errors (area, eccentricity,
solidity, centroid position), and the nearest-neighbour distance between nuclei.
Segmenter parameters are frozen in config.py. Only the preprocessing changes.

Setup (Python 3.11; tested layout uses uv, plain venv + pip also works)
-----------------------------------------------------------------------
  cd final_project
  uv venv --python 3.11 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  source .venv/bin/activate
  uv pip freeze > requirements-lock.txt      # record exact versions used

Data (BBBC039v1, ~81 MB download, ~140 MB unzipped; not in code.zip)
--------------------------------------------------------------------
Dataset page: https://bbbc.broadinstitute.org/BBBC039
  mkdir -p data/raw && cd data/raw
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/images.zip
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/masks.zip
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/metadata.zip
  unzip -q images.zip && unzip -q masks.zip && unzip -q metadata.zip
  cd ../..
Expected layout: data/raw/images/*.tif, data/raw/masks/*.png,
data/raw/metadata/{training,validation,test}.txt

Run, in order
-------------
  pytest                                   # metric + pipeline sanity tests
  python check_data.py                     # confirms mask decoding, prints
                                           #   nucleus diameter -> set
                                           #   CELLPOSE_DIAMETER in config.py
  python tune.py                           # OPTIONAL: re-derive the size floors
                                           #   on the validation split (~6 min);
                                           #   chosen values are already in config.py
  python run_experiments.py --n 3 --conditions raw   # smoke test + timing
                                           #   (writes results_partial.csv)
  python run_experiments.py                # full grid -> results/results.csv,
                                           #   results/morph.csv, results/objects.csv
  python run_experiments.py --min-area 30  # size-filtered re-scoring of the same
                                           #   masks -> results/*_min30.csv
  python analyze.py                        # tables/ and figures/
  python analyze.py --suffix _min30        # same tables/figures, size-filtered
  python diagnostics.py all                # follow-ups: Cellpose vs classical
                                           #   paired test, spacing breakdown, and
                                           #   the two hardest images in detail
                                           #   (needs run_experiments.py first)
  python paper_figures.py                  # report-sized figures and tables
                                           #   (needs analyze.py and diagnostics.py)
Optional robustness experiment (synthetic degradation, then re-analyze):
  python run_experiments.py --degrade noise
  python run_experiments.py --degrade illum
  python analyze.py
Package for submission:
  sh make_zip.sh

Predicted masks are cached in results/masks/, in a folder named after the
segmenter settings, so an interrupted run resumes where it stopped and a
settings change never reuses old masks. Use --force to recompute. analyze.py
reads only the CSVs and cached masks and never re-segments.

What changed between versions, and why, is in CHANGES.md.

Files
-----
  config.py           paths, image subset, all frozen parameters
  data.py             BBBC039 loading and mask decoding
  preprocessing.py    the 7 conditions
  segmenters.py       classical watershed and Cellpose wrappers
  metrics.py          Dice/IoU, matching, F1, morphology, nearest-neighbour distance
  run_experiments.py  the experiment grid
  analyze.py          summary/stats tables, figures, overlays
  diagnostics.py      tool-vs-tool test, spacing breakdown, single-image inspection
  paper_figures.py    example figure, A12_s7 figure, and two summary tables for the report
  degrade.py          optional synthetic noise / uneven illumination
  check_data.py       one-time dataset check
  tune.py             chooses the size floors on the validation split
  CHANGES.md          what changed between versions, and why
  tests/              unit tests on synthetic images

Software and data credits
-------------------------
  BBBC039v1: Caicedo et al., "Evaluation of Deep Learning Strategies for
    Nucleus Segmentation in Fluorescence Images", Cytometry A 2019; via the
    Broad Bioimage Benchmark Collection (Ljosa et al., Nature Methods 2012).
  Cellpose: Stringer et al., Nature Methods 2021; Pachitariu & Stringer,
    Nature Methods 2022.
  scikit-image: van der Walt et al., PeerJ 2014. The classical pipeline
    adapts the scikit-image gallery example "Watershed segmentation".
  SciPy, NumPy, pandas, statsmodels, matplotlib, seaborn.
  Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.
