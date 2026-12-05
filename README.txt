CS 279 Final Project, Autumn 2026
Effect of Image Preprocessing on Segmentation Accuracy in Fluorescence
Microscopy Images of Cells
Theresa Jiao (tjiao), Angel Ochoa Rodriguez (angel8a)

What we did
-----------
We wanted to find out whether common preprocessing steps actually help
nucleus segmentation. We took the 50 test images from BBBC039 (U2OS cells,
nuclei stained with Hoechst) and ran each one through 7 preprocessing
conditions:
  raw (no change), percentile normalization, Gaussian background
  subtraction, Gaussian denoising, non-local means denoising, 0.5x
  rescaling, and a combined pipeline (background subtraction, then
  denoising, then normalization).
Then we segmented every preprocessed image with two segmenters, a classical
one (Otsu threshold + watershed) and pretrained Cellpose, and scored each
result against the ground-truth masks.

The main rule we followed: the segmenter settings are frozen in config.py
and never change between conditions. Only the preprocessing changes, so any
difference in the scores comes from the preprocessing.

What we measured: Dice/IoU, instance F1 at IoU 0.5 and 0.75, object counts,
per-nucleus shape errors (area, eccentricity, solidity, centroid position),
and the nearest-neighbour distance between nuclei.

Setting up (Python 3.11)
------------------------
We used uv, but a plain venv + pip works too.
  cd final_project
  uv venv --python 3.11 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  source .venv/bin/activate
  uv pip freeze > requirements-lock.txt      # records the exact versions used

Cellpose pulls in PyTorch, so the environment ends up around 1 GB.

Getting the data
----------------
The dataset isn't in the repo or in code.zip. It's about 81 MB to download
and 140 MB unzipped. You can get it from the Broad Bioimage Benchmark
Collection (dataset page: https://bbbc.broadinstitute.org/BBBC039):
  mkdir -p data/raw && cd data/raw
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/images.zip
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/masks.zip
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/metadata.zip
  unzip -q images.zip && unzip -q masks.zip && unzip -q metadata.zip
  cd ../..
When you're done you should have data/raw/images/*.tif,
data/raw/masks/*.png and data/raw/metadata/{training,validation,test}.txt.
(The same steps are in data_readme/README.txt.)

Running everything, in order
----------------------------
  pytest                                   # quick checks on tiny fake images
                                           #   (a few seconds; no data needed)
  python check_data.py                     # checks the masks decode correctly and
                                           #   prints the median nucleus diameter,
                                           #   which goes in config.CELLPOSE_DIAMETER
  python tune.py                           # OPTIONAL (~6 min): redoes our size-floor
                                           #   tuning on the validation images; the
                                           #   values we picked are already in config.py
  python run_experiments.py --n 3 --conditions raw   # quick test run on 3 images
                                           #   (writes results_partial.csv)
  python run_experiments.py                # the full experiment -> results/results.csv,
                                           #   results/morph.csv, results/objects.csv
  python run_experiments.py --min-area 30  # same masks, scored without objects under
                                           #   30 px^2 -> results/*_min30.csv
  python analyze.py                        # makes tables/ and figures/
  python analyze.py --suffix _min30        # same tables and figures for the _min30 run
  python diagnostics.py all                # our follow-up checks: Cellpose vs classical
                                           #   test, spacing breakdown, and a close look
                                           #   at our two hardest images
                                           #   (needs run_experiments.py first)
  python paper_figures.py                  # the figures and tables for our report
                                           #   (needs analyze.py and diagnostics.py)
Optional robustness experiment (we made the images worse on purpose; not
part of our main results):
  python run_experiments.py --degrade noise
  python run_experiments.py --degrade illum
  python analyze.py
Making the zip for Gradescope:
  sh make_zip.sh

What's already in the repo
--------------------------
You don't need to rerun anything to see our results:
  results/   the result CSVs and run logs
  tables/    every table, as CSV and Markdown
  figures/   every figure, as PNG and PDF

About the mask cache: run_experiments.py saves every predicted mask in
results/masks/, in a folder named after the segmenter settings. That way an
interrupted run picks up where it stopped, and changing a setting never
reuses old masks. Add --force to recompute everything. analyze.py only reads
the CSVs and cached masks, so it never re-segments. The cache isn't in the
repo, so on a fresh copy run run_experiments.py before diagnostics.py or
paper_figures.py.

Files
-----
  config.py           paths, which images to use, and all the frozen parameters
  data.py             loads BBBC039 and decodes the masks
  preprocessing.py    the 7 preprocessing conditions
  segmenters.py       the classical watershed and Cellpose
  metrics.py          Dice/IoU, object matching, F1, shape errors, nearest-neighbour distance
  run_experiments.py  runs every image x condition x segmenter
  analyze.py          summary and statistics tables, figures, overlays
  diagnostics.py      Cellpose vs classical test, spacing breakdown, single-image close-ups
  paper_figures.py    the example figure, the A12_s7 figure, and two summary tables for the report
  degrade.py          optional synthetic noise / uneven illumination
  check_data.py       one-time dataset check
  tune.py             picks the size floors using the validation images
  tests/              unit tests on small synthetic images
  data_readme/        how to download the dataset

Credits (software and data)
---------------------------
  BBBC039v1: Caicedo et al., "Evaluation of Deep Learning Strategies for
    Nucleus Segmentation in Fluorescence Images", Cytometry A 2019; via the
    Broad Bioimage Benchmark Collection (Ljosa et al., Nature Methods 2012).
  Cellpose: Stringer et al., Nature Methods 2021; Pachitariu & Stringer,
    Nature Methods 2022.
  scikit-image: van der Walt et al., PeerJ 2014. Our classical pipeline
    adapts the scikit-image gallery example "Watershed segmentation".
  SciPy, NumPy, pandas, statsmodels, matplotlib, seaborn.
  Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
