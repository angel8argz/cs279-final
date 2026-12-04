#!/bin/sh
# Build code.zip for Gradescope: code, README, requirements, result CSVs,
# tables and figures. Leaves out the dataset (download instructions are in
# README.txt), the virtual env, and the cached mask files.
cd "$(dirname "$0")" || exit 1
rm -f code.zip
zip -r code.zip \
  README.txt CHANGES.md requirements.txt requirements-lock.txt pytest.ini make_zip.sh \
  config.py data.py preprocessing.py segmenters.py metrics.py degrade.py \
  check_data.py tune.py run_experiments.py analyze.py diagnostics.py paper_figures.py \
  tests/*.py \
  results/*.csv tables figures \
  -x "*/__pycache__/*" "*.pyc"
echo "wrote $(pwd)/code.zip"
