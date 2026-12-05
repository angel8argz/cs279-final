CS 279 Final Project: Effect of preprocessing on nuclear segmentation
Theresa Jiao (tjiao), Angel Ochoa Rodriguez (angel8a)

The data is too big to include so please follow these steps to download!

Data (BBBC039v1, ~300 MB total; not included in code.zip)
---------------------------------------------------------
  mkdir -p data/raw && cd data/raw
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/images.zip
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/masks.zip
  curl -LO https://data.broadinstitute.org/bbbc/BBBC039/metadata.zip
  unzip -q images.zip && unzip -q masks.zip && unzip -q metadata.zip
  cd ../..
Expected layout: data/raw/images/*.tif, data/raw/masks/*.png,
data/raw/metadata/{training,validation,test}.txt