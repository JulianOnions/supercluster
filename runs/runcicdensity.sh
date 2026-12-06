#! /bin/bash
# CIC density grid of the small box -> data/grids/dmdens100.npy, slice plot in results/grid/
source "$(dirname "$0")/paths.sh"
use_results grid

python $SCR/grid/cic_density.py $CATS/smallbox.csv \
    --output dmdens100 --box-size 100 --grid 256 --slice
mv dmdens100.npy $GRIDS/
