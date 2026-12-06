#! /bin/bash
# Peak tables and plots for the 256^3 grid -> results/grid/
# (was --ishrink 16, which does not match a 256^3 grid; 2048/256 = 8)
source "$(dirname "$0")/paths.sh"
use_results grid

python $SCR/grid/density_plot.py --centers $CENTRES --ishrink 8 $GRIDS/dmdens256.npy
