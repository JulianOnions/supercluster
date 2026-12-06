#! /bin/bash
# Peak tables and plots for the full 2048^3 grid -> results/grid/
source "$(dirname "$0")/paths.sh"
use_results grid

python $SCR/grid/density_plot.py --centers $CENTRES --ishrink 1 $GRIDS/dmdens2048.npy
