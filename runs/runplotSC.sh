#! /bin/bash
# x-y plots of the first 50 big-box superclusters -> results/fof/supercluster_<N>_xy.png
source "$(dirname "$0")/paths.sh"
use_results fof

for i in {1..50}; do echo $i; python $SCR/fof/plot_supercluster_xy.py $i; done
