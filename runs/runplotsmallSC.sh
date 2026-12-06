#! /bin/bash
# x-y plots of every small-box supercluster -> results/fof/smallsupercluster_<N>_xy.png
source "$(dirname "$0")/paths.sh"
use_results fof

SUMMARY=smallSSCsuperclusters_summary.csv

# supercluster IDs are the first column of the summary (skip header)
for i in $(tail -n +2 $SUMMARY | cut -d, -f1); do
        echo $i;
        python $SCR/fof/plot_supercluster_xy.py --summary $SUMMARY \
        --members smallSSCsuperclusters_members.csv \
        --centers smallSSCsuperclusters_centers.csv \
        --prefix smallsupercluster \
         $i
done
