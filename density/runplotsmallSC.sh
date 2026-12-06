#! /bin/bash

SUMMARY=smallSSCsuperclusters_summary.csv

# supercluster IDs are the first column of the summary (skip header)
for i in $(tail -n +2 $SUMMARY | cut -d, -f1); do
        echo $i;
        python plot_supercluster_xy.py --summary $SUMMARY \
        --members smallSSCsuperclusters_members.csv \
        --centers smallSSCsuperclusters_centers.csv \
        --prefix smallsupercluster \
         $i
done
