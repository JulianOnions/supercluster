#! /bin/bash


python fof_supercluster_finder.py \
    --centers ../MUSIC_PLANCK_centers.txt \
    --linking-length 7 \
    --box-size 100.0 \
    --mass-min 1e13 \
    --output-prefix smallSSCsuperclusters \
    --min-members 19 \
    --max-bbox 50 \
    --input ../smallbox.csv
