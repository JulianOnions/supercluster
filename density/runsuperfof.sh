#! /bin/bash

python fof_supercluster_finder.py \
    --centers ../MUSIC_PLANCK_centers.txt \
    --linking-length 7 \
    --box-size 1000.0 \
    --mass-min 2.75e13 \
    --output-prefix SSCsuperclusters \
    --min-members 19 \
    --max-bbox 50 \
    --input ../mdpl2_rockstar_mvir1e13.csv
