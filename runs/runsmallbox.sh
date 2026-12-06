#! /bin/bash
# FoF superclusters in the 100 Mpc/h small box -> results/fof/smallSSCsuperclusters_*
source "$(dirname "$0")/paths.sh"
use_results fof

python $SCR/fof/fof_supercluster_finder.py \
    --centers $CENTRES \
    --linking-length 7 \
    --box-size 100.0 \
    --mass-min 1e13 \
    --output-prefix smallSSCsuperclusters \
    --min-members 19 \
    --max-bbox 50 \
    --input $CATS/smallbox.csv
