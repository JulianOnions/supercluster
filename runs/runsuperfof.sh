#! /bin/bash
# FoF superclusters in the MDPL2 1 Gpc/h box -> results/fof/SSCsuperclusters_*
source "$(dirname "$0")/paths.sh"
use_results fof

python $SCR/fof/fof_supercluster_finder.py \
    --centers $CENTRES \
    --linking-length 7 \
    --box-size 1000.0 \
    --mass-min 2.75e13 \
    --output-prefix SSCsuperclusters \
    --min-members 19 \
    --max-bbox 50 \
    --input $CATS/mdpl2_rockstar_mvir1e13.csv
