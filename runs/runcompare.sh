#! /bin/bash
# Flood fill vs FoF on the 128^3 grid -> results/compare/
source "$(dirname "$0")/paths.sh"
use_results compare

LL=0.4
FFC=1.8
python $SCR/compare/compare_methods.py $GRIDS/dmdens128.npy $CATS/mdpl2_rockstar_mvir1e14.csv \
    --centers $CENTRES \
    --ff-cutoff $FFC \
    --fof-min-members 3 \
    --ff-n-peaks 50 \
    --fof-b-factor $LL \
    --fof-centers-radius 15.0 \
    --box-size 1000.0 \
    --no-plot2d \
    --plotfile comparison-ll=$LL-FFC=$FFC.png
