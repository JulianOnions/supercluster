#! /bin/bash

LL=0.4
FFC=1.8
python compare_methods.py dmdens128.npy ../mdpl2_rockstar_mvir1e14.csv \
    --centers ../MUSIC_PLANCK_centers.txt \
    --ff-cutoff $FFC \
    --fof-min-members 3 \
    --ff-n-peaks 50 \
    --fof-b-factor $LL \
    --fof-centers-radius 15.0 \
    --box-size 1000.0 \
    --no-plot2d \
    --plotfile comparison-ll=$LL-FFC=$FFC.png