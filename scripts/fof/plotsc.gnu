#! /usr/bin/gnuplot
N=29
set datafile separator ","
plot "SSCsuperclusters_members.csv" \
        using ($1 == N?$4:1/0):5:($3/3e14) \
        with circles lc "black" fs transparent solid 0.15 notitle