# gnuplot

if (!exists("file")) file="nearest_peaks_1"
set term png size 1024,1024 noenhanced
set output file . ".png"
set logscale y
set xlabel "halo no"
set ylabel "density"
set y2label "distance" 
set y2tics nomirror
set title file
plot file . ".txt"  using 1:2 title "Density", "" using 1:3 title "Distance" axes x1y2
