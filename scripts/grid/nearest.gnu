
set xlabel "The 300 position"
set ylabel "The density position"

files = "nearest_peaks_2048.txt nearest_1024.txt nearest_peaks_512.txt nearest_peaks_256.txt nearest_peaks_128.txt"
labels = "2048 1024 512 256 128"

plot for [file in labels] 'nearest_peaks_'.file.'.txt' u 1:4 t file