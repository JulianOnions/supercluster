# makefile for density building

ALLDENSITY = dmdens128.npy dmdens1024.npy dmdens512.npy dmdens256.npy
ALLPNGS = dmdens128.png dmdens1024.png dmdens512.png dmdens256.png dmdens2048.png
ALLPEAKS = nearest_peaks_1024.png nearest_peaks_512.png nearest_peaks_256.png \
	nearest_peaks_128.png nearest_peaks_2048.png
ALLPEAKS_TXT = $(ALLPEAKS:.png=.txt)
ALLSTATS = densitystats_128.txt densitystats_256.txt densitystats_512.txt \
	densitystats_1024.txt densitystats_2048.txt

all: $(ALLDENSITY) $(ALLPNGS) $(ALLPEAKS) $(ALLSTATS)
	echo done

dmdens2048.npy: makereduceddensity.py dmdens_cic_130.dat
	python makereduceddensity.py --ishrink 1 dmdens_cic_130.dat $@
$(ALLDENSITY): dmdens%.npy: dmdens2048.npy rescalegrid.py
	python rescalegrid.py --shrink $(shell expr 2048 / $*)  $< $@

$(ALLPEAKS_TXT): nearest_peaks_%.txt: dmdens%.npy density_plot.py
	python density_plot.py --centers ../MUSIC_PLANCK_centers.txt --ishrink $(shell expr 2048 / $*) $< 
$(ALLPNGS): dmdens%.png: dmdens%.npy density_plot.py
	python density_plot.py --centers ../MUSIC_PLANCK_centers.txt --ishrink $(shell expr 2048 / $*) --plot $@ $<

$(ALLPEAKS): nearest_peaks_%.png: nearest_peaks_%.txt plotdentable.gnu
	gnuplot -e file='"nearest_peaks_$*"' plotdentable.gnu
$(ALLSTATS): densitystats_%.txt: dmdens%.npy densitystats.py
	python densitystats.py $< > $@