# Density grids and their analysis.
# Run from anywhere with:  make -C runs
#   grids    -> data/grids/dmdens<N>.npy
#   products -> results/grid/ (plots, nearest-peak tables, stats)

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
G := $(ROOT)/data/grids
R := $(ROOT)/results/grid
S := $(ROOT)/scripts/grid
C := $(ROOT)/data/centres/MUSIC_PLANCK_centers.txt

SIZES := 128 256 512 1024

ALLDENSITY := $(SIZES:%=$(G)/dmdens%.npy)
ALLPNGS := $(addsuffix .png,$(addprefix $(R)/dmdens,$(SIZES) 2048))
ALLPEAKS := $(addsuffix .png,$(addprefix $(R)/nearest_peaks_,$(SIZES) 2048))
ALLPEAKS_TXT := $(ALLPEAKS:.png=.txt)
ALLSTATS := $(addsuffix .txt,$(addprefix $(R)/densitystats_,$(SIZES) 2048))

.PHONY: all
all: $(ALLDENSITY) $(ALLPNGS) $(ALLPEAKS) $(ALLSTATS)
	@echo done

$(G)/dmdens2048.npy: $(S)/makereduceddensity.py $(G)/dmdens_cic_130.dat
	python $(S)/makereduceddensity.py --ishrink 1 $(G)/dmdens_cic_130.dat $@
$(ALLDENSITY): $(G)/dmdens%.npy: $(G)/dmdens2048.npy $(S)/rescalegrid.py
	python $(S)/rescalegrid.py --shrink $(shell expr 2048 / $*) $< $@

$(R):
	mkdir -p $@

$(ALLPEAKS_TXT): $(R)/nearest_peaks_%.txt: $(G)/dmdens%.npy $(S)/density_plot.py | $(R)
	cd $(R) && python $(S)/density_plot.py --centers $(C) --ishrink $(shell expr 2048 / $*) $<
$(ALLPNGS): $(R)/dmdens%.png: $(G)/dmdens%.npy $(S)/density_plot.py | $(R)
	cd $(R) && python $(S)/density_plot.py --centers $(C) --ishrink $(shell expr 2048 / $*) --plot $@ $<

$(ALLPEAKS): $(R)/nearest_peaks_%.png: $(R)/nearest_peaks_%.txt $(S)/plotdentable.gnu
	cd $(R) && gnuplot -e file='"nearest_peaks_$*"' $(S)/plotdentable.gnu
$(ALLSTATS): $(R)/densitystats_%.txt: $(G)/dmdens%.npy $(S)/densitystats.py | $(R)
	python $(S)/densitystats.py $< > $@
