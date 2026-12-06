# Supercluster finding in simulations

Two ways of finding superclusters in the MDPL2 simulation, compared against the
The300 cluster centres in `data/centres/MUSIC_PLANCK_centers.txt`:

1. **Friends-of-friends (FoF) on halo catalogues.** Halos above a mass cut are
   linked if they are closer than a linking length, with periodic boundaries.
2. **Flood fill on density grids.** Start at the highest density peaks and grow
   each region through neighbouring cells above a cutoff (a multiple of the
   mean density).

## Layout

```
sclib/      shared Python code (imported by the scripts)
scripts/    the programs, grouped by method
  fof/        FoF finder and its plots
  grid/       building and analysing density grids
  floodfill/  flood-fill finders and animations
  compare/    runs both methods and compares them
  catalogue/  catalogue preparation
  legacy/     scripts for the old results in results/legacy/
runs/       one shell script per experiment, plus the Makefile for grids
data/       inputs (not in git, except data/centres/)
results/    outputs, one folder per area (not in git)
docs/       write-ups, slides, catalogue column lists
contrib/    collaborators' material
```

`data/` and `results/` are ignored by git because they are large (the 2048³
grid alone is 32 GiB). Everything in them can be regenerated from the raw
inputs, apart from the halo catalogues and `dmdens_cic_130.dat`.

## Setup

Python 3.10 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

Scripts find `sclib` themselves, so there is nothing to install and they can be
run from any directory. The plotting scripts for `results/` also use `gnuplot`.
The two Fortran tools in `scripts/grid/` (`denread.f`, `denmerge.f`) are
compiled with `gfortran -O2 -o denread denread.f`.

### Inputs expected in `data/`

| Path | What it is |
|---|---|
| `data/centres/MUSIC_PLANCK_centers.txt` | The300 cluster centres, `id x y z` in Mpc/h (in git) |
| `data/catalogues/mdpl2_rockstar_mvir1e13.csv`, `…1e14.csv` | MDPL2 Rockstar halos above 1e13 / 1e14 Msun/h, 1 Gpc/h box |
| `data/catalogues/smallbox.csv` | Halos from a 100 Mpc/h box |
| `data/grids/dmdens_cic_130.dat` | Raw MDPL2 z=0 CIC density, 2048³ float32, Fortran unformatted |

## Running

Each script in `runs/` writes into a folder under `results/` and can be run from
anywhere:

| Command | Does | Output |
|---|---|---|
| `bash runs/runsuperfof.sh` | FoF in the 1 Gpc/h box (linking length 7, mvir ≥ 2.75e13, ≥ 19 members) | `results/fof/SSCsuperclusters_*` |
| `bash runs/runsmallbox.sh` | The same in the 100 Mpc/h box | `results/fof/smallSSCsuperclusters_*` |
| `bash runs/runplotSC.sh` | x-y plots of the first 50 big-box superclusters | `results/fof/supercluster_<N>_xy.png` |
| `bash runs/runplotsmallSC.sh` | x-y plots of every small-box supercluster | `results/fof/smallsupercluster_<N>_xy.png` |
| `bash runs/runcompare.sh` | Flood fill vs FoF on the 128³ grid | `results/compare/` |
| `bash runs/runcicdensity.sh` | CIC grid from the small-box halos | `data/grids/dmdens100.npy` |
| `bash runs/densityfull.sh`, `densityshrink.sh` | Peak tables and plots for the 2048³ / 256³ grid | `results/grid/` |
| `make -C runs` | Rebuild the 128³–1024³ grids from the 2048³ one, and their plots, peak tables and stats | `data/grids/`, `results/grid/` |

The Makefile only rebuilds what is out of date. The 2048³ step reads 32 GiB,
and the 1024³ one writes 8 GiB.

## Scripts

### FoF (`scripts/fof/`)
- `fof_supercluster_finder.py`: the main FoF finder. It filters on mass, member
  count and bounding-box size, matches groups to centres, and writes summary,
  member and centre CSVs plus a 3-D plot.
- `plot_supercluster_xy.py`: one supercluster in x-y with its matched centres.
- `ssc_histogram.py`: histograms of supercluster membership.
- `voronoi-cluster.py`: Voronoi cell volumes around the centres.
- `checkcluster.py`: nearest centre to each supercluster.
- `plotsc.gnu`: gnuplot view of `SSCsuperclusters_members.csv`.

### Density grids (`scripts/grid/`)
- `makereduceddensity.py`: reads `dmdens_cic_130.dat` into `.npy`, optionally block-averaged.
- `rescalegrid.py`: block-averages a `.npy` grid by an integer factor.
- `cic_density.py`: cloud-in-cell grid from a halo catalogue.
- `density_plot.py`: density histograms, top peaks, and tables of the nearest
  peak to each centre (`nearest_peaks_<N>.txt`). `density_analyser.py` is an
  older variant.
- `densitystats.py`: statistics and σ8 of a grid.
- `sigma8_density_df.py`, `jpo-polot-den.py`: density distribution on an 8 Mpc/h grid, with the centres' cells marked.
- `superclusterden.py`: connected regions above a threshold, using `scipy.ndimage.label`.
- `disp_density.py`, `disp_density3d.py`: quick views of a grid.
- `denread.f/.py`, `denmerge.f/.py`: read and block-merge the raw Fortran grid.
- `bestdist.awk`, `convlist.awk`, `plotdentable.gnu`, `nearest.gnu`: helpers for the peak tables.

### Flood fill (`scripts/floodfill/`)
- `flood_fill6.py`: sweeps the cutoff and reports how many centres the top N
  flood-filled regions contain.
- `cluster_centres.py`: centres per flood-filled region at one cutoff.
- `clusters_per_zone2.py`: FoF on halos with centre matching, per supercluster zone.
- `flood_fill_anim.py`, `flood_fill_anim_128.py`: GIF animations of the flood fill.

### Comparison (`scripts/compare/`)
- `compare_methods.py`: runs flood fill and FoF on the same inputs and compares
  which centres each method groups together.

## Shared code (`sclib/`)

| Module | Contents |
|---|---|
| `io` | `read_centres`, `load_centres_df`, `DEFAULT_CENTRES` |
| `periodic` | minimum-image displacement, periodic bounding box |
| `grid` | `centers_to_voxels`, `infer_box_size` |
| `fof` | `fof_periodic` (scipy connected components) and `fof_union_find` (singletons −1, also returns the pairs). They number groups differently. |
| `floodfill` | `flood_fill_3d`, `find_top_n_peaks` |

A new script under `scripts/<area>/` gets `sclib` with:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sclib.floodfill import flood_fill_3d
```

## History

The `pre-reorg` git tag marks the old flat layout, before the move to these
folders on 6 December 2026. The plan and its reasoning are in
`docs/reorg-plan.html`.
