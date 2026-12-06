# Shared paths for the run scripts. Source this, then call use_results <dir>.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SCR=$ROOT/scripts
CENTRES=$ROOT/data/centres/MUSIC_PLANCK_centers.txt
CATS=$ROOT/data/catalogues
GRIDS=$ROOT/data/grids

# make results/<dir> and run from there, so outputs land in it
use_results() {
    mkdir -p "$ROOT/results/$1" && cd "$ROOT/results/$1" || exit 1
}
