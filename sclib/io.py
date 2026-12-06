"""Reading the cluster-centre catalogue (MUSIC_PLANCK_centers.txt format)."""

import os

import numpy as np
import pandas as pd

# repo root, for default paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CENTRES = os.path.join(ROOT, "data", "centres", "MUSIC_PLANCK_centers.txt")


def read_centres(path):
    """Parse a centres file of 'id x y z' lines (Mpc/h); '#' starts a comment line.

    Returns (ids, coords): an int array of shape (N,) and a float64 array of
    shape (N, 3).
    """
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            rows.append((int(parts[0]), float(parts[1]),
                         float(parts[2]), float(parts[3])))
    ids = np.array([r[0] for r in rows])
    coords = np.array([r[1:] for r in rows], dtype=np.float64).reshape(-1, 3)
    return ids, coords


def load_centres_df(path):
    """Centres as a DataFrame with columns center_id, x, y, z."""
    ids, coords = read_centres(path)
    return pd.DataFrame({"center_id": ids, "x": coords[:, 0],
                         "y": coords[:, 1], "z": coords[:, 2]})
