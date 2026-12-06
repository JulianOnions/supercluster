import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import numpy as np
from scipy.spatial import Voronoi
import pandas as pd

pts = np.loadtxt(os.path.join(ROOT, "data", "centres", "MUSIC_PLANCK_centers.txt"), comments="#", usecols=(1, 2, 3))  # Load centers CSV

L = 1000.0  # Box size in Mpc

# 1. Generate 27 periodic copies (3x3x3 supercell)
shifts = np.array([-L, 0.0, L])
grid = np.array(np.meshgrid(shifts, shifts, shifts)).T.reshape(-1, 3)

extended_pts = []
for shift in grid:
    extended_pts.append(pts + shift)
extended_pts = np.vstack(extended_pts)

# 2. Compute Voronoi diagram on the extended set
vor = Voronoi(extended_pts)

# 3. Extract volumes of the primary 324 centers
N = len(pts)
volumes = []

for i in range(N):
    # Get the index of region for center i
    region_idx = vor.point_region[i]
    region = vor.regions[region_idx]
    
    if -1 in region or len(region) == 0:
        volumes.append(np.nan)
        continue
    
    # Calculate convex hull volume for the Voronoi vertices of this cell
    verts = vor.vertices[region]
    # Centroid shift for numerical stability
    verts_centered = verts - np.mean(verts, axis=0)
    
    from scipy.spatial import ConvexHull
    hull = ConvexHull(verts_centered)
    volumes.append(hull.volume)

# Output summary
volumes = np.array(volumes)
print(f"Total Box Volume: {np.sum(volumes):.2f} Mpc³ (Expected: {L**3:.0f})")
print(f"Average Cell Volume: {np.mean(volumes):.2f} Mpc³")

# 'volumes' array contains the volume in Mpc³ for centers 1 through 324