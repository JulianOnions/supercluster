#! /usr/bin/env python3
import numpy as np      
import pandas as pd
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from scipy.spatial import cKDTree

file1 =sys.argv[1]
CENTERS_FILE = os.path.join(ROOT, "data", "centres", "MUSIC_PLANCK_centers.txt")  # Planck centers




sc_df = pd.read_csv(file1, comment='#', delim_whitespace=True)
# print(f"Loaded {len(sc_df)} superclusters from {file1}.")

df_massive = pd.read_csv(
    CENTERS_FILE, 
    delim_whitespace=True, 
    comment="#",
    names=['haloId', 'x', 'y', 'z']
)

# print(f"Loaded {len(df_massive)} massive cluster centers from {CENTERS_FILE}.")

tree = cKDTree(df_massive[['x', 'y', 'z']].values)
d,i = tree.query(sc_df[['x','y','z']].values, k=1, distance_upper_bound=1.0)  # 1 Mpc distance upper bound
nearest = np.argmin(d)
print(f"Indices found: {i} at {d}")
print(f"Nearest massive cluster to any supercluster is at index {i[nearest]}, distance {d[nearest]}")