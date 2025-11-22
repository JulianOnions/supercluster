#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
# Created on Tue Jul  1 14:31:32 2025

@author: meg
"""


#%%
### read in the halo catalogue and build the KDTree with periodic padding
 
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import networkx as nx
import os, sys

MDLP2_FILE = "mdpl2_rockstar_mvir1e14.csv" # MDPL2 halo catalogue
MASS_TYPE = 'mvir'  # mass type to use for FoF linking
OUTPUT_PATH = "."  # output directory
OUTPUT_TYPE = "png"  # output file type for plots

if len(sys.argv) >= 2:
    MDLP2_FILE =sys.argv[1]
if len(sys.argv) >= 3:
    MASS_TYPE =sys.argv[2]
if len(sys.argv) >= 4:
    OUTPUT_PATH =sys.argv[3]
CENTERS_FILE = "MUSIC_PLANCK_centers.txt"  # Planck centers
NEW_SAMPLE_FILE = "NewSample_centres.txt"  # New sample centers

b = 0.3  # linking length - fraction of mean interhalo distance
box_size = 1000.0
r_link = 10.0 # depth of padding region - periodic boundary conditions

 # Step 1: Load CSV
print(f"Loading halo catalogue from {MDLP2_FILE}")
df = pd.read_csv(MDLP2_FILE)
positions = df[['x', 'y', 'z']].values  # shape: (N, 3)
min_mass = min(df[MASS_TYPE])
min_mass_str = f'{min_mass:.2e}'  # set minimum mass threshold for FoF

# calculate linking length
print(f"Minimum halo mass = {min_mass:.2e}")
N = len(df)
print(f"Number of halos = {N}")
mean_interhalo_dist = (box_size**3 / N)**(1/3)
print(f"Mean interhalo distance = {mean_interhalo_dist:.2f} Mpc/h")
linking_length = b * mean_interhalo_dist
print(f"Using linking length {b} x MID = {linking_length:.2f} Mpc/h")


# Step 1: Find halos near each boundary face
edge_indices = []

for dim in range(3):
    near_low = np.where(positions[:, dim] < r_link)[0]
    near_high = np.where(positions[:, dim] > box_size - r_link)[0]
    edge_indices.append((dim, near_low, -box_size))   # wrap -ward
    edge_indices.append((dim, near_high, box_size))    # wrap +ward

# Step 2: Create wrapped image halos
image_positions = []
image_indices = []

for dim, indices, shift in edge_indices:
    shifted = positions[indices].copy()
    shifted[:, dim] += shift
    image_positions.append(shifted)
    image_indices.append(indices)

if image_positions:
    image_positions = np.vstack(image_positions)
    image_indices = np.concatenate(image_indices)
    all_positions = np.vstack([positions, image_positions])
    all_orig_indices = np.concatenate([np.arange(len(positions)), image_indices])
else:
    all_positions = positions
    all_orig_indices = np.arange(len(positions))

print("Positions", all_positions.shape, all_orig_indices.shape)
# Step 3: KDTree and FoF linking
tree = cKDTree(all_positions)
pairs = tree.query_pairs(r=linking_length)
print("Pairs found:", len(pairs))

# Step 4: Build graph using original indices
G = nx.Graph()
G.add_nodes_from(range(len(positions)))

for i, j in pairs:
    a = all_orig_indices[i]
    b = all_orig_indices[j]
    if a != b:
        G.add_edge(a, b)

# Step 5: Extract FoF groups
fof_groups = list(nx.connected_components(G))

# Step 8: Map group memberships to halo IDs
halo_ids = df['rockstarid'].values
halo_to_group = {}

# Optional: build a mapping from haloId to supercluster ID
# Build mapping from halo ID to group ID
halo_to_group = {}
for group_id, group in enumerate(fof_groups):
    for idx in group:
        halo_to_group[halo_ids[idx]] = group_id

# Map halo IDs to supercluster_id column
df['supercluster_id'] = df['rockstarid'].map(halo_to_group).fillna(-1).astype(int)




# %%
# characterise the superclusters and plot in the big box 
# calculate number of members and overlap with The300 sample

import matplotlib.pyplot as plt
from itertools import product, combinations


ngroup = 10  # number of halos to make up a supercluster

# read MUSIC cluster coords
# filename = "/Users/meg/OneDrive - The University of Nottingham/data/the300/mdpl2/MUSIC_PLANCK_centers.txt"  # change to your file

df_massive = pd.read_csv(
    CENTERS_FILE, 
    delim_whitespace=True, 
    comment="#",
    names=['haloId', 'x', 'y', 'z']
)

# filename = "/Users/meg/OneDrive - The University of Nottingham/data/the300/mdpl2/NewSample_centres.txt"  # change to your file

df_mc = pd.read_csv(
    NEW_SAMPLE_FILE, 
    delim_whitespace=True, 
    comment="#",
    names=['haloId', 'x', 'y', 'z']
)
# Create sets of IDs
massive_ids = set(df_massive['haloId']) # ids from 300 original sample
mc_ids = set(df_mc['haloId']) # ids from new sample file

# Determine membership
in_both = massive_ids & mc_ids
only_massive = massive_ids - mc_ids
only_ext = mc_ids - massive_ids
print(f"Number of massive halos in both samples: {len(in_both)}")
print(f"Number of massive halos only in massive sample: {len(only_massive)}")
print(f"Number of massive halos only in extended sample: {len(only_ext)}")
# Label each dataframe correctly
df_massive['source'] = 'massive'

# Only keep 'mc' entries that are not already in 'massive'
df_mc_ext = df_mc[~df_mc['haloId'].isin(massive_ids)].copy()
df_mc_ext['source'] = 'ext'
#sys.exit()
# Combine the dataframes
df_combined = pd.concat([df_massive, df_mc_ext], ignore_index=True)

group_counts = df['supercluster_id'].value_counts()
valid_group_ids = group_counts[group_counts > ngroup].index
df_large = df[df['supercluster_id'].isin(valid_group_ids)]

# Merge massive halos with large superclusters on exact positions
massive_with_large_group = pd.merge(
    df_combined,
    df_large[['x', 'y', 'z', 'supercluster_id']],
    on=['x', 'y', 'z'],
    how='inner'
)

# Add a column for group member counts
massive_with_large_group['group_size'] = massive_with_large_group['supercluster_id'].map(group_counts)

print(f"Number of massive halos matched to large superclusters: {len(massive_with_large_group)}")
print(massive_with_large_group[['haloId','x', 'y', 'z', 'supercluster_id', 'group_size']])

# Step 1: Count number of members per group
group_counts = df['supercluster_id'].value_counts()

# Step 2: Filter groups with >ngroup members
valid_group_ids = group_counts[group_counts > ngroup].index

# Step 3: Filter the DataFrame to only those groups
df_large_groups = df[df['supercluster_id'].isin(valid_group_ids)]

# Step 4: Assign a color per group (optional)
group_ids = df_large_groups['supercluster_id'].unique()
colors = plt.cm.get_cmap('tab20', len(group_ids))

group_color_map = {gid: colors(i) for i, gid in enumerate(group_ids)}

# Count massive clusters per supercluster_id
massive_counts = massive_with_large_group['supercluster_id'].value_counts()


# Step 5: Create 3D scatter plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

for gid in group_ids:
    group = df_large_groups[df_large_groups['supercluster_id'] == gid]
    N = massive_counts.get(gid, 0)  # default to 0 if no massive clusters found
    Ntot = group_counts.get(gid, 0)
    label_text = f" {gid} ({N}/{Ntot})"
    ax.scatter(group['x'], group['y'], group['z'], 
               s=10, alpha=0.7, 
               color=group_color_map[gid])
    
    # Add label text at the group's centroid:
    x_mean = group['x'].mean()
    y_mean = group['y'].mean()
    z_mean = group['z'].mean()
    ax.text(x_mean, y_mean, z_mean, str(label_text), color='black', fontsize=10)

ax.set_xlabel('X [Mpc/h]')
ax.set_ylabel('Y [Mpc/h]')
ax.set_zlabel('Z [Mpc/h]')
ax.set_title(f'FoF Groups with >{ngroup} Haloes ({MASS_TYPE} > {min_mass_str} M_sun/h) and linking length {linking_length:.1f} Mpc')


# Set axis limits to [0, 1000] and force equal aspect ratio
ax.set_xlim(0, 1000)
ax.set_ylim(0, 1000)
ax.set_zlim(0, 1000)

# Function to draw a wireframe cube from [0,0,0] to [1000,1000,1000]
def draw_wire_cube(ax, bounds=(0, 1000)):
    r = [bounds[0], bounds[1]]
    points = np.array(list(product(r, r, r)))
    for s, e in combinations(points, 2):
        if np.sum(np.abs(s - e) == (bounds[1] - bounds[0])) == 1:
            ax.plot3D(*zip(s, e), color='gray', linewidth=0.8)

draw_wire_cube(ax)

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}/MDPL2_sc_fof10mpc-{MASS_TYPE}={min_mass_str}.{OUTPUT_TYPE}',bbox_inches='tight')
plt.show()
plt.close()



# %%
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def process_supercluster(scid, df, df_massive, output_path=".", plot=False):
    """
    For a given supercluster ID, computes:
    - Distance to nearest The300 cluster
    - Distance to most massive halo in supercluster
    - Outputs formatted text file and optional plot

    Parameters:
        scid (int): Supercluster ID to process
        df (DataFrame): Full halo catalogue with supercluster IDs and mvir
        df_massive (DataFrame): Subset of halos considered as "massive" (The300)
        output_path (str): Directory to save output file and plot
        plot (bool): Whether to save a plot of the supercluster
    
    Returns:
        pd.DataFrame: Processed supercluster dataframe with computed columns
    """
    
    sc = df[df['supercluster_id'] == scid].copy()
    if sc.empty:
        print(f"No halos found for supercluster {scid}.")
        return None
    
    sc_positions = sc[['x', 'y', 'z']].values
    print(f"Processing supercluster {scid} with {len(sc)} members.\n{sc}")
    sc_pos_set = set(map(tuple, sc_positions))
    
    df_massive_in_sc = df_massive[df_massive.apply(
        lambda row: (row['x'], row['y'], row['z']) in sc_pos_set, axis=1)]
    
    if df_massive_in_sc.empty:
        print(f"No massive clusters found inside supercluster {scid}.")
        sc['nearest_massive_dist'] = np.nan
        sc['nearest_massive_id'] = None
        sc['most_massive_dist'] = np.nan
        sc['most_massive_id'] = None
    else:
        massive_positions = df_massive_in_sc[['x', 'y', 'z']].values
        massive_ids = df_massive_in_sc['haloId'].values
        massive_tree = cKDTree(massive_positions)
        distances, indices = massive_tree.query(sc_positions, k=1)
    
        sc['nearest_massive_dist'] = distances
        sc['nearest_massive_id'] = [massive_ids[i] for i in indices]
    
    # Now find the most massive halo in the supercluster (from df)
    df_sc_full = df[df['supercluster_id'] == scid]
    if df_sc_full.empty:
        sc['most_massive_dist'] = np.nan
        sc['most_massive_id'] = None
    else:
        idx_max_mass = df_sc_full[MASS_TYPE].idxmax()
        most_massive = df_sc_full.loc[idx_max_mass]
        most_massive_pos = most_massive[['x', 'y', 'z']].values
        most_massive_id = most_massive['rockstarid']
    
        most_massive_dist = np.linalg.norm(sc_positions - most_massive_pos, axis=1)
        sc['most_massive_dist'] = most_massive_dist
        sc['most_massive_id'] = most_massive_id

    # Format output
    selected_data = sc[['rockstarid', 'x', 'y', 'z', MASS_TYPE, 'nearest_massive_dist', 'nearest_massive_id', 'most_massive_dist']].copy()

    selected_data['nearest_massive_id'] = selected_data['nearest_massive_id'].apply(
        lambda x: f"{int(x):>12}" if pd.notnull(x) else f"{'-':>12}"
    )
    selected_data['rockstarid'] = selected_data['rockstarid'].apply(lambda x: f"{int(x):>12}")
    selected_data['x'] = selected_data['x'].map(lambda x: f"{x:>8.2f}")
    selected_data['y'] = selected_data['y'].map(lambda x: f"{x:>8.2f}")
    selected_data['z'] = selected_data['z'].map(lambda x: f"{x:>8.2f}")
    selected_data[MASS_TYPE] = selected_data[MASS_TYPE].map(lambda x: f"{x:>11.2e}")
    selected_data['nearest_massive_dist'] = selected_data['nearest_massive_dist'].map(lambda x: f"{x:>10.2f}")
    selected_data['most_massive_dist'] = selected_data['most_massive_dist'].map(lambda x: f"{x:>12.2f}")
    
    lines = selected_data.apply(lambda row: " ".join(row.values), axis=1)

    # Write to file
    filename = f"{output_path}/sc{scid}_members-{MASS_TYPE}={min_mass_str}.txt"
    header1 = f"# halos with M>M^14 Msun/h for SC{scid}\n"
    header2 = f"{'rockstarid':>10} {'x':>8} {'y':>8} {'z':>8}  {MASS_TYPE:>10} {'d_nearest_300':>10} {'nearest_300':>12} {'d_mostmassive':>8}"
    
    with open(filename, "w") as f:
        f.write(header1 + header2 + "\n")
        for line in lines:
            f.write(line + "\n")
    
    print(f"Output written to: {filename}")

    # Optional plot
    # ---- Zoom Volume Plot ----

    R=15  # radius of The300 zoom volumes - fixed
    
    if plot:
        group = sc
        df_massive_sc = df_massive[df_massive.apply(
            lambda row: (
                (np.isclose(group['x'], row['x'])) &
                (np.isclose(group['y'], row['y'])) &
                (np.isclose(group['z'], row['z']))
            ).any(), axis=1
        )]

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(group['x'], group['y'], group['z'], s=100, color='lightblue', alpha=1.0)

        num_clusters = max(len(df_massive_sc), 3) + 3
        cmap = plt.cm.get_cmap('Set1', num_clusters)
        colors = [cmap(i) for i in range(num_clusters)]

        for i, (_, row) in enumerate(df_massive_sc.iterrows()):
            color = colors[i]
            ax.scatter(row['x'], row['y'], row['z'], color=color, s=500, alpha=1.0)

        ax.set_xlabel("X [Mpc/h]")
        ax.set_ylabel("Y [Mpc/h]")
        ax.set_zlabel("Z [Mpc/h]")
        ax.set_title(f"Supercluster {scid}")

        def set_axes_equal(ax):
            x_limits = ax.get_xlim3d()
            y_limits = ax.get_ylim3d()
            z_limits = ax.get_zlim3d()
            x_range = abs(x_limits[1] - x_limits[0])
            y_range = abs(y_limits[1] - y_limits[0])
            z_range = abs(z_limits[1] - z_limits[0])
            max_range = max(x_range, y_range, z_range)
            mid_x = np.mean(x_limits)
            mid_y = np.mean(y_limits)
            mid_z = np.mean(z_limits)
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
            return ax.get_xlim3d() + ax.get_ylim3d() + ax.get_zlim3d()

        xmin, xmax, ymin, ymax, zmin, zmax = set_axes_equal(ax)

        massive_coords = set(zip(df_massive_sc['x'], df_massive_sc['y'], df_massive_sc['z']))
        for _, row in group.iterrows():
            x, y, z = row['x'], row['y'], row['z']
            is_massive = (x, y, z) in massive_coords
            size = 50 if is_massive else 20
            if not is_massive:
                ax.scatter(x, y, zmin, color='gray', s=size, alpha=0.4)
                ax.scatter(x, ymax, z, color='gray', s=size, alpha=0.4)
                ax.scatter(xmin, y, z, color='gray', s=size, alpha=0.4)

        theta = np.linspace(0, 2 * np.pi, 100)
        circle_x = R * np.cos(theta)
        circle_y = R * np.sin(theta)

        for i, (_, row) in enumerate(df_massive_sc.iterrows()):
            x0, y0, z0 = row['x'], row['y'], row['z']
            color = colors[i]
            ax.plot(x0 + circle_x, y0 + circle_y, zmin, color=color, alpha=0.5)
            ax.plot(x0 + circle_x, ymax * np.ones_like(circle_x), z0 + circle_y, color=color, alpha=0.5)
            ax.plot(xmin * np.ones_like(circle_x), y0 + circle_x, z0 + circle_y, color=color, alpha=0.5)
            ax.scatter(x0, y0, zmin, color=color, s=80, alpha=0.4)
            ax.scatter(x0, ymax, z0, color=color, s=80, alpha=0.4)
            ax.scatter(xmin, y0, z0, color=color, s=80, alpha=0.4)

        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label=f'Cluster {int(row["haloId"])}',
                   markerfacecolor=colors[i], markersize=8)
            for i, (_, row) in enumerate(df_massive_sc.iterrows())
        ]
        legend_elements.insert(0, Line2D([0], [0], marker='o', color='w',
                                         label='M > 10^14 Msun/h halo',
                                         markerfacecolor='lightblue', markersize=6))
        ax.legend(handles=legend_elements, loc='upper right')

        plt.tight_layout()
        plt.savefig(f"{output_path}/sc{scid}-{MASS_TYPE}={min_mass_str}.{OUTPUT_TYPE}", bbox_inches='tight')
        plt.close()
        print(f"Plot saved to: {output_path}/sc{scid}-{MASS_TYPE}={min_mass_str}.{OUTPUT_TYPE}")

    
    return sc

# %%
# Prepare output with summary information per supercluster (formatted text output)

output_rows = []

for gid in valid_group_ids:
    group_df = df_large_groups[df_large_groups['supercluster_id'] == gid]
    
    # Compute centroid position
    x_mean = group_df['x'].mean()
    y_mean = group_df['y'].mean()
    z_mean = group_df['z'].mean()
    
    # Get number of members
    n_members = len(group_df)
    
    # Get massive cluster members in this supercluster
    matching_halos = massive_with_large_group[
        massive_with_large_group['supercluster_id'] == gid
    ]['haloId'].tolist()
    
    # Prepare row
    row = {
        'supercluster_id': gid,
        'x': x_mean,
        'y': y_mean,
        'z': z_mean,
        'n_members': n_members,
        'massive_members': ','.join(map(str, matching_halos)) if matching_halos else ''
    }
    output_rows.append(row)
    process_supercluster(gid, df, df_massive, output_path=OUTPUT_PATH, plot=True)

# Define file and header
output_file = f'{OUTPUT_PATH}/superclusters_summary-{MASS_TYPE}={min_mass_str}.txt'
title_comment = f"# FoF Groups with >{ngroup} Haloes ({MASS_TYPE} > {min_mass_str} M_sun/h) and linking length {linking_length:.1f} Mpc/h\n"
column_headers = ['sc_id', 'x_mean', 'y_mean', 'z_mean', 'n_halo', 'The300']

# Define fixed widths for alignment
col_widths = [15, 10, 10, 10, 12, 0]  # last one is variable width

with open(output_file, 'w') as f:
    f.write(title_comment)
    
    # Write header with `#` prefix
    header_line = ''.join(
        h.ljust(w) for h, w in zip(column_headers, col_widths)
    ) + '\n'
    f.write(header_line)

    # Write data rows
    for row in output_rows:
        x_str = f"{row['x']:.2f}".ljust(col_widths[1])
        y_str = f"{row['y']:.2f}".ljust(col_widths[2])
        z_str = f"{row['z']:.2f}".ljust(col_widths[3])
        
        line = (
            str(row['supercluster_id']).ljust(col_widths[0]) +
            x_str +
            y_str +
            z_str +
            str(row['n_members']).ljust(col_widths[4]) +
            row['massive_members'] + '\n'
        )
        f.write(line)

print(f"Formatted output written to: {output_file}")
f.close()

# %%

# # for a given SC  select members, 
# # output match with The300, Mvir, and distance to closest halo from The300

# import matplotlib.pyplot as plt
# from scipy.spatial import cKDTree
# import numpy as np

# scid = 1447

# # Filter supercluster 62
# df_sc = df[df['supercluster_id'] == scid]

# # Define zoom bounds with some padding
# buffer = 0  # Mpc/h
# xmin, xmax = df_sc['x'].min() - buffer, df_sc['x'].max() + buffer
# ymin, ymax = df_sc['y'].min() - buffer, df_sc['y'].max() + buffer
# zmin, zmax = df_sc['z'].min() - buffer, df_sc['z'].max() + buffer

# # Filter massive halos inside zoom region
# df_massive_zoom = df_massive[
#     (df_massive['x'] >= xmin) & (df_massive['x'] <= xmax) &
#     (df_massive['y'] >= ymin) & (df_massive['y'] <= ymax) &
#     (df_massive['z'] >= zmin) & (df_massive['z'] <= zmax)
# ]


# # Select members of supercluster 62
# sc = df[df['supercluster_id'] == scid].copy()
# positions = sc[['x', 'y', 'z']].values

# # Build KDTree for sc
# tree = cKDTree(positions)
# distances, indices = tree.query(positions, k=2)
# nearest_distances = distances[:, 1]

# # Match massive clusters by exact position
# # Assuming df_massive loaded earlier with ['haloId', 'x', 'y', 'z']
# massive_pos = df_massive[['x', 'y', 'z']].values
# massive_ids = df_massive['haloId'].values

# # Create a dict keyed by (x,y,z) for massive clusters for fast lookup
# massive_pos_dict = {(row['x'], row['y'], row['z']): row['haloId'] for _, row in df_massive.iterrows()}

# # Helper function to match massive cluster by position (exact)
# def find_massive_id(x, y, z):
#     return massive_pos_dict.get((x, y, z), np.nan)

# # Apply matching
# sc['massive_cluster_id'] = sc.apply(lambda row: find_massive_id(row['x'], row['y'], row['z']), axis=1)

# # Add nearest neighbor distance
# sc['nearest_sc_dist'] = nearest_distances

# # Select requested columns
# output_cols = ['rockstarid', 'massive_cluster_id', 'x', 'y', 'z', 'mvir', 'nearest_sc_dist']
# selected_data = sc[output_cols].copy()

# # Format values
# selected_data['massive_cluster_id'] = selected_data['massive_cluster_id'].apply(
#     lambda x: f"{int(x):>6}" if pd.notnull(x) else f"{'-':>6}"
# )
# selected_data['rockstarid'] = selected_data['rockstarid'].apply(lambda x: f"{int(x):>10}")
# selected_data['x'] = selected_data['x'].map(lambda x: f"{x:>8.2f}")
# selected_data['y'] = selected_data['y'].map(lambda x: f"{x:>8.2f}")
# selected_data['z'] = selected_data['z'].map(lambda x: f"{x:>8.2f}")
# selected_data['mvir'] = selected_data['mvir'].map(lambda x: f"{x:>10.2e}")
# selected_data['nearest_sc_dist'] = selected_data['nearest_sc_dist'].map(lambda x: f"{x:>8.2f}")

# # Combine all into fixed-width formatted lines
# lines = selected_data.apply(lambda row: " ".join(row.values), axis=1)

# # Write to text file
# with open(f"sc{scid}_output.txt", "w") as f:
#     f.write(f"# halos with M>M^14 Msun for SC{scid} (with distance to the nearest The300 halo\n")
#     f.write("rockstar_id \t id_300 \t x \t y \t z \t mvir  \t d_the300\n")
#     for line in lines:
#         f.write(line + "\n")




# %%

import numpy as np

# find the rockstar id of a cluster in The300 sample and output which FOF group it is in
target_id = 244

# 1. Get the position of haloid=target_id from df_massive
target = df_massive[df_massive['haloId'] == target_id]

if not target.empty:
    x0, y0, z0 = target[['x', 'y', 'z']].iloc[0]

    # 2. Compute distances between this point and all points in df
    dx = df['x'] - x0
    dy = df['y'] - y0
    dz = df['z'] - z0
    distances = np.sqrt(dx**2 + dy**2 + dz**2)

    # 3. Find the index of the closest match in df
    closest_index = distances.idxmin()

    # 4. Get the corresponding rockstarid from df
    matched_rockstarid = df.loc[closest_index, 'rockstarid']

    print(f"Matched rockstarid for haloid = {target_id}: {matched_rockstarid}")
else:
    print(f"haloid={target_id} not found in df_massive.")

# Search through fof_groups for a group that contains the target_id
group_with_target = next((group for group in fof_groups if target_id in group), None)

if group_with_target:
    print(f"HaloId {target_id} is in a FoF group with members: {group_with_target}")
else:
    print(f"HaloId {target_id} not found in any FoF group.")
    
    

# %%


# output neighbours of a given Rockstar halo within 30Mpc/h
import numpy as np

# target_id = 12635510218   #172 - CHANCES analogue
# target_id = 12656197142     #162 - the supercluster
# target_id = 12705594475     #13
target_id = 12642612526   #233 SAG calibration box
# target_id = 12642579699 #244 SAG calibration box
radius = 30.0  # Mpc/h

# Get target halo position
target_row = df[df['rockstarid'] == target_id]

if target_row.empty:
    print(f"rockstarid {target_id} not found in df")
else:
    x0, y0, z0 = target_row.iloc[0][['x', 'y', 'z']]

    # Compute distances from target to all haloes
    dx = df['x'] - x0
    dy = df['y'] - y0
    dz = df['z'] - z0
    dist = np.sqrt(dx**2 + dy**2 + dz**2)

    mask = (dist <= radius) #& (df['rockstarid'] != target_id)
    nearby_haloes = df[mask].copy()  # explicitly make a copy

    nearby_haloes['distance'] = dist[mask]

    # Add distance column
    nearby_haloes['distance'] = dist[(dist <= radius)]# & (df['rockstarid'] != target_id)]

    # Sort by distance
    nearby_haloes_sorted = nearby_haloes.sort_values(by='distance')

    # Format mvir as scientific notation with 2 decimals, distance as float with 2 decimals
    nearby_haloes_sorted[MASS_TYPE] = nearby_haloes_sorted[MASS_TYPE].map(lambda x: f"{x:.2e}")
    nearby_haloes_sorted['distance'] = nearby_haloes_sorted['distance'].map(lambda x: f"{x:.2f}")

    print(f"\nCluster {target_id}\n")
    print(nearby_haloes_sorted[['rockstarid', MASS_TYPE, 'distance']].to_string(index=False))



# %%


# create plot of full box with mesh sphere at location of The300

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')


radius = 15
u = np.linspace(0, 2 * np.pi, 30)
v = np.linspace(0, np.pi, 20)

for _, row in df_massive.iterrows():
    x0, y0, z0 = row['x'], row['y'], row['z']
    xs = radius * np.outer(np.cos(u), np.sin(v)) + x0
    ys = radius * np.outer(np.sin(u), np.sin(v)) + y0
    zs = radius * np.outer(np.ones_like(u), np.cos(v)) + z0

    ax.plot_wireframe(xs, ys, zs, color='gray', alpha=0.3)



ax.set_xlabel('X [Mpc/h]')
ax.set_ylabel('Y [Mpc/h]')
ax.set_zlabel('Z [Mpc/h]')
ax.set_title(f'FoF Groups with >{ngroup} Haloes ({MASS_TYPE} > {min_mass_str} M_sun/h) and linking length {linking_length:.1f} Mpc/h')

# Set axis limits to [0, 1000] and force equal aspect ratio
ax.set_xlim(0, 1000)
ax.set_ylim(0, 1000)
ax.set_zlim(0, 1000)

# Function to draw a wireframe cube from [0,0,0] to [1000,1000,1000]
def draw_wire_cube(ax, bounds=(0, 1000)):
    from itertools import product, combinations
    r = [bounds[0], bounds[1]]
    points = np.array(list(product(r, r, r)))
    for s, e in combinations(points, 2):
        if np.sum(np.abs(s - e) == (bounds[1] - bounds[0])) == 1:
            ax.plot3D(*zip(s, e), color='gray', linewidth=0.8)

draw_wire_cube(ax)

plt.tight_layout()
plt.show()








#################################################################################
# ADHOC code blocks below this line
#################################################################################
# %%
import plotly.graph_objects as go
import numpy as np

#############################################
# note: this reads in the cluster catalogues in a different way than for the supercluster matching done above. 
# use with care
#############################################

# filename = "/Users/meg/OneDrive - The University of Nottingham/data/the300/mdpl2/NewSample_centres.txt"  # change to your file

df_mc = pd.read_csv(
    NEW_SAMPLE_FILE, 
    delim_whitespace=True, 
    comment="#",
    names=['haloId', 'x', 'y', 'z']
)
# Create sets of IDs
massive_ids = set(df_massive['haloId'])
mc_ids = set(df_mc['haloId'])

# Determine membership
in_both = massive_ids & mc_ids
only_massive = massive_ids - mc_ids
only_mc = mc_ids - massive_ids

# Build a combined dataframe from both sources
df_massive['source'] = 'massive'
df_mc['source'] = 'mc'

df_combined = pd.concat([df_massive, df_mc], ignore_index=True)

# Drop duplicates keeping first to avoid plotting the same ID twice
df_combined = df_combined.drop_duplicates(subset='haloId', keep='first')

# Assign colors based on membership
def get_color(halo_id):
    if halo_id in in_both:
        return 'red'
    elif halo_id in only_massive:
        return 'red'
    elif halo_id in only_mc:
        return 'blue'
    else:
        return 'black'  # fallback

df_combined['color'] = df_combined['haloId'].apply(get_color)

fig = go.Figure()

# plot original and MC sample
radius = 15
u = np.linspace(0, 2 * np.pi, 10)
v = np.linspace(0, np.pi, 5)

for i, row in df_combined.iterrows():
    x0, y0, z0 = row['x'], row['y'], row['z']
    color = row['color']  # <- Fix: get the color for this halo
    xs = radius * np.outer(np.cos(u), np.sin(v)) + x0
    ys = radius * np.outer(np.sin(u), np.sin(v)) + y0
    zs = radius * np.outer(np.ones_like(u), np.cos(v)) + z0

        # Add wireframe sphere as scatter3d lines
    for i in range(len(u)):
        fig.add_trace(go.Scatter3d(
            x=xs[i,:], y=ys[i,:], z=zs[i,:],
            mode='lines',
            line=dict(color=color, width=1),
            showlegend=False
        ))
    for j in range(len(v)):
        fig.add_trace(go.Scatter3d(
            x=xs[:,j], y=ys[:,j], z=zs[:,j],
            mode='lines',
            line=dict(color=color, width=1),
            showlegend=False
        ))




# # plot original sample: black if overlapping
# radius = 15
# u = np.linspace(0, 2 * np.pi, 10)
# v = np.linspace(0, np.pi, 5)

# # Compute pairwise distances
# from scipy.spatial import KDTree

# positions = df_combined[['x', 'y', 'z']].values
# tree = KDTree(positions)



# overlapping_flags = np.zeros(len(df_massive), dtype=bool)
# for i, pos in enumerate(positions):
#     print(i)
#     # Query all neighbors within 15 Mpc/h (excluding self by checking index)
#     idx = tree.query_ball_point(pos, r=2*radius)
#     overlapping_flags[i] = any(j != i for j in idx)


# for i, row in df_massive.iterrows():
#     x0, y0, z0 = row['x'], row['y'], row['z']
#     xs = radius * np.outer(np.cos(u), np.sin(v)) + x0
#     ys = radius * np.outer(np.sin(u), np.sin(v)) + y0
#     zs = radius * np.outer(np.ones_like(u), np.cos(v)) + z0

    
#     color = 'red' if overlapping_flags[i] else 'gray'
#     if overlapping_flags[i] :
#         print(df_massive['haloId'].iloc[i], x0, y0,z0, overlapping_flags[i], color)

#     # Add wireframe sphere as scatter3d lines
#     for i in range(len(u)):
#         fig.add_trace(go.Scatter3d(
#             x=xs[i,:], y=ys[i,:], z=zs[i,:],
#             mode='lines',
#             line=dict(color=color, width=1),
#             showlegend=False
#         ))
#     for j in range(len(v)):
#         fig.add_trace(go.Scatter3d(
#             x=xs[:,j], y=ys[:,j], z=zs[:,j],
#             mode='lines',
#             line=dict(color=color, width=1),
#             showlegend=False
#         ))

fig.update_layout(
    scene=dict(
        xaxis=dict(title='X [Mpc/h]', range=[0, 1000]),
        yaxis=dict(title='Y [Mpc/h]', range=[0, 1000]),
        zaxis=dict(title='Z [Mpc/h]', range=[0, 1000]),
        aspectmode='cube'
    ),
    width=900,
    height=700
)


def plot_box(fig, x_range, y_range, z_range, color='black', width=2):
    # Define corner points
    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range
    corners = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]

    # Define 12 edges of the box by pairs of corner indices
    edges = [
        (0,1), (1,2), (2,3), (3,0),  # bottom face
        (4,5), (5,6), (6,7), (7,4),  # top face
        (0,4), (1,5), (2,6), (3,7)   # vertical edges
    ]

    for start, end in edges:
        fig.add_trace(go.Scatter3d(
            x=[corners[start][0], corners[end][0]],
            y=[corners[start][1], corners[end][1]],
            z=[corners[start][2], corners[end][2]],
            mode='lines',
            line=dict(color=color, width=width),
            showlegend=False
        ))

plot_box(
    fig,
    x_range=(444.884, 558.946),
    y_range=(887.392, 999.998),
    z_range=(367.242, 487.275),
    color='black',
    width=3
)


fig.show()
fig.write_html(f'{OUTPUT_PATH}/plot-{MASS_TYPE}={min_mass_str}.html')



# %%
# find the clusters in the SAG calibration box

x_min, x_max = 444.884, 558.946
y_min, y_max = 887.392, 999.998
z_min, z_max = 367.242, 487.275

in_box = df_combined[
    (df_combined['x'] >= x_min) & (df_combined['x'] <= x_max) &
    (df_combined['y'] >= y_min) & (df_combined['y'] <= y_max) &
    (df_combined['z'] >= z_min) & (df_combined['z'] <= z_max)
]

print(in_box)

# output : clusters 232 and 243 are in the box


## to do:
    # plot the full box with mesh spheres at the locations of all the zoom volumes
    # plot the 10^11 haloes on the supercluster zoom
    # plot the MDPL2 filaments
    # make zooms for all superclusters
    # make plots interactive
