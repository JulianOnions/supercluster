import sys
import os
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
import numpy as np

from disp_density import display_density

def find_superclusters(density_field, threshold, min_voxels=5):
    """
    Identifies superclusters using Friends-of-Friends logic on a 3D grid.
    
    Parameters:
        density_field (3D array): The scalar density values.
        threshold (float): Minimum density to be considered part of a structure.
        min_voxels (int): Minimum volume to count as a supercluster.
    """
    # Step 1: Apply threshold (Binary mask)
    # Any cell > threshold is a potential "friend"
    binary_mask = density_field > threshold
    
    # Step 2: Friends-of-Friends (Connected Component Labeling)
    # structure defines connectivity (e.g., direct faces vs. diagonals)
    # Default is 1-connectivity (faces), use np.ones((3,3,3)) for all 26 neighbors
    structure = np.ones((3, 3, 3)) 
    labeled_array, num_clusters = ndimage.label(binary_mask, structure=structure)
    
    # Step 3: Filter by size (remove small clumps)
    cluster_sizes = np.bincount(labeled_array.ravel())
    mask_size = cluster_sizes > min_voxels
    mask_size[0] = 0  # Ignore the background (index 0)
    
    # Clean the labeled array
    clean_labels = mask_size[labeled_array]
    final_labels, count = ndimage.label(clean_labels)
    
    print(f"Found {count} distinct superclusters above size {min_voxels}.")
    return final_labels

def get_grid(filename):
    size = os.path.getsize(filename)
    # Grid size calculation based on float64 (8 bytes) plus 8 bytes for Fortran markers
    grid_size_calculated = (size - 8) // 8
    grid = round(np.cbrt(grid_size_calculated))
    
    print(f"File: {filename}, Grid size: {grid}x{grid}x{grid}")
    try:
        with open(filename, 'rb') as f:
            # Read Fortran unformatted record header [cite: 5, 10]
            record_size = np.fromfile(f, dtype=np.int32, count=1)[0]
            # Read the rhos array [cite: 5, 10, 11]
            rhos = np.fromfile(f, dtype=np.float64, count=grid**3)
            # Read record footer [cite: 10]
            _ = np.fromfile(f, dtype=np.int32, count=1) 
            # Reshape using Fortran order to match (ii, jj, kk) logic [cite: 5, 9]
            return rhos.reshape((grid, grid, grid), order='F')
    except FileNotFoundError:
        print(f"Error: File {filename} not found.")
        return None

def plot_superclusters(labeled_array):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # We want to ignore the background (0) and plot each cluster
    # Get unique cluster IDs (excluding 0)
    unique_clusters = np.unique(labeled_array)[1:]
    
    # Define a color palette
    colors = plt.cm.get_cmap('tab10', len(unique_clusters))
    
    for i, cluster_id in enumerate(unique_clusters):
        # Create a mask for just this cluster
        mask = (labeled_array == cluster_id)
        
        # Plot this specific cluster
        ax.voxels(mask, facecolors=colors(i), edgecolor='none', alpha=0.6)
    
    ax.set_title(f"Found {len(unique_clusters)} Superclusters")
    plt.show()

     
def get_grid(filename):
    size = os.path.getsize(filename)
    # Grid size calculation based on float64 (8 bytes) plus 8 bytes for Fortran markers
    grid_size_calculated = (size - 8) // 8
    grid = round(np.cbrt(grid_size_calculated))
    
    print(f"File: {filename}, Grid size: {grid}x{grid}x{grid}")
    try:
        with open(filename, 'rb') as f:
            # Read Fortran unformatted record header [cite: 5, 10]
            record_size = np.fromfile(f, dtype=np.int32, count=1)[0]
            # Read the rhos array [cite: 5, 10, 11]
            rhos = np.fromfile(f, dtype=np.float64, count=grid**3)
            # Read record footer [cite: 10]
            _ = np.fromfile(f, dtype=np.int32, count=1) 
            # Reshape using Fortran order to match (ii, jj, kk) logic [cite: 5, 9]
            return rhos.reshape((grid, grid, grid), order='F')
    except FileNotFoundError:
        print(f"Error: File {filename} not found.")
        return None
   
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python disp_density.py <filename>")
    else:
        data = get_grid(sys.argv[1])
        threshold = np.percentile(data, 99.5)
        ldata = np.log10(data + 1e-10)  # Avoid log(0) issues
        th = np.average(ldata)+2*np.std(ldata)
        th = 10**th
        print(f"Density threshold for superclusters: {threshold:.5e} was {th:.5e} (log10: {np.log10(th):.5f}) (mean {np.average(ldata):.5f} std {np.std(ldata):.5f}) data max {np.max(data):.5e} data min {np.min(data):.5e}")
        clusters = find_superclusters(data, threshold=threshold, min_voxels=10)
        plot_superclusters(clusters)

