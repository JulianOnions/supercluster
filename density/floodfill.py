import argparse

import numpy as np
from collections import deque
import matplotlib.pyplot as plt
    
def flood_fill_3d(field, seed_coord, cutoff):
    """
    Performs a 3D flood fill starting from seed_coord.
    Returns a boolean mask of the connected region.
    """
    # 1. Setup
    rows, cols, depths = field.shape
    mask = np.zeros_like(field, dtype=bool)
    
    # If the seed itself is below the cutoff, return empty mask
    if field[seed_coord] < cutoff:
        return mask
    
    queue = deque([seed_coord])
    mask[seed_coord] = True
    
    # 2. Define Neighbors (6-connectivity: faces only)
    # Use 26-connectivity if you want to include diagonals
    neighbors = [
        (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)
    ]
    
    # 3. Iterate
    while queue:
        curr_x, curr_y, curr_z = queue.popleft()
        
        for dx, dy, dz in neighbors:
            nx, ny, nz = curr_x + dx, curr_y + dy, curr_z + dz
            
            # Boundary check
            if 0 <= nx < rows and 0 <= ny < cols and 0 <= nz < depths:
                # Cutoff and "not visited" check
                if not mask[nx, ny, nz] and field[nx, ny, nz] >= cutoff:
                    mask[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
                    
    return mask

# --- Usage Example ---
# seed = (25, 25, 25) # Coordinate of a known cluster peak
# cutoff = np.mean(smoothed_field) + np.std(smoothed_field)
# cluster_mask = flood_fill_3d(smoothed_field, seed, cutoff)

def main():
    argument_parser = argparse.ArgumentParser(description="3D Flood Fill for Cluster Detection")
    argument_parser.add_argument("input_field", type=str, help="Path to the input 3D field (e.g., NIfTI file)")    
    argument_parser.add_argument("--cutoff", type=float, required=True, help="Cutoff value for flood fill")
    args = argument_parser.parse_args()
    # Load the 3D field (replace with actual loading code, e.g., using nibabel for NIfTI)
    field = np.load(args.input_field)  # Placeholder for loading the field
    adensity = field.mean()
    mult = 3
    print(f"Average density {adensity} {mult}x {adensity*mult}")
    pos = np.unravel_index(np.argmax(field), field.shape)  # Find the coordinate of the maximum value
    seed_coord = pos  # Use the coordinate of the maximum value as the seed  # field = load_3d_field(args.input_field)
    # For demonstration, let's create a synthetic 3D field
    print(f"Density maximum value: {field[pos]} at coordinate {pos}")
    cluster_mask = flood_fill_3d(field, seed_coord, adensity*mult)

    print("Cluster mask shape:", cluster_mask.shape)
    print("Number of voxels in cluster:", np.sum(cluster_mask))
    plotdensity(field, cluster_mask, seed_coord)
        
def plotdensity(field, cluster_mask, seed):    
    # --- Plotting the Results ---
    fig = plt.figure(figsize=(15, 6))

    # Subplot 1: 2D Slice view showing the flood fill boundary
    ax1 = fig.add_subplot(121)
    z_slice = seed[2] # Slice at the Z level of our seed point

    # Plot underlying density
    im = ax1.imshow(field[:, :, z_slice], cmap='magma', origin='lower')
    # Overlay the filled mask outline using a contour line
    ax1.contour(cluster_mask[:, :, z_slice], colors='cyan', linewidths=2, levels=[0.5])
    # Mark the seed point
    ax1.plot(seed[1], seed[0], 'go', markersize=8, label='Seed Point')

    ax1.set_title(f"2D Slice View (Z={z_slice}) with Cutoff Boundary")
    ax1.set_xlabel("Y Voxel")
    ax1.set_ylabel("X Voxel")
    ax1.legend()
    fig.colorbar(im, ax=ax1, label='Density')

    # Subplot 2: 3D Voxel View of the isolated structure
    ax2 = fig.add_subplot(122, projection='3d')
    # We map the face color based on the actual density inside the cluster
    colors = plt.cm.plasma(field / np.max(field))

    ax2.voxels(cluster_mask, facecolors=colors, edgecolor='none', alpha=0.6)
    ax2.set_title("3D Isolated Supercluster Volume")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")

    plt.tight_layout()
    plt.show()

main()
