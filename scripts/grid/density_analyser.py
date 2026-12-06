#from turtle import pd
import pandas as pd
import numpy as np
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import sys
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def is_point_in_axis_aligned_cube(points, min_corner, max_corner):
    """
    Checks if points are inside an axis-aligned cube defined by min and max corners.

    Args:
        points (np.ndarray): Array of points with shape (N, 3).
        min_corner (np.ndarray): Minimum (x, y, z) corner of the cube.
        max_corner (np.ndarray): Maximum (x, y, z) corner of the cube.

    Returns:
        np.ndarray: Boolean array of shape (N,) where True means the point is inside.
    """
    # Ensure points array is at least 2D (handle single points correctly)
    points = np.atleast_2d(points)

    # Check if x, y, and z coordinates are all within their respective bounds
    # (points >= min_corner) & (points <= max_corner) creates a boolean array of shape (N, 3)
    # .all(axis=1) checks if all conditions (for x, y, z) are True for each point
    inside_x = (points[:, 0] >= min_corner[0]) & (points[:, 0] <= max_corner[0])
    inside_y = (points[:, 1] >= min_corner[1]) & (points[:, 1] <= max_corner[1])
    inside_z = (points[:, 2] >= min_corner[2]) & (points[:, 2] <= max_corner[2])

    return inside_x & inside_y & inside_z

def densityCenters(rhos, centers, ishrink=16):
    """
    Extracts density values at the specified centers from the 3D density grid.

    Args:
        rhos (np.ndarray): 3D array of density values.
        centers (pd.DataFrame): DataFrame containing 'x', 'y', 'z' columns for center coordinates.
        ishrink (int): Factor by which the original grid is reduced.
    Returns:
        np.ndarray: Array of density values at the specified centers.
        """
    # Convert center coordinates to integer indices (assuming they are in the same units as the grid)
    normalise_factor = 2048 /(1000*ishrink) # Assuming original grid is 2048 and rhos is the reduced grid
    x_indices = centers['x'].values*normalise_factor  # Assuming centers are in the original 2048 grid units and we need to convert to 128 grid units    
    y_indices = centers['y'].values*normalise_factor
    z_indices = centers['z'].values*normalise_factor
    
    x_indices = np.round(x_indices).astype(int)
    y_indices = np.round(y_indices).astype(int)
    z_indices = np.round(z_indices).astype(int)

    # Ensure indices are within bounds of the rhos array
    x_indices = np.clip(x_indices, 0, rhos.shape[0] - 1)
    y_indices = np.clip(y_indices, 0, rhos.shape[1] - 1)
    z_indices = np.clip(z_indices, 0, rhos.shape[2] - 1)


    # Extract density values at the specified centers
    densities_at_centers = rhos[x_indices, y_indices, z_indices]
    print(f"Extracted densities at centers: Max {densities_at_centers.max()} at {centers.iloc[np.argmax(densities_at_centers)]}")
    return densities_at_centers

def get_averaged_grid(filename, ishrink=16):
    """
    Averages a 2048^3 grid into a smaller grid (e.g., 128^3).
    Implicitly handles wrapping because the grid is a multiple of ishrink.
    """
    num_bins = 100
    vmin, vmax = 1e-12, 1e+5  # Adjust these based on your specific dmax/dmin
    bins = np.logspace(np.log10(vmin), np.log10(vmax), num_bins)
    total_counts = np.zeros(num_bins - 1, dtype=np.int64)
    zero_count = 0
    try:
        with open(filename, 'rb') as f:
            # Skip Fortran unformatted header [cite: 1]
            _ = np.fromfile(f, dtype=np.int32, count=1)
            gridx, gridy, gridz = np.fromfile(f, dtype=np.int32, count=3) 
            _ = np.fromfile(f, dtype=np.int32, count=1)
            grid = gridx  # Assuming cubic grid
            ng = grid// ishrink
            rhos = np.zeros((ng, ng, ng), dtype=np.float64) #[cite: 2]
            dmax = -1.0
            dmin = 1000.0
            iidmax, jjdmax, kkdmax = 0, 0, 0
            print(f"Reading: {filename}")
            print(f"Average {gridx}x{gridy}x{gridz} {grid}^3 into {ng}^3 blocks...")
            for kk in range(grid):
                if kk % 256 == 0: print(f"  Processing slice {kk}...")
                
                # Read slice with Fortran markers 
                size = np.fromfile(f, dtype=np.int32, count=1)
                if size != grid * grid * 4:
                    print(f"Warning: Expected slice size {grid*grid*4} bytes, got {size} bytes at slice {kk}.")
                rho_slice = np.fromfile(f, dtype=np.float32, count=grid*grid)
                rho_slice = rho_slice.reshape((grid, grid), order='C') #[cite: 2]
                _ = np.fromfile(f, dtype=np.int32, count=1)

                """                       
                # Count zeros
                zero_count += np.count_nonzero(rho_slice == 0)
                
                # Filter valid values for log-binning
                valid_vals = rho_slice[rho_slice > 0]
                
                # Compute histogram for this slice and add to total
                counts, _ = np.histogram(valid_vals, bins=bins)
                total_counts += counts

                current_max = np.max(rho_slice)
                current_min = np.min(rho_slice)
                if current_min < dmin:
                    dmin = current_min
                # If current_max > dmax, update global max and coordinates 
                if current_max > dmax:
                    dmax = current_max
                    # Use unravel_index to find the (ii, jj) coordinates
                    # Reshape to (grid, grid) in C order 'C' to match 
                    idx = np.unravel_index(np.argmax(rho_slice), (grid, grid), order='C')
                    iidmax = idx[0] # +1 for 1-based indexing 
                    jjdmax = idx[1] # [cite: 3]
                    kkdmax = kk        # [cite: 3]
"""
                # Binning logic
                kk_small = kk // ishrink
                reshaped = rho_slice.reshape(ng, ishrink, ng, ishrink, order='C')
                rhos[:, :, kk_small] += reshaped.sum(axis=(1, 3))
                if kk % 256 == 0: print(f"  Processing slice {kk} shape {rho_slice.shape} reshaped {reshaped.shape} rhos slice {rhos[:, :, kk_small].shape} ")
            print(f"Max density: {dmax:.5e} at (ii, jj, kk) = ({iidmax}, {jjdmax}, {kkdmax})")
            print(f"Min density: {dmin:.5e}")
        # Final average calculation
        rhos /= (ishrink**3)
        print(f"Completed averaging. Final grid shape: {rhos.shape} Max density: {rhos.max():.5e}  Min density: {rhos.min():.5e}, position {np.unravel_index(rhos.argmax(), rhos.shape)}")
        return rhos, bins, total_counts, zero_count
    except FileNotFoundError:
        print(f"Error: {filename} not found.")
        return None

def plot_3d_peaks(rhos):
    threshold = np.percentile(rhos, 98)
    z, y, x = np.where(rhos > threshold)
    vals = rhos[rhos > threshold]

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(x, y, z, c=vals, cmap='magma', s=vals/vals.max()*40, alpha=0.5)
    plt.colorbar(sc, label='Average Density', pad=0.1)
    ax.set_title("3D Density Peaks (Averaged)")

def plot_density_histogram(data, centers, filename):
    """Plots a histogram of the density values."""
    print("Generating histogram...")
    
    # Filter out zeros for log-scale plotting (as noted in denread.f )
    # Zeros would otherwise cause errors in log10 calculation.
    non_zero_data = data[data > 0]
    non_zero_centers = centers[centers > 0]
    
    plt.figure(figsize=(10, 6))
    
    # Using log-spaced bins for better visualization of density distributions
    bins = np.logspace(np.log10(non_zero_data.min()), np.log10(non_zero_data.max()), 100)
    cbins = bins
    print(f"Data: min {non_zero_data.min():.2e} max {non_zero_data.max():.2e} mean {non_zero_data.mean():.2e} std {non_zero_data.std():.2e}")
    print(f"Centers: min {non_zero_centers.min():.2e} max {non_zero_centers.max():.2e} mean {non_zero_centers.mean():.2e} std {non_zero_centers.std():.2e}")
    
    plt.hist(non_zero_data, bins=bins, color='skyblue', edgecolor='black', alpha=0.7)
    plt.hist(non_zero_centers, bins=cbins, color='orange', edgecolor='black', alpha=0.7)
    
    plt.xscale('log')
    plt.yscale('log')
    
    plt.title(f"Density Distribution: {filename}")
    plt.xlabel(r"Density ($\rho$)")
    plt.ylabel("Frequency (Count)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    # Add statistics to the plot 
    plt.axvline(np.mean(data), color='red', linestyle='dashed', linewidth=1, label=f'Mean: {np.mean(data):.2e}')
    plt.legend()
    
    plt.savefig(filename, dpi=300)
    print(f"Histogram saved as {filename}")


def plot_density_histogram_bins(counts, bins, filename):
    """Plots a histogram of the density values."""
    print("Generating histogram from bins...")
    
    plt.figure(figsize=(10, 6))
    plt.hist(bins[:-1], bins=bins, weights=counts, color='skyblue', edgecolor='black', alpha=0.7)
    
    plt.xscale('log')
    plt.yscale('log')
    
    plt.title(f"Density Distribution: {filename}")
    plt.xlabel(r"Density ($\rho$)")
    plt.ylabel("Frequency (Count)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    # Add statistics to the plot 
    plt.legend()
    
    plt.savefig(filename, dpi=300)
    print(f"Histogram saved as {filename}")

    
def loadcenters(filename):
    """Loads cluster centers from a text file."""
    try:
        df_massive = pd.read_csv(
        filename, 
        delim_whitespace=True, 
        comment="#",
        names=['haloId', 'x', 'y', 'z']
    )
        print(f"Loaded {len(df_massive)} cluster centers from {filename}")
        return df_massive
    except Exception as e:
        print(f"Error loading centers from {filename}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Density Analyzer")
    parser.add_argument("--centers", help="Path to the centers file", default=os.path.join(ROOT, "data", "centres", "MUSIC_PLANCK_centers.txt"))
    parser.add_argument("--ishrink", type=int, default=16, help="Shrink factor for averaging the grid") 
    parser.add_argument("--plot", help="Output filename for the histogram plot (default: <input_filename>.png)")
    parser.add_argument("filename", help="Path to the density file")
    args = parser.parse_args()
        
    plotfile = args.plot if args.plot else f"{args.filename}.png"

    centers = loadcenters(args.centers)
    if centers is None:
        print("Failed to load centers, exiting.")
        return
    
    avg_rhos, bins, total_counts, zero_count = get_averaged_grid(args.filename, ishrink=args.ishrink)
    plot_density_histogram_bins(total_counts, bins, f"orig_{plotfile}")

    centred_rhos = densityCenters(avg_rhos, centers, ishrink=args.ishrink)
    print(centred_rhos.shape, centred_rhos)
    if avg_rhos is not None:
        plot_3d_peaks(avg_rhos)
        plot_density_histogram(avg_rhos, centred_rhos, plotfile)
        # plot_density_histogram(centred_rhos, centred_rhos, f"centers_{plotfile}")
        plt.show()

if __name__ == "__main__":
    main()