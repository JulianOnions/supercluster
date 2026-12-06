#from turtle import pd
import pandas as pd
import numpy as np
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import sys
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import cKDTree
from sympy import Idx

BOXSIZE = 1000.0  # Size of the simulation box in Mpc/h
DBOXSIZE = 2048.0  # Size of the original density grid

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
    def normalise_coordinates(coords):
        """Converts original coordinates to grid indices based on the shrink factor."""
        vals = np.floor((coords % BOXSIZE) / BOXSIZE * DBOXSIZE / ishrink )
        vals = np.clip(vals, 0, rhos.shape[0] - 1)  # Ensure indices are within bounds
        return vals.astype(np.int64)
    # Convert center coordinates to integer indices (assuming they are in the same units as the grid)
    normalise_factor = DBOXSIZE /(BOXSIZE*ishrink) # Assuming original grid is 2048 and rhos is the reduced grid
    x_indices = normalise_coordinates(centers['x'].values)  # Assuming centers are in the original 2048 grid units and we need to convert to 128 grid units    
    y_indices = normalise_coordinates(centers['y'].values)
    z_indices = normalise_coordinates(centers['z'].values)
    
    densities_at_centers = rhos[x_indices, y_indices, z_indices]
    
    
    rhomax = rhos.max()
    rhomin = rhos.min()
    rargmax = np.argmax(rhos)
    rhomaxpos = np.unravel_index(rargmax, rhos.shape)
    rhomaxpos_original = (rhomaxpos[0]/normalise_factor, rhomaxpos[1]/normalise_factor, rhomaxpos[2]/normalise_factor)
    print(f"Global max density: {rhomax:.2e} at position {rhomaxpos} in the averaged grid was at original position {rhomaxpos_original} in the original grid {rargmax}")
    print(f"Density grid stats: max {rhomax:.2e} min {rhomin:.2e} mean {rhos.mean():.2e} std {rhos.std():.2e}")
    # Extract density values at the specified centers densities for verification
    maxden = np.argmax(densities_at_centers)
    plot_2d_density_slice(rhos, x_indices[maxden], y_indices[maxden], z_indices[maxden], plotfile=f"center_peak_{maxden+1}.png")
    plot_2d_density_slice(rhos, rhomaxpos[0], rhomaxpos[1], rhomaxpos[2], plotfile=f"global_peak_{ishrink}.png")
    print(f"Max density at centers: {densities_at_centers[maxden]:.5e} at index {maxden} corresponding to center {centers.iloc[maxden].to_dict()}")
    maxloc = centers.iloc[maxden]
    # old_pos = maxloc/normalise_factor
    # print(f"Extracted densities at centers: Max {densities_at_centers[maxden]} at {maxloc}")
    # print(f"Old position: {maxloc} {old_pos['x']}, {old_pos['y']}, {old_pos['z']} New position: {x_indices[maxden]}, {y_indices[maxden]}, {z_indices[maxden]}")
    
    # for i, center in centers.iterrows():
    #     print(f"Center {i}: Original position ({center['x']}, {center['y']}, {center['z']}), Grid position ({x_indices[i]}, {y_indices[i]}, {z_indices[i]}), Density at center: {densities_at_centers[i]:.2e}")
    #     if i > 10:  # Limit output to first 10 centers for brevity
    #         break
    return densities_at_centers

def topN_peaks(rhos, N=10):
    """Finds the top N peaks in the 3D density grid."""
    flat_indices = np.argpartition(rhos.flatten(), -N)[-N:]
    
    x,y,z = np.unravel_index(flat_indices, rhos.shape)
    vals = rhos[z, y, x]
    print(f"Top peaks: {x[0]}, {y[0]}, {z[0]} with density {vals[0]:.2e} {flat_indices[0]}")  # Print the top peak for verification
    return list(zip(x, y, z, vals))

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
    
    plt.title(f"Density Distribution: {data.shape} {filename}")
    plt.xlabel(r"Density ($\rho$)")
    plt.ylabel("Frequency (Count)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    # Add statistics to the plot 
    plt.axvline(np.mean(data), color='red', linestyle='dashed', linewidth=1, label=f'Mean: {np.mean(data):.2e}')
    plt.legend()
    
    plt.savefig(filename, dpi=300)
    print(f"Histogram saved as {filename}")

def plot_2d_density_slice(rhos, x, y, z, plotfile):
    """Plots a 2D slice of the density grid at the specified coordinates."""
    plt.figure(figsize=(8, 6))
    plt.imshow(rhos[:, :, z], origin='lower', cmap='viridis', norm="log")
    plt.colorbar(label='Average Density')
    plt.scatter(x, y, color='red', marker='x', s=100, alpha=0.5, label='Peak Position')
    plt.title(f"2D Density Slice at z={z} (Averaged)")
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.legend()
    plt.savefig(plotfile, dpi=300)
    print(f"**** 2D density slice {x} {y} {z} density {rhos[x, y, z]:.2e} saved as {plotfile}")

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

def distance(p1, centers):
    """Calculates the distance between a point and a set of centers."""
    return np.linalg.norm(p1 - centers, axis=1)

def table_nearest(rhos, centers, peaks, normalise_factor=16, filename=None):
    """Prints a table of the nearest peaks to the centers."""
    print(f"Finding nearest peaks to centers to {filename if filename else 'stdout'}")
    
    # Build a KD-tree for the peak positions
    peak_positions = np.array([(x, y, z) for x, y, z, val in peaks])
    tree = cKDTree(peak_positions)
    with open(filename, 'w') if filename else sys.stdout as f:
        print(f"{'#Cen':<5} {'Peak Density':<10} {'Dist':<6} {'Idx':<3} {'300 Center Pos (x,y,z)':<25} {'Nearest density peak':<25} {'Original pos':<15} ", file=f)
        print("#", "-" * 95, file=f)
    
        for i, center in centers.iterrows():
            center_pos = np.array([center['x']*normalise_factor, 
                                   center['y']*normalise_factor, 
                                   center['z']*normalise_factor])  # Convert to grid units
            dist, idx = tree.query(center_pos, k=1)
            # if (i==49):
            #     dist2 = np.min(distance(center_pos, peak_positions))
            #     print(f"Debug: Center {i} original position ({center['x']}, {center['y']}, {center['z']}), grid position ({center_pos[0]}, {center_pos[1]}, {center_pos[2]}) nearest peak position {peak_positions[idx]} with distance {dist:.2f} idx {idx} and density {peaks[idx][3]:.2e} DIST {dist2}")
            nearest_peak = peaks[idx] #/normalise_factor
            censtr = f"({center['x']:6.2f}, {center['y']:6.2f}, {center['z']:6.2f})"
            neareststr = f"({nearest_peak[0]:3}, {nearest_peak[1]:3}, {nearest_peak[2]:3})"
            nearestNstr = f"({nearest_peak[0]/normalise_factor:6.2f}, {nearest_peak[1]/normalise_factor:6.2f}, {nearest_peak[2]/normalise_factor:6.2f} {nearest_peak[3]:.2e})"
            
            print(f"{int(center['haloId']):<5} {nearest_peak[3]:-10.2e} {dist:6.2f}  {idx:<3} {censtr:<25} {nearestNstr:<25} {neareststr:<15}", file=f)
    
def printsomething(peaks, normalise_factor=16, filename=None):
    with open(filename, 'w') if filename else sys.stdout as f:
        print("=" * 100, file=f)
        for i,pos in enumerate(peak_positions):
            print(f"Peak {i}: Position {pos} Density {peaks[i][3]:.2e} mapped ({pos[0]/normalise_factor:6.2f}, {pos[1]/normalise_factor:6.2f}, {pos[2]/normalise_factor:6.2f})", file=f)
            

def table_nearestInv(rhos, centers, peaks, normalise_factor=16, filename=None):
    """Prints a table of the nearest peaks to the centers."""
    print(f"Finding nearest peaks to centers to {filename if filename else 'stdout'}")
    
    # Build a KD-tree for the peak positions
    center_positions = np.array([centers['x'], centers['y'], centers['z']]).transpose()
    tree = cKDTree(center_positions)
    with open(filename, 'w') if filename else sys.stdout as f:
        print(f"{'#Cen':<5} {'Peak Density':<10} {'Dist':<6} {'Idx':<3} {'300 Center Pos (x,y,z)':<25} {'Nearest density peak':<25} {'Original pos':<15} ", file=f)
        print("#", "-" * 95, file=f)
    
        for i, peak in enumerate(peaks):
            pos = [peak[0]/normalise_factor, peak[1]/normalise_factor, peak[2]/normalise_factor]  # Peak position in 300 units
            dist, idx = tree.query(pos, k=1)
            nearest_center = center_positions[idx]
            censtr = f"({nearest_center[0]:6.2f}, {nearest_center[1]:6.2f}, {nearest_center[2]:6.2f})"
            neareststr = f"({peak[0]:3}, {peak[1]:3}, {peak[2]:3})"
            nearestNstr = f"({pos[0]:6.2f}, {pos[1]:6.2f}, {pos[2]:6.2f} {peak[3]:.2e})"
            
            print(f"{idx:<5} {peak[3]:-10.2e} {dist:6.2f}  {i:<3} {censtr:<25} {nearestNstr:<25} {neareststr:<15}", file=f)            
            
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
        
    plotfile = args.plot if args.plot else os.path.basename(args.filename).replace('.npy', '.png')

    centers = loadcenters(args.centers)
    if centers is None:
        print("Failed to load centers, exiting.")
        return
    
    avg_rhos = np.lib.format.open_memmap(args.filename)
    if 2048//avg_rhos.shape[0] != args.ishrink:
        print(f"Warning: The shrink factor {args.ishrink} does not match the expected factor based on the input file shape {avg_rhos.shape}. Expected shrink factor: {2048//avg_rhos.shape[0]}")
    print(f"Loaded averaged density grid from {args.filename} with shape {avg_rhos.shape}")
    centred_rhos = densityCenters(avg_rhos, centers, ishrink=args.ishrink)
    TOPN = 1000
    topN_peaks_list = topN_peaks(avg_rhos, N=TOPN)
    topN_peaks_list = sorted(topN_peaks_list, key=lambda x: x[3], reverse=True)  # Sort by density and take TOPN
    table_nearest(avg_rhos, centers, topN_peaks_list, normalise_factor=2048 /(1000*args.ishrink), filename=f"nearest_peaks_{2048//args.ishrink}.txt")
    table_nearestInv(avg_rhos, centers, topN_peaks_list, normalise_factor=2048 /(1000*args.ishrink), filename=f"nearest_peaksInv_{2048//args.ishrink}.txt")
    # print("Top 10 peaks in the averaged density grid:")
    normalise_factor = 2048 /(1000*args.ishrink)
    # for i, (x, y, z, val) in enumerate(topN_peaks_list):
    #     original_pos = (x/normalise_factor, y/normalise_factor, z/normalise_factor)  # Convert back to original grid units
    #     print(f"Peak {i+1}: Density {val:.2e} at grid position ({x}, {y}, {z}) corresponding to original position {original_pos}")
    x, y, z, val = topN_peaks_list[0]  # Get the top peak
    print(f"Plotting 2D density slice for the top peak at grid position ({x}, {y}, {z}) with density {val:.2e}")   
    plot_dir, plot_name = os.path.split(plotfile)
    plot_2d_density_slice(avg_rhos, x, y, z, plotfile=os.path.join(plot_dir, f"peak_{0+1}_{args.ishrink}_{plot_name}"))
    plot_density_histogram(avg_rhos, centred_rhos, plotfile)

    return
    # print(centred_rhos.shape, centred_rhos)
    if avg_rhos is not None:
        plot_3d_peaks(avg_rhos)
        plot_density_histogram(avg_rhos, centred_rhos, plotfile)
        # plot_density_histogram(centred_rhos, centred_rhos, f"centers_{plotfile}")
        plt.show()

if __name__ == "__main__":
    main()