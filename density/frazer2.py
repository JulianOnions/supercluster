#! /usr/bin/python

from matplotlib.pyplot import grid
import numpy as np
import os
import sys

def denread(filename):
    grid = 2048
    
    try:
        with open(filename, 'rb') as f:
            # Fortran unformatted files often have 'headers' (4-byte integers) 
            # indicating the size of the record. We skip/read accordingly.
            # Reading gridx, gridy, gridz (integers)
            _ = np.fromfile(f, dtype=np.int32, count=1) # Record header
            grid_dims = np.fromfile(f, dtype=np.int32, count=3)
            _ = np.fromfile(f, dtype=np.int32, count=1) # Record footer
            
            gridx, gridy, gridz = grid_dims
            print(f"Grid dimensions: {gridx}, {gridy}, {gridz}")
            rho_3d = np.zeros((grid, grid, grid), dtype=np.float32)
            dmax = -np.inf
            coords = (0, 0, 0)
            izero = 0

            # Process slices (kk loop)
            for kk in range(0, grid):
                if kk % 100 == 0: # Status update
                    print(f"Processing slice: {kk}")

                # Read the record header for the slice
                hdr = np.fromfile(f, dtype=np.int32, count=1)
                if hdr != grid * grid * 4: # Each float32 is 4 bytes
                    print(f"Warning: Unexpected record size {hdr} at slice {kk}. Expected {grid * grid * 4}.")  
                
                # Read the 2D slice (rho)
                # Note: Fortran is column-major; NumPy is row-major by default
                # rho_slice = np.fromfile(f, dtype=np.float32, count=grid*grid)
                # rho_slice = rho_slice.reshape((grid, grid), order='F')
                rho_3d[:, :, kk] = np.fromfile(f, dtype=np.float32, count=grid*grid).reshape((grid, grid), order='F')
                # Read the record footer
                _ = np.fromfile(f, dtype=np.int32, count=1)

            return rho_3d

    except FileNotFoundError:
        sys.exit(f"Error: File {filename} not found.")

 
def plot_density_histogram(data, filename):
    """Plots a histogram of the density values."""
    print("Generating histogram...")
    
    # Filter out zeros for log-scale plotting (as noted in denread.f )
    # Zeros would otherwise cause errors in log10 calculation.
    non_zero_data = data[data > 0]
    
    plt.figure(figsize=(10, 6))
    
    # Using log-spaced bins for better visualization of density distributions
    bins = np.logspace(np.log10(non_zero_data.min()), np.log10(non_zero_data.max()), 100)
    
    plt.hist(non_zero_data, bins=bins, color='skyblue', edgecolor='black', alpha=0.7)
    
    plt.xscale('log')
    plt.yscale('log')
    
    plt.title(f"Density Distribution: {filename}")
    plt.xlabel(r"Density ($\rho$)")
    plt.ylabel("Frequency (Count)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    # Add statistics to the plot 
    plt.axvline(np.mean(data), color='red', linestyle='dashed', linewidth=1, label=f'Mean: {np.mean(data):.2e}')
    plt.legend()
    
    output_name = f"histogramfull_{os.path.basename(filename)}.png"
    plt.savefig(output_name, dpi=300)
    print(f"Histogram saved as {output_name}")
    plt.show()
     
if __name__ == "__main__":
    # Check if filename was provided via command line
    if len(sys.argv) < 2:
        print("Usage: python script_name.py <filename>")
    else:
        filename = sys.argv[1]
        grid_data = denread(filename)
        if grid_data is not None:
            print(f"Grid data shape: {grid_data.shape}")
            plot_density_histogram(grid_data, filename)
        print(f"Saving grid data to {filename}.npy")
        np.save(f"{filename}.npy", grid_data)
        