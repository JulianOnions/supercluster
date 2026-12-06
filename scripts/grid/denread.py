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

            dmax = -np.inf
            coords = (0, 0, 0)
            izero = 0

            # Process slices (kk loop)
            for kk in range(1, grid + 1):
                if kk % 100 == 0: # Status update
                    print(f"Processing slice: {kk}")

                # Read the record header for the slice
                _ = np.fromfile(f, dtype=np.int32, count=1)
                
                # Read the 2D slice (rho)
                # Note: Fortran is column-major; NumPy is row-major by default
                rho_slice = np.fromfile(f, dtype=np.float32, count=grid*grid)
                rho_slice = rho_slice.reshape((grid, grid), order='F')
                
                # Read the record footer
                _ = np.fromfile(f, dtype=np.int32, count=1)

                # Find max in current slice
                current_max = np.max(rho_slice)
                if current_max > dmax:
                    dmax = current_max
                    # np.argmax returns flattened index, convert to 2D
                    idx = np.unravel_index(np.argmax(rho_slice, axis=None), rho_slice.shape)
                    coords = (idx[0] + 1, idx[1] + 1, kk) # +1 for Fortran parity

                # Count zeros
                izero += np.count_nonzero(rho_slice == 0)

            print(f"dmax = {dmax}")
            print(f"at {coords[0]}, {coords[1]}, {coords[2]}")
            print(f"density zero {izero}, {grid * grid * 3}")

    except FileNotFoundError:
        print(f"Error: File {filename} not found.")

if __name__ == "__main__":
    # Check if filename was provided via command line
    if len(sys.argv) < 2:
        print("Usage: python script_name.py <filename>")
    else:
        denread(sys.argv[1])
