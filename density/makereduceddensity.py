import pandas as pd
import numpy as np
import os
import sys
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def get_averaged_grid(filename, ishrink=16):
    """
    Averages a 2048^3 grid into a smaller grid (e.g., 128^3).
    Implicitly handles wrapping because the grid is a multiple of ishrink.
    """
    try:
        with open(filename, 'rb') as f:
            # Skip Fortran unformatted header [cite: 1]
            sizeg = np.fromfile(f, dtype=np.int32, count=1)
            gridx, gridy, gridz = np.fromfile(f, dtype=np.int32, count=3)
            sizegx =np.fromfile(f, dtype=np.int32, count=1) 
            if sizeg != sizegx :
                print(f"Warning: Expected header size {sizeg} bytes got {sizegx} bytes.")
            grid = gridx  # Assuming cubic grid
            ng = grid// ishrink
            rhos = np.zeros((ng, ng, ng), dtype=np.float32) #[cite: 2]

            print(f"Reading: {filename}")
            print(f"Average {gridx}x{gridy}x{gridz} {grid}^3 into {ng}^3 blocks...")
            for kk in range(grid):
                if kk % 256 == 0: print(f"  Processing slice {kk}...")
                
                # Read slice with Fortran markers 
                size = np.fromfile(f, dtype=np.int32, count=1)
                if size != grid * grid * 4:
                    print(f"Warning: Expected slice size {grid*grid*4} bytes, got {size} bytes at slice {kk}.")
                rho_slice = np.fromfile(f, dtype=np.float32, count=grid*grid)
                rho_slice = rho_slice.reshape((grid, grid))
                xsize = np.fromfile(f, dtype=np.int32, count=1)
                if xsize != size:
                    print(f"Warning: Expected footer size {size} bytes, got {xsize} bytes at slice {kk}.")
                # if kk == 0:
                #     print(f"First slice stats: max {rho_slice}")
                # Binning logic
                kk_small = kk // ishrink
                reshaped = rho_slice.reshape(ng, ishrink, ng, ishrink)
                rhos[:, :, kk_small] += reshaped.sum(axis=(1, 3)).transpose() #[cite: 2, 4, 5]
                if kk % 256 == 0: print(f"  Processing slice {kk} shape {rho_slice.shape} reshaped {reshaped.shape} rhos slice {rhos[:, :, kk_small].shape} ")
        # Final average calculation
        rhos /= (ishrink**3)
        mrho = np.unravel_index(rhos.argmax(), rhos.shape)
        print(f"Completed averaging. Final grid shape: {rhos.shape} Max density: {rhos.max():.5e}  Min density: {rhos.min():.5e}, position {mrho}")
        mrho_original = (mrho[0]*ishrink/2048*1000, mrho[1]*ishrink/2048*1000, mrho[2]*ishrink/2048*1000)
        print(f"Max density in original grid at position {mrho_original} with density {rhos.max():.5e}")
        return rhos
    except FileNotFoundError:
        print(f"Error: {filename} not found.")
        return None
    
def main():
    parser = argparse.ArgumentParser(description="Density Analyzer")
    parser.add_argument("--ishrink", type=int, default=16, help="Shrink factor for averaging the grid") 
    parser.add_argument("filename", help="Path to the density file")
    parser.add_argument("output", help="Path to the output file")
    args = parser.parse_args()
    avg_rhos  = get_averaged_grid(args.filename, ishrink=args.ishrink)
    np.save(args.output, avg_rhos)
    print(f"Averaged grid saved to {args.output}")

if __name__ == "__main__":
    main()