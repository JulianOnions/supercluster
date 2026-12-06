#! /usr/bin/python

import numpy as np

def make_reduced_density(input_file, output_file, shrink_factor):
    """Reads a binary density file, reduces its resolution by averaging over blocks, and writes the result to a new file."""
    rhos = np.lib.format.open_memmap(input_file, mode='r')  # Memory-map the input file for efficient access
    # Calculate the size of the original and reduced grids
    reduced_grid = rhos.shape[0] // shrink_factor
    #rescale
    print(f"Original grid shape: {rhos.shape}, Reduced grid shape: ({reduced_grid}, {reduced_grid}, {reduced_grid})")
    newgrid = rhos.reshape(reduced_grid, shrink_factor, reduced_grid, shrink_factor, reduced_grid, shrink_factor).sum(axis=(1, 3, 5), dtype=np.float64)/(shrink_factor**3)
    print(f"Completed rescaling. New grid shape: {newgrid.shape} Max density: {newgrid.max():.5e}  Min density: {newgrid.min():.5e}")
    for i in range(20):
        location = i * shrink_factor
        mean1 = rhos[location:location+shrink_factor,0:shrink_factor,0:shrink_factor].sum()/(shrink_factor**3)
        mean2 = newgrid[i,0,0]
        if not np.isclose(mean1, mean2):
            print(f"Warning: Density mismatch at block {i}. Original mean: {mean1:.5e}, Reduced mean: {mean2:.5e}")
    print(f"Density in first block of original grid: {mean1:.5e}, Density in first block of reduced grid: {mean2:.5e}")
    np.save(output_file, newgrid)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Make reduced density file by averaging over blocks.")
    parser.add_argument("input_file", help="Path to the input binary density file.")
    parser.add_argument("output_file", help="Path to the output reduced density file.")
    parser.add_argument("--shrink_factor", type=int, default=4, help="Factor by which to reduce the resolution (default: 4).")
    args = parser.parse_args()
    
    make_reduced_density(args.input_file, args.output_file, args.shrink_factor)
if __name__ == "__main__":
        main()
        