import numpy as np
import os
import sys

def get_grid(filename):
    size = os.path.getsize(filename)  # Each float32 is 4 bytes
    grid = np.cbrt(size / 8).astype(int)
    print(f"File: {filename}, Size: {size} floats, Grid size: {grid}x{grid}x{grid}")
    try:
        with open(filename, 'rb') as f:
            record_size = np.fromfile(f, dtype=np.int32, count=1)[0]
            print(f"Record size (header): {record_size/8} bytes")
            ngrid = np.cbrt(record_size / 8)  # Each float64 is 8 bytes
            if ngrid != grid:
                print(f"Warning: Calculated grid size {ngrid} does not match expected {grid}.")
            rhos = np.fromfile(f, dtype=np.float64, count=grid**3)
            if rhos.size != grid**3:
                print(f"Warning: Expected {grid**3} density values, but got {rhos.size}.")
            check = np.fromfile(f, dtype=np.int32, count=1)  # Read footer if present
            if check[0] != record_size:
                print(f"Warning: Record size mismatch. Header: {record_size}, Footer: {check[0]}")
            return rhos.reshape((grid, grid, grid))
    except FileNotFoundError:
            print(f"Error: File {filename} not found.")
  
def display_density(filename):
    rhos = get_grid(filename)
    if rhos is not None:
        dmax = np.max(rhos)
        coords = np.unravel_index(np.argmax(rhos), rhos.shape)
        izero = np.count_nonzero(rhos == 0)
        print(f"dmax = {dmax:.5e} at {coords}")
        print(f"density zero count = {izero}, total cells = {rhos.size}") 
         
if __name__ == "__main__":
    # Check if filename was provided via command line
    if len(sys.argv) < 2:
        print("Usage: python script_name.py <filename>")
    else:
        display_density(sys.argv[1])    
        