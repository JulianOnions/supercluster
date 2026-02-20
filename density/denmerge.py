import numpy as np
import sys
import os

def process_density_file(input_file):
    # Parameters defined in the original code 
    grid = 2048
    ishrink = 4
    ng = grid // ishrink
    
    # Initialize the reduced grid (real*8 equivalent) [cite: 5, 6]
    rhos = np.zeros((ng, ng, ng), dtype=np.float64)
    
    dmax = 0.0
    coords = (0, 0, 0)
    izero = 0

    if not os.path.exists(input_file):
        print(f"Error: File '{input_file}' not found.")
        return

    with open(input_file, 'rb') as f:
        # Read the grid dimensions from the header 
        _ = np.fromfile(f, dtype=np.int32, count=1) 
        gridx, gridy, gridz = np.fromfile(f, dtype=np.int32, count=3)
        _ = np.fromfile(f, dtype=np.int32, count=1)
        
        print(f"Input Grid: {gridx}x{gridy}x{gridz}")
        print(f"Merging to: {ng}x{ng}x{ng} (ishrink={ishrink})")

        for kk in range(1, grid + 1):
            # Read slice with Fortran unformatted record markers [cite: 2, 7]
            _ = np.fromfile(f, dtype=np.int32, count=1)
            rho_slice = np.fromfile(f, dtype=np.float32, count=grid*grid)
            rho_slice = rho_slice.reshape((grid, grid), order='F')
            _ = np.fromfile(f, dtype=np.int32, count=1)

            # Track global max and coordinates [cite: 2, 3, 8, 9]
            current_max = np.max(rho_slice)
            if current_max > dmax:
                dmax = current_max
                idx = np.unravel_index(np.argmax(rho_slice), rho_slice.shape)
                coords = (idx[0] + 1, idx[1] + 1, kk)
            
            # Count zero-density cells [cite: 3, 9]
            izero += np.count_nonzero(rho_slice == 0)

            # Summing values into the smaller grid [cite: 9, 10]
            kk_small = (kk - 1) // ishrink
            reshaped = rho_slice.reshape(ng, ishrink, ng, ishrink, order='F')
            reduced_slice = reshaped.sum(axis=(1, 3))
            rhos[:, :, kk_small] += reduced_slice

    print(f"\nResults for {input_file}:")
    print(f"dmax = {dmax:.5e} at {coords}")
    print(f"density zero count = {izero}")

    # Save the merged result [cite: 10, 11]
    output_file = f"merged_{input_file}"
    with open(output_file, 'wb') as f_out:
        record_size = rhos.size * rhos.itemsize
        np.array([record_size], dtype=np.int32).tofile(f_out)
        print(f"Saving merged density to {output_file} with record size {record_size} bytes {rhos.size} of {rhos.itemsize} bytes each {rhos.dtype}")
        rhos.tofile(f_out)
        np.array([record_size], dtype=np.int32).tofile(f_out)
    print(f"Merged file saved as: {output_file}")
    csvfile = f"merged_{input_file}.csv"
    with open(csvfile, 'w') as f_csv:
        f_csv.write(f"x,y,z,density for {ng} grid\n")
        np.savetxt(f_csv, rhos.flatten(), delimiter=',')
    print(f"Merged CSV file saved as: {csvfile}")

if __name__ == "__main__":
    # Check if filename was provided via command line
    if len(sys.argv) < 2:
        print("Usage: python script_name.py <filename>")
    else:
        process_density_file(sys.argv[1])