#! /usr/bin/python

import numpy as np
from scipy.signal import chirp, find_peaks, peak_widths
import matplotlib.pyplot as plt
from scipy.fft import fftn, fftfreq

def calculate_sigma8(density_grid, box_size, R=8.0):
    """
    Calculates sigma_R from a 3D density contrast grid.
    density_grid: 3D array of delta = (rho - rho_bar) / rho_bar
    box_size: Physical size of the cube side (in h^-1 Mpc)
    R: Smoothing scale (default 8.0 h^-1 Mpc)
    """
    N = density_grid.shape[0]
    
    # 1. Compute the Fourier Transform of the density contrast
    delta_k = fftn(density_grid) / N**3
    
    # 2. Get the wave numbers (k)
    # k = 2 * pi * frequency
    freq = fftfreq(N, d=box_size/N)
    kx, ky, kz = np.meshgrid(freq, freq, freq)
    k = 2 * np.pi * np.sqrt(kx**2 + ky**2 + kz**2)
    
    # 3. Define the Top-Hat Window Function W(kR)
    # Handle the k=0 case to avoid division by zero
    kR = k * R
    with np.errstate(divide='ignore', invalid='ignore'):
        W_kR = 3 * (np.sin(kR) - kR * np.cos(kR)) / (kR**3)
        W_kR[k == 0] = 1.0  # Limit of W(x) as x -> 0 is 1
        
    # 4. Calculate Variance: sum of |delta_k|^2 * W(kR)^2
    # In discrete form, sigma^2 is the sum of power weighted by the window
    sigma_sq = np.sum(np.abs(delta_k)**2 * W_kR**2)
    
    return np.sqrt(sigma_sq)

# Example Usage:
# box_L = 100.0 # Mpc/h
# delta = (density_field - np.mean(density_field)) / np.mean(density_field)
# s8 = calculate_sigma8(delta, box_L)
# print(f"Measured sigma_8: {s8:.4f}")

def to300(orig, shrink):
    return orig * shrink * 1000.0 / 2048 

def findstats(input_file):
    """Reads a binary density file, works out some statistics."""
    rhos = np.lib.format.open_memmap(input_file, mode='r')  # Memory-map the input file for efficient access
    print(f"Loaded density grid from {input_file} with shape {rhos.shape}")

    print(f"Density statistics for {input_file}:")
    max_density = rhos.max()
    print(f"  Max density: {max_density:.5e}")
    min_density = rhos.min()
    print(f"  Min density: {min_density:.5e}")
    mean_density = rhos.mean()
    total_density = rhos.sum()
    volume = rhos.size
    print(f"  Volume (number of grid cells): {volume} {rhos.shape}")
    print(f"  Mean density: {mean_density:.5e}")
    print(f"  Total density: {total_density:.5e}")
    median_density = np.median(rhos)
    print(f"  Median density: {median_density:.5e}")
    std_density = rhos.std()
    print(f"  Standard deviation: {std_density:.5e}")
    print (f"  Max/Mean ratio: {max_density/mean_density:.5e}")
    print (f"  Total mass: {total_density*volume:.5e}")
    coords = np.unravel_index(np.argmax(rhos), rhos.shape) 
    to300_coords = tuple(to300(c, shrink=2048//rhos.shape[0]) for c in coords)
    print(f"  Location of max density: {coords} (scaled: {to300_coords}) with value {max_density:.5e}")
    # sigma8 = calculate_sigma8((rhos - mean_density) / mean_density, box_size=1000.0)  # Assuming box size of 1000 Mpc/h
    # print(f"  Sigma_8: {sigma8:.5e}")
    return

    non_zero_data = rhos[rhos > 0]    
    # Using log-spaced bins for better visualization of density distributions
    bins = np.logspace(np.log10(non_zero_data.min()), np.log10(non_zero_data.max()), 1000)
    plt.hist(non_zero_data, bins=bins, color='skyblue', edgecolor='black', alpha=0.7)
    plt.xscale('log')
    plt.yscale('log')
    plt.title(f"Density Distribution: {rhos.shape} {input_file}")
    plt.xlabel(r"Density ($\rho$)")
    plt.ylabel("Frequency (Count)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.show()
    histo = np.histogram(non_zero_data, bins=bins)
    hpeaks, _ = find_peaks(histo)
    max_count = histo[0].max()
    print(f"  Max count in histogram: {max_count}")

  # FWHM calculation
    half_max = max_density / 2
    above_half_max = rhos >= half_max
    if np.any(above_half_max):
        fwhm_count = np.sum(above_half_max)
        print(f"  FWHM (number of grid cells above half max): {fwhm_count}")
    else:
        print("  FWHM: No cells above half max density.")  
    peaks, _ = find_peaks(rhos.flatten(), height=half_max)
    results_half = peak_widths(rhos.flatten(), peaks, rel_height=0.5)
    results_full = peak_widths(rhos.flatten(), peaks, rel_height=1)

    print(f"  Number of peaks above half max: {len(peaks)}")
#     print(f"  Peak widths at half max: {results_half[0]}")
    plt.plot(rhos.flatten())
    plt.plot(peaks, rhos.flatten()[peaks], "x")
    plt.hlines(*results_half[1:], color="C2")
    plt.hlines(*results_full[1:], color="C3")
    plt.show()
    
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Make reduced density file by averaging over blocks.")
    parser.add_argument("input_file", help="Path to the input binary density file.")

    args = parser.parse_args()
    
    findstats(args.input_file)
if __name__ == "__main__":
        main()
        