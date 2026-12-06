import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def get_grid(filename):
    size = os.path.getsize(filename)
    # Grid size calculation based on float64 (8 bytes) plus 8 bytes for Fortran markers
    grid_size_calculated = (size - 8) // 8
    grid = round(np.cbrt(grid_size_calculated))
    
    print(f"File: {filename}, Grid size: {grid}x{grid}x{grid}")
    try:
        with open(filename, 'rb') as f:
            # Read Fortran unformatted record header [cite: 5, 10]
            record_size = np.fromfile(f, dtype=np.int32, count=1)[0]
            # Read the rhos array [cite: 5, 10, 11]
            rhos = np.fromfile(f, dtype=np.float64, count=grid**3)
            # Read record footer [cite: 10]
            _ = np.fromfile(f, dtype=np.int32, count=1) 
            # Reshape using Fortran order to match (ii, jj, kk) logic [cite: 5, 9]
            return rhos.reshape((grid, grid, grid), order='F')
    except FileNotFoundError:
        print(f"Error: File {filename} not found.")
        return None

class SliceViewer:
    """Interactive 2D slice viewer for 3D density fields."""
    def __init__(self, data, filename):
        self.data = data
        self.filename = filename
        self.index = data.shape[2] // 2  # Start in the middle of the Z-axis [cite: 9]

        self.fig, self.ax = plt.subplots(figsize=(8, 7))
        self.im = self.ax.imshow(self.data[:, :, self.index], cmap='magma', origin='lower')
        self.update_plot()

        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        print("Slice Viewer Active: Use Mouse Wheel or Arrow Keys to navigate Z-slices.")

    def update_plot(self):
        self.im.set_data(self.data[:, :, self.index])
        self.ax.set_title(f"Slice Z={self.index} | {self.filename}\n(Scroll to change)")
        self.fig.canvas.draw()

    def on_scroll(self, event):
        if event.button == 'up': self.index = min(self.index + 1, self.data.shape[2] - 1)
        else: self.index = max(self.index - 1, 0)
        self.update_plot()

    def on_key(self, event):
        if event.key == 'up': self.index = min(self.index + 1, self.data.shape[2] - 1)
        elif event.key == 'down': self.index = max(self.index - 1, 0)
        self.update_plot()

def plot_3d_density(rhos, filename):
    """Generates a 3D visualization of the densest regions."""
    # Downsample for performance (e.g., take every 4th point)
    sample_rate = 4
    data = rhos[::sample_rate, ::sample_rate, ::sample_rate]
    
    # Thresholding: Only show the top 5% densest voxels [cite: 8]
    threshold = np.percentile(data, 95)
    z, y, x = np.where(data > threshold)
    intensities = data[data > threshold]
    plotslice(x,y,z,intensities, filename)
    print(f"3D Plot: Showing {len(intensities)} points above threshold {threshold:.5e} (top 5%) max {np.max(intensities):.5e} min {np.min(intensities):.5e}")

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(x, y, z, c=intensities, cmap='magma', 
                    s=intensities/np.max(intensities), alpha=0.3)

    plt.colorbar(sc, label='Density Value', pad=0.1)
    ax.set_title(f"3D Density Peaks (Top 5%)\n{filename}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    fig.savefig(f"{filename}_3d_density.png", dpi=300)
    print(f"3D density plot saved as: {filename}_3d_density.png")
    fig2 = plt.figure(figsize=(8, 7))
    ax2 = fig2.add_subplot(111, projection='3d')
    sc2 = ax2.scatter(x, y, z, c=intensities, cmap='viridis', 
                    alpha=0.6)
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    fig2.colorbar(sc2, ax=ax2, label='Density Intensity')
    
def plotslice(x, y, z, density, filename):
    """Generates a 2D slice plot of the density field."""
    # Assume x, y, z and density are arrays of the same length
    target_z = 128
    tolerance = 5

    # Filter points where Z is within (0.4 to 0.6)
    mask = (z > (target_z - tolerance)) & (z < (target_z + tolerance))
    d = np.log10(density[mask])
    plt.scatter(x[mask], y[mask], c=density[mask], cmap='magma',s=d/np.max(d), alpha=0.3)
    plt.xlabel('X axis')
    plt.ylabel('Y axis')
    plt.title(f'Thin Slice near Z = {target_z}')
    plt.show()
    plt.savefig(f"{filename}_slice.png", dpi=300)
    print(f"Slice plot saved as: {filename}_slice.png")

def display_density(filename):
    
    rhos = get_grid(filename)
    if rhos is not None:
        # Calculate statistics similar to Fortran output [cite: 8, 9, 10]
        dmax = np.max(rhos)
        coords = np.unravel_index(np.argmax(rhos), rhos.shape) 
        izero = np.count_nonzero(rhos == 0)
        
        print(f"dmax = {dmax:.5e} at {coords}")
        print(f"density zero count = {izero}, total cells = {rhos.size}")
        
        # Open both 3D visualization and 2D Interactive Slice Viewer
        plot_3d_density(rhos, filename)
        # SliceViewer(rhos, filename)
        plt.show()
         
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python disp_density.py <filename>")
    else:
        display_density(sys.argv[1])