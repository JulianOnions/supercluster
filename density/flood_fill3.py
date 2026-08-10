import argparse
 
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
    
def flood_fill_3d(field, seed_coord, cutoff, existing_mask=None):
    """
    Performs a 3D flood fill starting from seed_coord.
    Returns a boolean mask of the connected region.
    Skips voxels already claimed by existing_mask to avoid overlap between peaks.
    """
    rows, cols, depths = field.shape
    mask = np.zeros_like(field, dtype=bool)
    
    if field[seed_coord] < cutoff:
        return mask
    
    # Skip seed if already claimed by a prior cluster
    if existing_mask is not None and existing_mask[seed_coord]:
        return mask
 
    queue = deque([seed_coord])
    mask[seed_coord] = True
    
    # 6-connectivity: faces only
    neighbors = [
        (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)
    ]
    
    while queue:
        curr_x, curr_y, curr_z = queue.popleft()
        
        for dx, dy, dz in neighbors:
            nx, ny, nz = curr_x + dx, curr_y + dy, curr_z + dz
            
            if 0 <= nx < rows and 0 <= ny < cols and 0 <= nz < depths:
                already_claimed = existing_mask is not None and existing_mask[nx, ny, nz]
                if not mask[nx, ny, nz] and not already_claimed and field[nx, ny, nz] >= cutoff:
                    mask[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
                    
    return mask
 
 
def find_top_n_peaks(field, n, min_distance=5):
    """
    Find the top N local-maximum peaks in the field, enforcing a minimum
    voxel separation between peaks so we don't pick the same cluster twice.
    """
    # Work on a copy so we can suppress found peaks
    remaining = field.copy()
    peaks = []
 
    for _ in range(n):
        pos = np.unravel_index(np.argmax(remaining), remaining.shape)
        if remaining[pos] == -np.inf:
            break  # No more valid peaks
        peaks.append(pos)
 
        # Suppress a sphere of radius min_distance around this peak
        x0, y0, z0 = pos
        r = min_distance
        x_lo, x_hi = max(0, x0 - r), min(remaining.shape[0], x0 + r + 1)
        y_lo, y_hi = max(0, y0 - r), min(remaining.shape[1], y0 + r + 1)
        z_lo, z_hi = max(0, z0 - r), min(remaining.shape[2], z0 + r + 1)
 
        xs, ys, zs = np.ogrid[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi]
        sphere = (xs - x0)**2 + (ys - y0)**2 + (zs - z0)**2 <= r**2
        remaining[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi][sphere] = -np.inf
 
    return peaks
 
 
def check_centers_in_masks(centers_path, field_shape, cluster_masks, combined_mask):
    """
    Load cluster centres from a text file (columns: n x y z in Mpc),
    convert Mpc coordinates to voxel indices assuming the box spans
    [0, box_size) Mpc with periodic boundaries, and report how many
    centres fall inside each flood-fill cluster and in the combined mask.

    The box size is inferred as the maximum coordinate value across all
    centres, rounded up to the nearest 100 Mpc (e.g. 1000 Mpc for a
    typical MUSIC/Planck box).
    """
    data = []
    with open(centers_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            n, x, y, z = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            data.append((n, x, y, z))

    if not data:
        print("\n[centers] File contained no valid rows — skipping.")
        return

    coords = np.array([(x, y, z) for _, x, y, z in data])
    ids    = np.array([n          for n, *_ in data])

    # Infer box size from the data
    max_coord = coords.max()
    box_size  = np.ceil(max_coord / 100) * 100
    nx, ny, nz = field_shape

    # Convert Mpc to voxel index
    vox = np.floor(coords / box_size * np.array([nx, ny, nz])).astype(int)
    vox[:, 0] = np.clip(vox[:, 0], 0, nx - 1)
    vox[:, 1] = np.clip(vox[:, 1], 0, ny - 1)
    vox[:, 2] = np.clip(vox[:, 2], 0, nz - 1)

    print(f"\n── Cluster-centre matching ──────────────────────────────────────")
    print(f"   Centers file  : {centers_path}")
    print(f"   Total centres : {len(data)}")
    print(f"   Inferred box  : {box_size:.0f} Mpc  ->  voxel grid {nx}x{ny}x{nz}")

    in_combined = combined_mask[vox[:, 0], vox[:, 1], vox[:, 2]]
    n_in_any = int(in_combined.sum())
    print(f"\n   In ANY flood-fill volume : {n_in_any} / {len(data)}"
          f"  ({100 * n_in_any / len(data):.1f} %)")

    print(f"\n   Per-cluster breakdown:")
    for i, mask in enumerate(cluster_masks):
        in_mask = mask[vox[:, 0], vox[:, 1], vox[:, 2]]
        n_in = int(in_mask.sum())
        hit_ids = ids[in_mask].tolist()
        print(f"     Cluster {i+1:2d}: {n_in:4d} centres"
              f"  ({100 * n_in / len(data):.1f} %)"
              + (f"  -- IDs: {hit_ids}" if hit_ids else ""))

    miss_ids = ids[~in_combined].tolist()
    if miss_ids:
        print(f"\n   Centres NOT in any cluster ({len(miss_ids)}): {miss_ids}")
    else:
        print(f"\n   All centres are inside a flood-fill cluster.")
    print(f"────────────────────────────────────────────────────────────────")


def main():
    argument_parser = argparse.ArgumentParser(description="3D Flood Fill for Cluster Detection")
    argument_parser.add_argument("input_field", type=str, help="Path to the input 3D field (.npy file)")
    argument_parser.add_argument("--cutoff", type=float, required=True, help="Cutoff value for flood fill")
    argument_parser.add_argument("--n-peaks", type=int, default=3, help="Number of top peaks to flood-fill (default: 3)")
    argument_parser.add_argument("--min-distance", type=int, default=5, help="Minimum voxel separation between peaks (default: 5)")
    argument_parser.add_argument("--plotfile", type=str, help="Path to save the plot of the results")
    argument_parser.add_argument("--clusters", type=str, help="path to the 300 clusters file") 
    args = argument_parser.parse_args()
 
    field = np.load(args.input_field)
    adensity = field.mean()
    mult = args.cutoff
    cutoff = adensity * mult
    print(f"Average density: {adensity:.4f}  |  {mult}x cutoff: {cutoff:.4f}")
 
    peaks = find_top_n_peaks(field, args.n_peaks, min_distance=args.min_distance)
    print(f"\nTop {len(peaks)} peaks found:")
    for i, p in enumerate(peaks):
        print(f"  Peak {i+1}: {p}  value={field[p]:.4f}")
 
    # Flood-fill each peak; pass accumulated mask so clusters don't overlap
    cluster_masks = []
    combined_mask = np.zeros_like(field, dtype=bool)
 
    counts = []
    for i, seed in enumerate(peaks):
        mask = flood_fill_3d(field, seed, cutoff, existing_mask=combined_mask)
        cluster_masks.append(mask)
        combined_mask |= mask
        counts.append(np.sum(mask))
        print(f"  Cluster {i+1}: {np.sum(mask):,} voxels")
 
    print(f"\nTotal voxels across all clusters: {np.sum(combined_mask):,}")

    # ── Cluster-centre matching ───────────────────────────────────────────────
    if args.clusters:
        check_centers_in_masks(args.clusters, field.shape, cluster_masks, combined_mask)

    if args.plotfile:
        print(f"Plotting results to: {args.plotfile}")
        plothistogram(counts, args.plotfile, title=f"{field.shape[0]}^3 Cutoff: {args.cutoff} x Mean  |  {len(peaks)} Peaks")

    if args.plotfile:
        plotdensity(field, cluster_masks, peaks, "Dens"+args.plotfile)
 

def plothistogram(counts, plotfile, title):
    plt.figure(figsize=(6, 4))
    plt.bar(range(1, len(counts) + 1), counts, color='blue')
    plt.xlabel('Cluster Number')
    plt.xticks(fontsize=6)
    plt.ylabel('Voxel Count')
    plt.yticks(fontsize=6)
    plt.title(title)
    plt.xticks(range(1, len(counts) + 1))
    plt.grid(axis='y', alpha=0.75)
    if plotfile:
        histfile = plotfile.rsplit('.', 1)[0] + '_histogram.png'
        plt.savefig(histfile, dpi=300)
        print(f"Histogram saved to: {histfile}")
    plt.show()
    
    
def plotdensity(field, cluster_masks, seeds, plotfile):
    colors_list = ['cyan', 'lime', 'yellow', 'magenta', 'orange']
    from matplotlib.patches import Patch
 
    field_max = field.max()
    norm_field = field / field_max if field_max > 0 else field
 
    fig = plt.figure(figsize=(15, 6))
 
    # ── 2D slice ──────────────────────────────────────────────────────────────
    # Pick the Z slice with the most combined cluster voxels for best coverage
    combined = np.zeros(field.shape, dtype=bool)
    for m in cluster_masks:
        combined |= m
    z_slice = int(np.argmax(combined.sum(axis=(0, 1))))
 
    ax2d = fig.add_subplot(121)
    im = ax2d.imshow(field[:, :, z_slice], cmap='magma', origin='lower')
    fig.colorbar(im, ax=ax2d, label='Density')
 
    for i, (mask, seed) in enumerate(zip(cluster_masks, seeds)):
        color = colors_list[i % len(colors_list)]
        sl = mask[:, :, z_slice]
        if sl.any():
            ax2d.contour(sl, colors=color, linewidths=1.5, levels=[0.5])
        ax2d.plot(seed[1], seed[0], 'o', color=color, markersize=7,
                  markeredgecolor='white', markeredgewidth=0.5,
                  label=f'Peak {i+1} ({np.sum(mask):,} vox)')
 
    ax2d.set_title(f"2D Slice (Z={z_slice}, max coverage) — All Clusters")
    ax2d.set_xlabel("Y Voxel")
    ax2d.set_ylabel("X Voxel")
    # ax2d.legend(fontsize=8)
 
    # ── 3D scatter (replaces voxels() — orders of magnitude faster) ───────────
    # Downsample dense clusters so the scatter stays responsive:
    # keep at most MAX_PTS points per cluster, chosen by highest density.
    MAX_PTS = 4_000
    ax3d = fig.add_subplot(122, projection='3d')
 
    handles = []
    for i, (mask, seed) in enumerate(zip(cluster_masks, seeds)):
        color = colors_list[i % len(colors_list)]
 
        xs, ys, zs = np.where(mask)          # voxel coordinates
        if xs.size == 0:
            continue
 
        densities = norm_field[xs, ys, zs]   # density at each voxel
 
        if xs.size > MAX_PTS:
            # Keep the highest-density voxels so structure is preserved
            idx = np.argpartition(densities, -MAX_PTS)[-MAX_PTS:]
            xs, ys, zs, densities = xs[idx], ys[idx], zs[idx], densities[idx]
 
        # Map density → alpha (0.25 … 0.85) and point size (4 … 18)
        alphas = 0.25 + 0.60 * densities
        sizes  = 4    + 14   * densities
 
        # Scatter requires per-point RGBA
        r, g, b = plt.matplotlib.colors.to_rgb(color)
        rgba = np.column_stack([
            np.full(len(xs), r),
            np.full(len(xs), g),
            np.full(len(xs), b),
            alphas,
        ])
 
        ax3d.scatter(xs, ys, zs, c=rgba, s=sizes, linewidths=0, depthshade=False)
        handles.append(Patch(color=color, label=f'Peak {i+1}'))
 
    ax3d.set_title("3D Clusters — All Peaks")
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
    # ax3d.legend(handles=handles, fontsize=8)
 
    plt.tight_layout()
    if plotfile:
        print(f"Density plot saved to: {plotfile}")
        plt.savefig(plotfile, dpi=300, bbox_inches='tight')
    plt.show()

def plotdensity_old(field, cluster_masks, seeds, plotfile):
    colors_list = ['cyan', 'lime', 'yellow', 'magenta', 'orange']
 
    fig = plt.figure(figsize=(15, 6))
 
    # --- Shared 2D slice: use the Z of the highest-value seed ---
    ax2d = fig.add_subplot(121)
    best_seed = max(seeds, key=lambda s: field[s])
    z_slice = best_seed[2]
 
    im = ax2d.imshow(field[:, :, z_slice], cmap='magma', origin='lower')
    fig.colorbar(im, ax=ax2d, label='Density')
 
    for i, (mask, seed) in enumerate(zip(cluster_masks, seeds)):
        color = colors_list[i % len(colors_list)]
        # Contour only if this cluster has any voxels in this Z slice
        if mask[:, :, z_slice].any():
            ax2d.contour(mask[:, :, z_slice], colors=color, linewidths=2, levels=[0.5])
        ax2d.plot(seed[1], seed[0], 'o', color=color, markersize=8,
                  label=f'Peak {i+1} ({np.sum(mask):,} vox)')
 
    ax2d.set_title(f"2D Slice View (Z={z_slice}) — All Clusters")
    ax2d.set_xlabel("Y Voxel")
    ax2d.set_ylabel("X Voxel")
    ax2d.legend(fontsize=8)
 
    # --- Shared 3D voxel plot ---
    ax3d = fig.add_subplot(122, projection='3d')
    norm_field = field / np.max(field)
 
    for i, (mask, seed) in enumerate(zip(cluster_masks, seeds)):
        color = colors_list[i % len(colors_list)]
        # Build RGBA face colors: use the cluster's solid color, vary alpha by density
        rgba = np.zeros((*mask.shape, 4))
        r, g, b = plt.cm.colors.to_rgb(color)
        rgba[..., 0] = r
        rgba[..., 1] = g
        rgba[..., 2] = b
        rgba[..., 3] = np.where(mask, 0.4 + 0.5 * norm_field, 0)
        ax3d.voxels(mask, facecolors=rgba, edgecolor='none')
 
    ax3d.set_title("3D Clusters — All Peaks")
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
 
    # Legend patches for 3D
    from matplotlib.patches import Patch
    handles = [Patch(color=colors_list[i % len(colors_list)], label=f'Peak {i+1}')
               for i in range(len(seeds))]
    ax3d.legend(handles=handles, fontsize=8)
 
    plt.tight_layout()
    if plotfile:
        plt.savefig(plotfile, dpi=300)
    plt.show()
 
 
main()
 
