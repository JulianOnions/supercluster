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

 
main()
 
