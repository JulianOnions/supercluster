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
            nx = (curr_x + dx) % rows
            ny = (curr_y + dy) % cols
            nz = (curr_z + dz) % depths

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
    remaining = field.copy()
    peaks = []

    for _ in range(n):
        pos = np.unravel_index(np.argmax(remaining), remaining.shape)
        if remaining[pos] == -np.inf:
            break
        peaks.append(pos)

        x0, y0, z0 = pos
        r = min_distance
        x_lo, x_hi = max(0, x0 - r), min(remaining.shape[0], x0 + r + 1)
        y_lo, y_hi = max(0, y0 - r), min(remaining.shape[1], y0 + r + 1)
        z_lo, z_hi = max(0, z0 - r), min(remaining.shape[2], z0 + r + 1)

        xs, ys, zs = np.ogrid[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi]
        sphere = (xs - x0)**2 + (ys - y0)**2 + (zs - z0)**2 <= r**2
        remaining[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi][sphere] = -np.inf

    return peaks


def load_centers(centers_path, field_shape):
    """
    Parse the centres file and return voxel coordinates plus IDs.
    Box size is inferred from the data (rounded up to nearest 100 Mpc).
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
        return None, None

    coords = np.array([(x, y, z) for _, x, y, z in data])
    ids    = np.array([n          for n, *_ in data])

    max_coord = coords.max()
    box_size  = np.ceil(max_coord / 100) * 100
    nx, ny, nz = field_shape

    vox = np.floor(coords / box_size * np.array([nx, ny, nz])).astype(int)
    vox[:, 0] = np.clip(vox[:, 0], 0, nx - 1)
    vox[:, 1] = np.clip(vox[:, 1], 0, ny - 1)
    vox[:, 2] = np.clip(vox[:, 2], 0, nz - 1)

    print(f"   Centers file : {centers_path}  ({len(data)} centres)")
    print(f"   Inferred box : {box_size:.0f} Mpc  ->  voxel grid {nx}x{ny}x{nz}")

    return vox, ids


def run_at_cutoff(field, adensity, mult, n_peaks, min_distance, vox, ids):
    """
    Run peak-finding + flood fill at a single cutoff multiplier.
    Returns (absolute_cutoff, n_centres_in_any, per_cluster_counts).
    """
    cutoff = adensity * mult

    peaks = find_top_n_peaks(field, n_peaks, min_distance=min_distance)

    cluster_masks = []
    combined_mask = np.zeros_like(field, dtype=bool)
    per_cluster = []

    for seed in peaks:
        mask = flood_fill_3d(field, seed, cutoff, existing_mask=combined_mask)
        cluster_masks.append(mask)
        combined_mask |= mask
        if vox is not None:
            n_in = int(mask[vox[:, 0], vox[:, 1], vox[:, 2]].sum())
            per_cluster.append(n_in)

    n_in_any = 0
    if vox is not None:
        n_in_any = int(combined_mask[vox[:, 0], vox[:, 1], vox[:, 2]].sum())

    total_voxels = int(combined_mask.sum())

    return cutoff, n_in_any, per_cluster, total_voxels


def plot_cutoff_sweep(cutoff_mults, abs_cutoffs, n_found_list, total_voxels_list, n_total, n_peaks, plotfile, dims):
    """
    Bar chart: x = cutoff multiplier, y = number of centres inside flood-fill volumes.
    Overlaid line: total voxels across all clusters (right axis).
    """
    fig, ax = plt.subplots(figsize=(max(8, len(cutoff_mults) * 0.7), 5))

    x = np.arange(len(cutoff_mults))
    bars = ax.bar(x, n_found_list, color='steelblue', edgecolor='white', linewidth=0.6,
                  label='Centres in volumes')

    # Annotate each bar with the count and percentage
    for bar, count in zip(bars, n_found_list):
        pct = 100 * count / n_total if n_total > 0 else 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(n_found_list) * 0.01,
            f"{count}\n({pct:.1f}%)",
            ha='center', va='bottom', fontsize=7.5
        )

    # Twin axis for voxel count
    ax2 = ax.twinx()
    ax2.plot(x, total_voxels_list, color='tomato', marker='o', linewidth=1.8,
             markersize=5, label='Total voxels')
    ax2.set_ylabel("Total voxels in flood-fill volumes", fontsize=10, color='tomato')
    ax2.tick_params(axis='y', labelcolor='tomato')
    ax2.yaxis.get_major_locator().set_params(integer=True)

    # Combined legend
    handles = [bars, ax2.lines[0]]
    labels  = ['Centres in volumes', 'Total voxels']
    ax.legend(handles, labels, fontsize=8, loc='upper right')

    # x-tick labels showing multiplier and absolute cutoff
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{m:.2g}×\n({c:.3f})" for m, c in zip(cutoff_mults, abs_cutoffs)],
        fontsize=8
    )

    ax.set_xlabel("Cutoff  (multiplier × mean density  |  absolute value)", fontsize=10)
    ax.set_ylabel("Centres inside flood-fill volumes", fontsize=10)
    ax.set_title(
        f"Centres recovered vs cutoff  —  {n_peaks} peaks  |  {n_total} total centres | grid {dims}³",
        fontsize=11
    )
    ax.set_ylim(0, max(n_found_list) * 1.18 if max(n_found_list) > 0 else 1)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis='y', alpha=0.4, linestyle='--')

    plt.tight_layout()
    if plotfile:
        plt.savefig(plotfile, dpi=300, bbox_inches='tight')
        print(f"\nHistogram saved to: {plotfile}")
    plt.show()


def main():
    ap = argparse.ArgumentParser(description="3D Flood Fill — cutoff sweep")
    ap.add_argument("input_field", type=str, help="Path to the input 3D field (.npy file)")

    # Cutoff sweep arguments (all three required together)
    ap.add_argument("--cutoff-min",  type=float, required=True,
                    help="Minimum cutoff multiplier (× mean density)")
    ap.add_argument("--cutoff-max",  type=float, required=True,
                    help="Maximum cutoff multiplier (× mean density)")
    ap.add_argument("--cutoff-step", type=float, default=0.5,
                    help="Step size for cutoff sweep (default: 0.5)")

    ap.add_argument("--n-peaks",      type=int,   default=3,
                    help="Number of top peaks to flood-fill per cutoff (default: 3)")
    ap.add_argument("--min-distance", type=int,   default=5,
                    help="Minimum voxel separation between peaks (default: 5)")
    ap.add_argument("--clusters",     type=str,
                    help="Path to the cluster centres file (n x y z in Mpc)")
    ap.add_argument("--plotfile",     type=str,
                    help="Path to save the histogram image")
    args = ap.parse_args()

    field    = np.load(args.input_field)
    adensity = field.mean()
    print(f"Field shape    : {field.shape}")
    print(f"Average density: {adensity:.6f}")

    # Build the sweep range
    cutoff_mults = []
    v = args.cutoff_min
    while v <= args.cutoff_max + 1e-9:
        cutoff_mults.append(round(v, 10))
        v += args.cutoff_step
    print(f"\nCutoff sweep   : {cutoff_mults[0]} → {cutoff_mults[-1]}"
          f"  (step {args.cutoff_step},  {len(cutoff_mults)} values)")

    # Load centres once (voxel coordinates are cutoff-independent)
    vox, ids = None, None
    n_total  = 0
    if args.clusters:
        print()
        vox, ids = load_centers(args.clusters, field.shape)
        if vox is not None:
            n_total = len(ids)

    # ── Main sweep ────────────────────────────────────────────────────────────
    print(f"\n{'Mult':>7}  {'Abs cutoff':>12}  {'In volumes':>12}  {'%':>7}  {'Tot voxels':>12}")
    print("─" * 60)

    abs_cutoffs        = []
    n_found_list       = []
    total_voxels_list  = []

    for mult in cutoff_mults:
        abs_cut, n_in_any, per_cluster, total_vox = run_at_cutoff(
            field, adensity, mult, args.n_peaks, args.min_distance, vox, ids
        )
        abs_cutoffs.append(abs_cut)
        n_found_list.append(n_in_any)
        total_voxels_list.append(total_vox)

        pct = f"{100 * n_in_any / n_total:.1f}%" if n_total > 0 else "n/a"
        per_str = str(per_cluster) if per_cluster else ""
        print(f"{mult:>7.3g}  {abs_cut:>12.5f}  {n_in_any:>12}  {pct:>7}  {total_vox:>12,}  {per_str}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    if vox is not None:
        plot_cutoff_sweep(
            cutoff_mults, abs_cutoffs, n_found_list, total_voxels_list,
            n_total, args.n_peaks, args.plotfile, field.shape[0]
        )
    else:
        print("\n(No --clusters file supplied — skipping histogram)")


main()
