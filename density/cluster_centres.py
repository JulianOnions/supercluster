import argparse

import numpy as np
from collections import deque
import matplotlib.pyplot as plt


def flood_fill_3d(field, seed_coord, cutoff, existing_mask=None):
    rows, cols, depths = field.shape
    mask = np.zeros_like(field, dtype=bool)

    if field[seed_coord] < cutoff:
        return mask
    if existing_mask is not None and existing_mask[seed_coord]:
        return mask

    queue = deque([seed_coord])
    mask[seed_coord] = True

    neighbors = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]

    while queue:
        cx, cy, cz = queue.popleft()
        for dx, dy, dz in neighbors:
            nx, ny, nz = (cx + dx) % rows, (cy + dy) % cols, (cz + dz) % depths
            claimed = existing_mask is not None and existing_mask[nx, ny, nz]
            if not mask[nx, ny, nz] and not claimed and field[nx, ny, nz] >= cutoff:
                mask[nx, ny, nz] = True
                queue.append((nx, ny, nz))

    return mask


def find_top_n_peaks(field, n, min_distance=5):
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
    data = []
    with open(centers_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            n, x, y, z = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            data.append((n, x, y, z))

    coords = np.array([(x, y, z) for _, x, y, z in data])
    ids    = np.array([n          for n, *_ in data])

    box_size = np.ceil(coords.max() / 100) * 100
    nx, ny, nz = field_shape

    vox = np.floor(coords / box_size * np.array([nx, ny, nz])).astype(int)
    vox[:, 0] = np.clip(vox[:, 0], 0, nx - 1)
    vox[:, 1] = np.clip(vox[:, 1], 0, ny - 1)
    vox[:, 2] = np.clip(vox[:, 2], 0, nz - 1)

    print(f"Centres loaded : {len(data)}  (box {box_size:.0f} Mpc, grid {nx}×{ny}×{nz})")
    return vox, ids


def plot_centres_per_cluster(centres_per_cluster, voxels_per_cluster, n_total, cutoff_mult, plotfile):
    n_clusters = len(centres_per_cluster)
    x = np.arange(1, n_clusters + 1)

    fig, ax1 = plt.subplots(figsize=(max(8, n_clusters * 0.5), 5))

    # Bars — centres per cluster
    bars = ax1.bar(x, centres_per_cluster, color='steelblue', edgecolor='white',
                   linewidth=0.6, label='Centres in cluster')

    # Annotate non-zero bars
    ymax = max(centres_per_cluster) if max(centres_per_cluster) > 0 else 1
    for bar, count in zip(bars, centres_per_cluster):
        if count > 0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.01,
                str(int(count)),
                ha='center', va='bottom', fontsize=7
            )

    ax1.set_xlabel("Cluster number", fontsize=10)
    ax1.set_ylabel("Centres inside cluster", fontsize=10, color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax1.set_xticks(x)
    ax1.set_xticklabels(x, fontsize=max(5, 9 - n_clusters // 10))
    ax1.set_ylim(0, ymax * 1.20)
    ax1.yaxis.get_major_locator().set_params(integer=True)
    ax1.grid(axis='y', alpha=0.35, linestyle='--')

    # Twin axis — voxel count per cluster
    ax2 = ax1.twinx()
    ax2.plot(x, voxels_per_cluster, color='tomato', marker='o',
             linewidth=1.6, markersize=4, label='Voxels in cluster')
    ax2.set_ylabel("Voxels in cluster", fontsize=10, color='tomato')
    ax2.tick_params(axis='y', labelcolor='tomato')

    # Combined legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper right')

    n_with = int(np.sum(np.array(centres_per_cluster) > 0))
    n_found = int(sum(centres_per_cluster))
    ax1.set_title(
        f"Centres per flood-fill cluster  |  cutoff {cutoff_mult}× mean  |  "
        f"{n_found}/{n_total} centres found in {n_with}/{n_clusters} clusters",
        fontsize=10
    )

    plt.tight_layout()
    if plotfile:
        plt.savefig(plotfile, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {plotfile}")
    plt.show()


def main():
    ap = argparse.ArgumentParser(description="Centres per flood-fill cluster")
    ap.add_argument("input_field",    type=str,   help="Path to 3D density field (.npy)")
    ap.add_argument("--cutoff",       type=float, required=True,
                    help="Cutoff multiplier (× mean density)")
    ap.add_argument("--n-peaks",      type=int,   default=3,
                    help="Number of peaks to flood-fill (default: 3)")
    ap.add_argument("--min-distance", type=int,   default=5,
                    help="Minimum voxel separation between peaks (default: 5)")
    ap.add_argument("--clusters",     type=str,   required=True,
                    help="Path to cluster centres file (n x y z in Mpc)")
    ap.add_argument("--plotfile",     type=str,
                    help="Path to save the plot image")
    args = ap.parse_args()

    field    = np.load(args.input_field)
    adensity = field.mean()
    cutoff   = adensity * args.cutoff
    print(f"Field shape    : {field.shape}")
    print(f"Average density: {adensity:.6f}  |  {args.cutoff}× cutoff: {cutoff:.6f}")

    vox, ids = load_centers(args.clusters, field.shape)
    n_total  = len(ids)

    peaks = find_top_n_peaks(field, args.n_peaks, min_distance=args.min_distance)
    print(f"\n{len(peaks)} peaks found")

    cluster_masks   = []
    combined_mask   = np.zeros_like(field, dtype=bool)
    centres_per_cluster = []
    voxels_per_cluster  = []

    print(f"\n{'Cluster':>9}  {'Peak':>20}  {'Voxels':>10}  {'Centres':>9}")
    print("─" * 56)

    for i, seed in enumerate(peaks):
        mask = flood_fill_3d(field, seed, cutoff, existing_mask=combined_mask)
        cluster_masks.append(mask)
        combined_mask |= mask

        n_vox     = int(mask.sum())
        n_centres = int(mask[vox[:, 0], vox[:, 1], vox[:, 2]].sum())
        hit_ids   = ids[mask[vox[:, 0], vox[:, 1], vox[:, 2]]].tolist()

        voxels_per_cluster.append(n_vox)
        centres_per_cluster.append(n_centres)

        id_str = f"  IDs: {hit_ids}" if hit_ids else ""
        print(f"{i+1:>9}  {str(seed):>20}  {n_vox:>10,}  {n_centres:>9}{id_str}")

    n_found = sum(centres_per_cluster)
    print(f"\nTotal centres found: {n_found} / {n_total}"
          f"  ({100*n_found/n_total:.1f}%)")

    plot_centres_per_cluster(
        centres_per_cluster, voxels_per_cluster,
        n_total, args.cutoff, args.plotfile
    )


main()
