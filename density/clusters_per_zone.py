import argparse

import numpy as np
from collections import deque
import matplotlib.pyplot as plt


def flood_fill_3d(field, seed_coord, cutoff, existing_mask=None):
    """
    Periodic 3D flood fill from seed_coord.
    Returns a boolean mask of the connected region above cutoff.
    Skips voxels already claimed by existing_mask.
    """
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
            nx = (cx + dx) % rows
            ny = (cy + dy) % cols
            nz = (cz + dz) % depths
            claimed = existing_mask is not None and existing_mask[nx, ny, nz]
            if not mask[nx, ny, nz] and not claimed and field[nx, ny, nz] >= cutoff:
                mask[nx, ny, nz] = True
                queue.append((nx, ny, nz))

    return mask


def load_centers(centers_path, field_shape):
    """
    Parse the centres file (n x y z in Mpc) and return voxel coordinates and IDs.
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


def plot_centres_per_zone(results, n_total, cutoff_mult, plotfile):
    """
    Bar chart: one bar per centre-seeded zone, showing how many other centres
    fall inside that zone. Twin axis shows zone voxel count.
    Only zones with at least one voxel are plotted.
    """
    # Filter to zones that actually filled (voxel count > 0)
    filled = [(r['id'], r['n_centres'], r['n_voxels']) for r in results if r['n_voxels'] > 0]
    if not filled:
        print("No zones with voxels above cutoff — nothing to plot.")
        return

    labels    = [str(f[0]) for f in filled]
    n_centres = [f[1]      for f in filled]
    n_voxels  = [f[2]      for f in filled]
    x = np.arange(len(filled))

    fig, ax1 = plt.subplots(figsize=(max(10, len(filled) * 0.35), 5))

    bars = ax1.bar(x, n_centres, color='steelblue', edgecolor='white',
                   linewidth=0.5, label='Centres in zone')

    ymax = max(n_centres) if max(n_centres) > 0 else 1
    for bar, count in zip(bars, n_centres):
        if count > 0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.01,
                str(int(count)),
                ha='center', va='bottom', fontsize=6
            )

    ax1.set_xlabel("Seed centre ID", fontsize=10)
    ax1.set_ylabel("Other centres inside flood-fill zone", fontsize=10, color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=max(4, 8 - len(filled) // 20), rotation=90)
    ax1.set_ylim(0, ymax * 1.22)
    ax1.yaxis.get_major_locator().set_params(integer=True)
    ax1.grid(axis='y', alpha=0.35, linestyle='--')

    ax2 = ax1.twinx()
    ax2.plot(x, n_voxels, color='tomato', marker='.', markersize=3,
             linewidth=1.4, label='Voxels in zone')
    ax2.set_ylabel("Voxels in zone", fontsize=10, color='tomato')
    ax2.tick_params(axis='y', labelcolor='tomato')

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper right')

    n_nonempty   = len(filled)
    n_with_other = sum(1 for c in n_centres if c > 0)
    ax1.set_title(
        f"Centres per seed-grown flood-fill zone  |  cutoff {cutoff_mult}× mean  |  "
        f"{n_nonempty}/{n_total} seeds filled  |  {n_with_other} zones contain ≥1 other centre",
        fontsize=9
    )

    plt.tight_layout()
    if plotfile:
        plt.savefig(plotfile, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {plotfile}")
    plt.show()


def main():
    ap = argparse.ArgumentParser(
        description="Flood fill from every cluster centre; count centres per zone."
    )
    ap.add_argument("input_field",    type=str,   help="Path to 3D density field (.npy)")
    ap.add_argument("--cutoff",       type=float, required=True,
                    help="Cutoff multiplier (× mean density)")
    ap.add_argument("--min-distance", type=int,   default=0,
                    help="Minimum voxel separation before reusing a claimed voxel (default: 0 = strict)")
    ap.add_argument("--clusters",     type=str,   required=True,
                    help="Path to cluster centres file (n x y z in Mpc)")
    ap.add_argument("--plotfile",     type=str,
                    help="Path to save the plot image")
    ap.add_argument("--tablefile",    type=str,
                    help="Path to save the printed table as text")
    ap.add_argument("--no-overlap",   action="store_true",
                    help="Prevent zones from overlapping (first-come-first-served)")
    args = ap.parse_args()

    field    = np.load(args.input_field)
    adensity = field.mean()
    cutoff   = adensity * args.cutoff
    print(f"Field shape    : {field.shape}")
    print(f"Average density: {adensity:.6f}  |  {args.cutoff}× cutoff: {cutoff:.6f}")

    vox, ids = load_centers(args.clusters, field.shape)
    n_total  = len(ids)

    # Each centre seeds its own independent flood fill.
    # With --no-overlap, a combined mask is accumulated so zones don't share voxels.
    combined_mask = np.zeros_like(field, dtype=bool) if args.no_overlap else None

    results = []
    table_lines = []

    def emit(line=""):
        print(line)
        table_lines.append(line)

    emit(f"\n{'ID':>6}  {'Seed voxel':>20}  {'Voxels':>10}  {'Centres':>9}  Above cutoff?")
    emit("─" * 68)

    for i in range(n_total):
        seed = tuple(vox[i])
        centre_id = int(ids[i])

        mask = flood_fill_3d(field, seed, cutoff, existing_mask=combined_mask)

        if combined_mask is not None and mask.any():
            combined_mask |= mask

        n_vox     = int(mask.sum())
        # Count how many OTHER centres fall inside this zone
        in_zone   = mask[vox[:, 0], vox[:, 1], vox[:, 2]]
        in_zone[i] = False          # exclude the seed itself
        n_centres = int(in_zone.sum())
        hit_ids   = ids[in_zone].tolist()
        above     = field[seed] >= cutoff

        results.append({
            'id':        centre_id,
            'seed':      seed,
            'n_voxels':  n_vox,
            'n_centres': n_centres,
            'hit_ids':   hit_ids,
            'above':     above,
        })

        id_str = f"  → {hit_ids}" if hit_ids else ""
        emit(f"{centre_id:>6}  {str(seed):>20}  {n_vox:>10,}  {n_centres:>9}  {'yes' if above else 'NO':>3}{id_str}")

    # Summary
    n_filled     = sum(1 for r in results if r['n_voxels'] > 0)
    n_with_other = sum(1 for r in results if r['n_centres'] > 0)
    total_hits   = sum(r['n_centres'] for r in results)
    emit(f"\nSeeds above cutoff that grew a zone : {n_filled} / {n_total}")
    emit(f"Zones containing ≥1 other centre    : {n_with_other}")
    emit(f"Total (seed, neighbour) hits         : {total_hits}")

    if args.tablefile:
        with open(args.tablefile, "w", encoding="utf-8") as f:
            f.write("\n".join(table_lines) + "\n")
        print(f"Table saved to: {args.tablefile}")

    plot_centres_per_zone(results, n_total, args.cutoff, args.plotfile)


main()
