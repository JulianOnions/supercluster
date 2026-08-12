"""
compare_methods.py
==================
Compares the flood-fill cluster detection method with the Friends-of-Friends
supercluster method, using MUSIC_PLANCK centre coordinates as a common
reference catalogue.

Both methods are run on the same inputs inside this script — no pre-computed
outputs required.

Usage
-----
python compare_methods.py dmdens128.npy mdpl2_rockstar_mvir1e14.csv \
    --centers MUSIC_PLANCK_centers.txt \
    --ff-cutoff 3.0 \
    --ff-n-peaks 50 \
    --fof-b-factor 0.4 \
    --fof-centers-radius 15.0 \
    --box-size 1000.0 \
    --plotfile comparison.png
"""

import argparse
import numpy as np
import pandas as pd
from collections import deque
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PLOT2d = False  # global flag to disable 2D plots for superclusters
# ═══════════════════════════════════════════════════════════════════════════════
#  Shared utilities
# ═══════════════════════════════════════════════════════════════════════════════

def load_centers(path, box_size):
    """Load MUSIC_PLANCK centres; return (N,3) coords array and ids array."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            rows.append((int(parts[0]), float(parts[1]),
                         float(parts[2]), float(parts[3])))
    ids    = np.array([r[0] for r in rows], dtype=np.int32)
    coords = np.array([[r[1], r[2], r[3]] for r in rows], dtype=np.float64)
    print(f"  Centres loaded : {len(ids)}")
    return coords, ids


def centers_to_voxels(coords, field_shape, box_size):
    nx, ny, nz = field_shape
    vox = np.floor(coords / box_size * np.array([nx, ny, nz])).astype(int)
    vox[:, 0] = np.clip(vox[:, 0], 0, nx - 1)
    vox[:, 1] = np.clip(vox[:, 1], 0, ny - 1)
    vox[:, 2] = np.clip(vox[:, 2], 0, nz - 1)
    return vox


# ═══════════════════════════════════════════════════════════════════════════════
#  Flood-fill method
# ═══════════════════════════════════════════════════════════════════════════════

def flood_fill_3d(field, seed_coord, cutoff, existing_mask=None):
    rows, cols, depths = field.shape
    mask = np.zeros_like(field, dtype=bool)
    if field[seed_coord] < cutoff:
        return mask
    if existing_mask is not None and existing_mask[seed_coord]:
        return mask
    queue = deque([seed_coord])
    mask[seed_coord] = True
    neighbors = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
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
        x_lo, x_hi = max(0, x0-r), min(remaining.shape[0], x0+r+1)
        y_lo, y_hi = max(0, y0-r), min(remaining.shape[1], y0+r+1)
        z_lo, z_hi = max(0, z0-r), min(remaining.shape[2], z0+r+1)
        xs, ys, zs = np.ogrid[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi]
        sphere = (xs-x0)**2 + (ys-y0)**2 + (zs-z0)**2 <= r**2
        remaining[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi][sphere] = -np.inf
    return peaks


def run_flood_fill(field, vox, ids, cutoff_mult, n_peaks, min_distance):
    print(f"\n── Flood-fill  (cutoff {cutoff_mult}× mean, {n_peaks} peaks) ──────────────")
    cutoff = field.mean() * cutoff_mult

    peaks = find_top_n_peaks(field, n_peaks, min_distance=min_distance)
    print(f"  Peaks found  : {len(peaks)}")

    cluster_masks = []
    combined_mask = np.zeros_like(field, dtype=bool)
    ff_n_voxels   = []
    ff_n_centers  = []
    ff_center_ids = []

    for seed in peaks:
        mask = flood_fill_3d(field, seed, cutoff, existing_mask=combined_mask)
        combined_mask |= mask
        n_vox  = int(mask.sum())
        in_mask = mask[vox[:, 0], vox[:, 1], vox[:, 2]]
        n_cen  = int(in_mask.sum())
        cluster_masks.append(mask)
        ff_n_voxels.append(n_vox)
        ff_n_centers.append(n_cen)
        ff_center_ids.append(ids[in_mask].tolist())

    ff_n_voxels  = np.array(ff_n_voxels)
    ff_n_centers = np.array(ff_n_centers)

    # Which centres are recovered by any cluster?
    any_mask      = combined_mask[vox[:, 0], vox[:, 1], vox[:, 2]]
    n_recovered   = int(any_mask.sum())
    n_nonempty    = int((ff_n_voxels > 0).sum())
    n_with_center = int((ff_n_centers > 0).sum())

    print(f"  Non-empty clusters       : {n_nonempty} / {len(peaks)}")
    print(f"  Clusters with ≥1 centre  : {n_with_center}")
    print(f"  Centres recovered        : {n_recovered} / {len(ids)}"
          f"  ({100*n_recovered/len(ids):.1f}%)")
    print(f"  Total voxels filled      : {combined_mask.sum():,}")

    return {
        'masks'        : cluster_masks,
        'n_voxels'     : ff_n_voxels,
        'n_centers'    : ff_n_centers,
        'center_ids'   : ff_center_ids,
        'n_recovered'  : n_recovered,
        'n_nonempty'   : n_nonempty,
        'n_with_center': n_with_center,
        'combined_mask': combined_mask,
        'cutoff'       : cutoff,
        'any_mask'     : any_mask,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  FoF method
# ═══════════════════════════════════════════════════════════════════════════════

def fof_periodic(pos, linking_length, box_size):
    N = len(pos)
    tree  = cKDTree(pos, boxsize=box_size)
    pairs = tree.query_pairs(linking_length, output_type='ndarray')
    parent = np.arange(N, dtype=np.int32)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    roots = np.array([find(i) for i in range(N)])
    unique, counts = np.unique(roots, return_counts=True)
    group_of_root  = {r: (gid if cnt > 1 else -1)
                      for gid, (r, cnt) in enumerate(zip(unique, counts))}
    labels = np.array([group_of_root[roots[i]] for i in range(N)], dtype=np.int32)
    return labels, pairs


def run_fof(halo_csv, center_coords, center_ids, linking_length,
            box_size, centers_radius, min_members):
    print(f"\n── FoF  (linking length {linking_length:.3f} Mpc/h) ────────────────────────")
    df  = pd.read_csv(halo_csv)
    pos = df[['x', 'y', 'z']].values.astype(np.float64)
    print(f"  Halos loaded : {len(df):,}")

    labels, halo_pairs = fof_periodic(pos, linking_length, box_size)

    if min_members > 2:
        unique, counts = np.unique(labels[labels >= 0], return_counts=True)
        small = set(unique[counts < min_members])
        labels[np.isin(labels, list(small))] = -1

    # Build group summary
    mask   = labels >= 0
    df_g   = df[mask].copy()
    df_g['_g'] = labels[mask]
    agg = df_g.groupby('_g').agg(
        n_halos    = ('mvir', 'count'),
        mass_total = ('mvir', 'sum'),
        x_mean     = ('x',   'mean'),
        y_mean     = ('y',   'mean'),
        z_mean     = ('z',   'mean'),
    ).reset_index()

    # Match centres to groups via nearest halo
    tree = cKDTree(pos, boxsize=box_size)
    dists, idxs = tree.query(center_coords, k=1, workers=-1)
    fof_group_of_center = np.where(
        (dists <= centers_radius) & (labels[idxs] >= 0),
        labels[idxs], -1
    ).astype(np.int32)

    # Count centres per group
    sc_cen = {}
    for cid, gid in zip(center_ids, fof_group_of_center):
        if gid >= 0:
            sc_cen.setdefault(gid, []).append(int(cid))

    agg['n_centers']  = agg['_g'].map(lambda g: len(sc_cen.get(g, [])))
    agg['center_ids'] = agg['_g'].map(lambda g: sc_cen.get(g, []))
    agg = agg.sort_values('mass_total', ascending=False).reset_index(drop=True)

    # Compute FoF links directly between centres (periodic)
    ctree = cKDTree(center_coords, boxsize=box_size)
    center_links = ctree.query_pairs(linking_length, output_type='ndarray')  # shape (M,2)

    n_recovered   = int((fof_group_of_center >= 0).sum())
    n_with_center = int((agg['n_centers'] > 0).sum())
    n_groups      = len(agg)

    print(f"  FoF groups (≥{min_members} members)  : {n_groups:,}")
    print(f"  Groups with ≥1 centre    : {n_with_center}")
    print(f"  Centres recovered        : {n_recovered} / {len(center_ids)}"
          f"  ({100*n_recovered/len(center_ids):.1f}%)")

    return {
        'cat'             : agg,
        'labels'          : labels,
        'halo_pos'        : pos,
        'n_groups'        : n_groups,
        'n_recovered'     : n_recovered,
        'n_with_center'   : n_with_center,
        'group_of_center' : fof_group_of_center,
        'n_centers_arr'   : agg['n_centers'].values,
        'center_links'    : center_links,
        'halo_links'      : halo_pairs,   # all FoF pairs between halos
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Cross-method comparison
# ═══════════════════════════════════════════════════════════════════════════════

def compare(ff, fof, center_ids):
    """
    For every centre, record whether it was recovered by FF, FoF, both, or neither.
    """
    ff_hit  = ff['any_mask']                           # bool per centre
    fof_hit = fof['group_of_center'] >= 0             # bool per centre

    both    = ff_hit & fof_hit
    ff_only = ff_hit & ~fof_hit
    fof_only= ~ff_hit & fof_hit
    neither = ~ff_hit & ~fof_hit

    print("\n── Cross-method centre recovery ──────────────────────────────────")
    n = len(center_ids)
    print(f"  Both methods    : {both.sum():4d} / {n}  ({100*both.sum()/n:.1f}%)")
    print(f"  FF only         : {ff_only.sum():4d} / {n}  ({100*ff_only.sum()/n:.1f}%)")
    print(f"  FoF only        : {fof_only.sum():4d} / {n}  ({100*fof_only.sum()/n:.1f}%)")
    print(f"  Neither         : {neither.sum():4d} / {n}  ({100*neither.sum()/n:.1f}%)")

    if ff_only.sum():
        print(f"  IDs FF-only     : {center_ids[ff_only].tolist()}")
    if fof_only.sum():
        print(f"  IDs FoF-only    : {center_ids[fof_only].tolist()}")
    if neither.sum():
        print(f"  IDs neither     : {center_ids[neither].tolist()}")

    return {
        'both'    : both,
        'ff_only' : ff_only,
        'fof_only': fof_only,
        'neither' : neither,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_3d_connections(ax, fof, center_coords, center_ids, comp, args_box, GREEN, BLUE, RED, GREY):
    """
    3D plot showing:
      - All FoF halo-halo links as dim grey lines (background structure)
      - Top superclusters highlighted: coloured links + filled ellipsoid bounding volume
      - MUSIC_PLANCK centres as large markers coloured by recovery status
    """
    from scipy.spatial import ConvexHull
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.collections import PolyCollection


    ax.tick_params(colors='#aaaaaa', labelsize=5)
    ax.set_facecolor('#0d1117')
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor('#2a313c')

    halo_pos   = fof['halo_pos']
    halo_pairs = fof['halo_links']
    labels     = fof['labels']
    half_box   = args_box / 2.0
    rng        = np.random.default_rng(42)

    # ── Identify top superclusters by halo count ──────────────────────────────
    TOP_N     = 25      # number of superclusters to highlight
    MAX_LINKS = 8_000   # total background links to draw

    unique_groups, group_counts = np.unique(labels[labels >= 0], return_counts=True)
    order      = np.argsort(group_counts)[::-1]
    top_groups = set(unique_groups[order[:TOP_N]].tolist())

    # Assign a distinct colour to each top group
    palette     = plt.cm.tab20(np.linspace(0, 1, TOP_N))
    top_color   = {g: palette[k] for k, g in
                   enumerate(unique_groups[order[:TOP_N]].tolist())}

    # ── Background: all halo links in dim grey (sub-sampled) ─────────────────
    bg_mask  = ~((np.isin(labels[halo_pairs[:, 0]], list(top_groups))) |
                  (np.isin(labels[halo_pairs[:, 1]], list(top_groups))))
    bg_pairs = halo_pairs[bg_mask]
    if len(bg_pairs) > MAX_LINKS:
        bg_pairs = bg_pairs[rng.choice(len(bg_pairs), MAX_LINKS, replace=False)]

    for i, j in bg_pairs:
        p0, p1 = halo_pos[i], halo_pos[j]
        if np.any(np.abs(p1 - p0) > half_box):
            continue
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                color='#333a47', linewidth=0.2, alpha=0.35)

    # ── Highlighted superclusters: links + convex hull ────────────────────────
    legend_patches = []
    for gid, color in top_color.items():
        member_idx = np.where(labels == gid)[0]
        pts = halo_pos[member_idx]

        # Skip clusters that wrap across the box (extent > half_box)
        if np.any(pts.max(axis=0) - pts.min(axis=0) > half_box):
            continue
        if PLOT2d:
            ifig = plt.figure(figsize=(18, 11))
            ax2 = ifig.add_subplot(111)
        else:
            ifig = None
            ax2 = None
        # Draw FoF links within this supercluster
        sc_pairs = halo_pairs[
            np.isin(labels[halo_pairs[:, 0]], [gid]) &
            np.isin(labels[halo_pairs[:, 1]], [gid])
        ]
        for i, j in sc_pairs:
            p0, p1 = halo_pos[i], halo_pos[j]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                    color=color, linewidth=1.2, alpha=0.9)
            if ax2: ax2.plot([p0[0], p1[0]], [p0[1], p1[1]], 
                     color='black', linewidth=1.2, alpha=0.9)

        # Scatter member halos
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=[color], s=12, alpha=0.9, linewidths=0,
                   depthshade=False)
        if ax2: ax2.scatter(pts[:, 0], pts[:, 1], 
                    c='black', s=12, alpha=0.9, linewidths=0)
        for x, y, z in pts:
            ax.text(x, y, z, f"{gid}", fontsize=4,
                    color=color, ha='center', va='center')
            if ax2: ax2.text(x, y, f"{gid}", fontsize=4,
                     color='black', ha='right', va='center')
        # Convex hull as translucent filled faces (needs ≥4 points)
        if len(pts) >= 4:
            try:
                hull  = ConvexHull(pts)
                verts = [pts[simplex] for simplex in hull.simplices]        
                poly_kw = dict(alpha=0.12, facecolor=color[:3],
                               edgecolor=(*color[:3], 0.4), linewidth=0.3)
                ax.add_collection3d(Poly3DCollection(verts, **poly_kw))
                if ax2: ax2.add_collection3d(PolyCollection(verts, **poly_kw))
            except Exception:
                pass  # degenerate hull — skip silently

        # Label at the centroid
        cx, cy, cz = pts.mean(axis=0)
        n_h = len(member_idx)
        ax.text(cx, cy, cz, f" SC{n_h}", fontsize=5,
                color=color, ha='left', va='bottom')
        if ax2: 
            ax2.text(cx, cy, f" SC{n_h}", fontsize=5,
                 color=color, ha='left', va='bottom')
            ax2.set_title(f"Supercluster {gid}  : {n_h} halos", fontsize=10, color='#333a47')
            ifig.savefig(f"supercluster_{gid}.png", dpi=150, bbox_inches='tight')
            print(f"  Supercluster {gid}  : {n_h} halos, saved to supercluster_{gid}.png")
            plt.close(ifig)
        from matplotlib.patches import Patch
        legend_patches.append(Patch(facecolor=color, label=f'{n_h} halos'))

    # ── MUSIC_PLANCK centres ──────────────────────────────────────────────────
    color_map  = {'both': GREEN, 'ff_only': BLUE, 'fof_only': RED, 'neither': GREY}
    marker_map = {'both': 'o',   'ff_only': 's',  'fof_only': '^', 'neither': 'v'}
    for label, mask in comp.items():
        if mask.sum() == 0:
            continue
        if label == 'neither':
            continue  # skip plotting neither (too many points)
        ax.scatter(center_coords[mask, 0], center_coords[mask, 1],
                   center_coords[mask, 2],
                   c=color_map[label], s=30, alpha=1.0, linewidths=0.5,
                   edgecolors='white', marker=marker_map[label],
                   depthshade=False, zorder=10)
        for idx in np.where(mask)[0]:
            ax.text(center_coords[idx, 0], center_coords[idx, 1],
                    center_coords[idx, 2],
                    f' {center_ids[idx]}', fontsize=4,
                    color=color_map[label], alpha=0.85)

    ax.set_xlabel('x [Mpc/h]', color='#888888', fontsize=6, labelpad=1)
    ax.set_ylabel('y [Mpc/h]', color='#888888', fontsize=6, labelpad=1)
    ax.set_zlabel('z [Mpc/h]', color='#888888', fontsize=6, labelpad=1)
    ax.set_title(f'Top {TOP_N} superclusters with convex hulls', fontsize=10, color='#cccccc')

    # Two legend sections: superclusters + centre types
    from matplotlib.lines  import Line2D
    centre_handles = [
        Line2D([0],[0], marker=marker_map[k], color='w',
               markerfacecolor=color_map[k], markersize=5,
               label=k.replace('_',' ').title())
        for k in ['both','ff_only','fof_only','neither']
    ]
    ax.legend(handles=centre_handles + legend_patches,
              fontsize=5, loc='upper left', ncol=2,
              facecolor='#1a1f28', labelcolor='white',
              title='Centres / SCs', title_fontsize=5)
    ax.view_init(elev=20, azim=35)


def plot_comparison(ff, fof, comp, center_coords, center_ids,
                    ff_cutoff, fof_ll, box_size, plotfile):
    fig = plt.figure(figsize=(18, 11))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    n_total  = len(center_ids)
    args_box = box_size
    BLUE, RED, GREEN, GREY = '#2196F3', '#EF5350', '#43A047', '#9E9E9E'

    # ── 1. Centre recovery bar chart (top-left) ───────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    categories = ['Both\nmethods', 'FF\nonly', 'FoF\nonly', 'Neither']
    values     = [comp['both'].sum(), comp['ff_only'].sum(),
                  comp['fof_only'].sum(), comp['neither'].sum()]
    colors     = [GREEN, BLUE, RED, GREY]
    bars = ax.bar(categories, values, color=colors, edgecolor='white', linewidth=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(values)*0.01,
                f"{v}\n({100*v/n_total:.1f}%)",
                ha='center', va='bottom', fontsize=8)
    ax.set_ylabel("Number of centres", fontsize=9)
    ax.set_title("Centre recovery by method", fontsize=10)
    ax.set_ylim(0, max(values) * 1.28)
    ax.grid(axis='y', alpha=0.35, linestyle='--')

    # ── 2. Centres per group/cluster distribution (top-middle) ───────────────
    ax = fig.add_subplot(gs[0, 1])
    ff_cpc  = ff['n_centers'][ff['n_centers'] > 0]
    fof_cpc = fof['n_centers_arr'][fof['n_centers_arr'] > 0]
    max_c   = max(ff_cpc.max() if len(ff_cpc) else 1,
                  fof_cpc.max() if len(fof_cpc) else 1)
    bins = np.arange(1, max_c + 2) - 0.4
    ax.hist(ff_cpc,  bins=bins,        alpha=0.7, color=BLUE, label=f'FF  (n={len(ff_cpc)})',
            edgecolor='white', linewidth=0.5)
    ax.hist(fof_cpc, bins=bins + 0.4,  alpha=0.7, color=RED,  label=f'FoF (n={len(fof_cpc)})',
            edgecolor='white', linewidth=0.5)
    ax.set_xlabel("Centres per group (non-empty only)", fontsize=9)
    ax.set_ylabel("Number of groups", fontsize=9)
    ax.set_title("Centres-per-group distribution", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=0.35, linestyle='--')

    # ── 3. Cluster size distributions (top-right) ────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    ff_vox  = ff['n_voxels'][ff['n_voxels'] > 0]
    fof_halo= fof['cat']['n_halos'].values
    # Normalise to fraction of total so they're on the same y-scale
    ax2 = ax.twinx()
    ax.hist(np.log10(ff_vox + 1),  bins=25, alpha=0.65, color=BLUE,
            label='FF voxels (log₁₀)', edgecolor='white', linewidth=0.4)
    ax2.hist(fof_halo, bins=range(2, min(fof_halo.max()+2, 50)),
             alpha=0.65, color=RED, label='FoF halos/group',
             edgecolor='white', linewidth=0.4)
    ax.set_xlabel("FF: log₁₀(voxels)  /  FoF: halos per group", fontsize=8)
    ax.set_ylabel("FF count", fontsize=9, color=BLUE)
    ax2.set_ylabel("FoF count", fontsize=9, color=RED)
    ax.tick_params(axis='y', labelcolor=BLUE)
    ax2.tick_params(axis='y', labelcolor=RED)
    ax.set_title("Group size distributions", fontsize=10)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc='upper right')

    # ── 4. 3D FoF link network between centres (bottom-left) ────────────────

    ax = fig.add_subplot(gs[1, 0], projection='3d')
    ax.set_facecolor("#636669")
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor('#2a313c')
    plot_3d_connections(ax, fof, center_coords, center_ids, comp, args_box, GREEN, BLUE, RED, GREY)

    # ── 5. Cumulative centre recovery vs rank (bottom-middle) ────────────────
    ax = fig.add_subplot(gs[1, 1])
    # FF: rank clusters by n_centers descending
    ff_sorted = np.sort(ff['n_centers'])[::-1]
    fof_sorted = np.sort(fof['n_centers_arr'])[::-1]
    ff_cum  = np.cumsum(ff_sorted)
    fof_cum = np.cumsum(fof_sorted)
    ax.plot(np.arange(1, len(ff_cum)+1),  ff_cum,  color=BLUE, linewidth=1.8,
            label=f'FF ({len(ff["n_centers"])} clusters)')
    ax.plot(np.arange(1, len(fof_cum)+1), fof_cum, color=RED,  linewidth=1.8,
            label=f'FoF ({len(fof_sorted):,} groups)')
    ax.axhline(n_total, color='k', linewidth=0.8, linestyle='--', label='All centres')
    ax.set_xlabel("Rank (groups sorted by centre count)", fontsize=9)
    ax.set_ylabel("Cumulative centres recovered", fontsize=9)
    ax.set_title("Cumulative centre recovery", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.35, linestyle='--')
    ax.set_xscale('log')

    # ── 6. Summary scorecard (bottom-right) ──────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')

    ff_pct  = 100 * ff['n_recovered']  / n_total
    fof_pct = 100 * fof['n_recovered'] / n_total
    rows = [
        ['Metric', 'Flood Fill', 'FoF'],
        ['Input',  'density field', 'halo catalogue'],
        ['Groups / clusters',
         f"{ff['n_nonempty']}",
         f"{fof['n_groups']:,}"],
        ['Groups with ≥1 centre',
         f"{ff['n_with_center']}",
         f"{fof['n_with_center']:,}"],
        ['Centres recovered',
         f"{ff['n_recovered']} ({ff_pct:.1f}%)",
         f"{fof['n_recovered']} ({fof_pct:.1f}%)"],
        ['Exclusive to this method',
         f"{comp['ff_only'].sum()} ({100*comp['ff_only'].sum()/n_total:.1f}%)",
         f"{comp['fof_only'].sum()} ({100*comp['fof_only'].sum()/n_total:.1f}%)"],
        ['Recovered by both', f"{comp['both'].sum()} ({100*comp['both'].sum()/n_total:.1f}%)", '←'],
        ['Missed by both',    f"{comp['neither'].sum()} ({100*comp['neither'].sum()/n_total:.1f}%)", '←'],
    ]
    tbl = ax.table(cellText=rows[1:], colLabels=rows[0],
                   loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.auto_set_column_width(col=list(range(3)))
    tbl.scale(1, 1.7)
    # Header styling
    for j in range(3):
        tbl[(0, j)].set_facecolor('#37474F')
        tbl[(0, j)].set_text_props(color='white', fontweight='bold')
    for i in range(1, len(rows)):
        tbl[(i, 1)].set_facecolor('#E3F2FD')
        tbl[(i, 2)].set_facecolor('#FFEBEE')
    ax.set_title("Summary scorecard", fontsize=10, pad=12)

    fig.suptitle(
        f"Flood Fill (cutoff {ff_cutoff}× mean)  vs  FoF (linking length {fof_ll:.2f} Mpc/h)"
        f"  |  {n_total} reference centres",
        fontsize=12, fontweight='bold', y=1.01
    )

    if plotfile:
        plt.savefig(plotfile, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {plotfile}")
    fig2 = plt.figure(figsize=(18, 11))
    plot_3d_connections(plt.subplot(111, projection='3d'), fof, center_coords, center_ids, comp, args_box, GREEN, BLUE, RED, GREY)
    if plotfile:
        plotfile_3d = plotfile.replace('.png', '_3D.png')
        plt.savefig(plotfile_3d, dpi=150, bbox_inches='tight')
        print(f"3D plot saved to: {plotfile_3d}")
    plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Compare flood-fill vs FoF supercluster methods")
    ap.add_argument("density_field",        type=str, help="3D density field (.npy)")
    ap.add_argument("halo_csv",             type=str, help="Halo catalogue CSV (x,y,z,mvir)")
    ap.add_argument("--centers",            type=str, required=True,
                    help="MUSIC_PLANCK centres file (n x y z in Mpc)")
    ap.add_argument("--ff-cutoff",          type=float, default=3.0,
                    help="Flood-fill cutoff multiplier × mean density (default: 3.0)")
    ap.add_argument("--ff-n-peaks",         type=int,   default=50,
                    help="Number of peaks for flood fill (default: 50)")
    ap.add_argument("--ff-min-distance",    type=int,   default=5,
                    help="Min voxel distance between FF peaks (default: 5)")
    ap.add_argument("--fof-b-factor",       type=float, default=0.4,
                    help="FoF linking length as fraction of mean inter-particle distance "
                         "(default: 0.4; typical halo-finding uses 0.2, superclusters ~0.3-0.7)")
    ap.add_argument("--fof-centers-radius", type=float, default=15.0,
                    help="Max distance Mpc/h to match a centre to a FoF halo (default: 15.0)")
    ap.add_argument("--fof-min-members",    type=int,   default=2,
                    help="Min halos per FoF group (default: 2)")
    ap.add_argument("--box-size",           type=float, default=1000.0,
                    help="Periodic box side length in Mpc (default: 1000)")
    ap.add_argument("--no-plot2d",             action='store_true',
                    help="Do not plot the 2d comparison figure (default: False)")
    ap.add_argument("--plotfile",           type=str,
                    help="Path to save the comparison plot")
    args = ap.parse_args()

    print("=" * 60)
    print("  Method comparison: Flood Fill  vs  FoF")
    print("=" * 60)

    NO2d = args.no_plot2d
    # ── Load shared inputs ────────────────────────────────────────────────────
    print(f"\nLoading density field: {args.density_field}")
    field = np.load(args.density_field)
    print(f"  Shape: {field.shape}  mean: {field.mean():.4f}")

    print(f"\nLoading centres: {args.centers}")
    center_coords, center_ids = load_centers(args.centers, args.box_size)
    vox = centers_to_voxels(center_coords, field.shape, args.box_size)

    # ── Run methods ───────────────────────────────────────────────────────────
    ff  = run_flood_fill(field, vox, center_ids,
                         args.ff_cutoff, args.ff_n_peaks, args.ff_min_distance)
    # Mean inter-particle distance: d = box_size / N^(1/3)
    # Compute N from halo CSV row count
    _n_halos = sum(1 for _ in open(args.halo_csv)) - 1  # subtract header
    mean_sep = args.box_size / (_n_halos ** (1/3))
    linking_length = args.fof_b_factor * mean_sep
    print(f"\nFoF linking length: {args.fof_b_factor} × {mean_sep:.3f} Mpc/h "
          f"(mean sep) = {linking_length:.3f} Mpc/h  [{_n_halos:,} halos]")
    fof = run_fof(args.halo_csv, center_coords, center_ids,
                  linking_length, args.box_size,
                  args.fof_centers_radius, args.fof_min_members)

    # ── Cross-compare ─────────────────────────────────────────────────────────
    comp = compare(ff, fof, center_ids)

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_comparison(ff, fof, comp, center_coords, center_ids,
                    args.ff_cutoff, linking_length, args.box_size, args.plotfile)


main()
