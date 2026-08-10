"""
Friends-of-Friends supercluster finder with MUSIC_PLANCK centre cross-match.

Reads a halo catalogue (Rockstar CSV with columns x, y, z in Mpc/h and mvir
in Msun/h), links halos with FoF, then optionally cross-matches an external
centres file (n x y z in Mpc) to count how many centres fall in each
supercluster and how many superclusters contain at least one centre.

Usage
-----
python fof_superclusters.py mdpl2_rockstar_mvir1e14.csv \
    --linking-length 15.0 \
    --box-size 1000.0 \
    --min-members 2 \
    --centers MUSIC_PLANCK_centers.txt \
    --centers-radius 15.0 \
    --output superclusters.csv \
    --plotfile supercluster_summary.png
"""

import argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt


# ── FoF with periodic boundaries ─────────────────────────────────────────────

def fof_periodic(pos, linking_length, box_size):
    N = len(pos)
    tree = cKDTree(pos, boxsize=box_size)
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
    return labels


# ── Load MUSIC_PLANCK centres ─────────────────────────────────────────────────

def load_centers(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
    df = pd.DataFrame(rows, columns=['center_id', 'x', 'y', 'z'])
    print(f"Centres loaded : {len(df)}  "
          f"(x {df.x.min():.1f}–{df.x.max():.1f}  "
          f"y {df.y.min():.1f}–{df.y.max():.1f}  "
          f"z {df.z.min():.1f}–{df.z.max():.1f}  Mpc)")
    return df


# ── Cross-match centres → superclusters ──────────────────────────────────────

def match_centers_to_superclusters(centers_df, halo_df, labels, radius, box_size):
    """
    For each MUSIC_PLANCK centre, find the nearest halo (periodic) within
    `radius` Mpc. If that halo belongs to a supercluster, assign the centre
    to that supercluster.

    Returns
    -------
    centers_df : input df with added columns  nearest_halo_dist, supercluster_id
    sc_center_counts : dict  supercluster_id -> list of matched center_ids
    """
    halo_pos   = halo_df[['x', 'y', 'z']].values.astype(np.float64)
    center_pos = centers_df[['x', 'y', 'z']].values.astype(np.float64)

    tree = cKDTree(halo_pos, boxsize=box_size)
    dists, idxs = tree.query(center_pos, k=1, workers=-1)

    matched_sc = []
    for dist, hi in zip(dists, idxs):
        if dist <= radius and labels[hi] >= 0:
            matched_sc.append(int(labels[hi]))
        else:
            matched_sc.append(-1)

    centers_df = centers_df.copy()
    centers_df['nearest_halo_dist'] = dists
    centers_df['fof_group']         = matched_sc

    # Map raw FoF group id -> supercluster rank (1-based, sorted by mass)
    # We don't have the rank here yet; we'll join after building the catalogue.
    sc_center_map = {}
    for cid, gid in zip(centers_df['center_id'], matched_sc):
        if gid >= 0:
            sc_center_map.setdefault(gid, []).append(int(cid))

    return centers_df, sc_center_map


# ── Summary catalogue ─────────────────────────────────────────────────────────

def build_catalogue(df, labels, box_size, sc_center_map, group_id_to_rank):
    mask   = labels >= 0
    df_grp = df[mask].copy()
    df_grp['_group'] = labels[mask]

    agg = df_grp.groupby('_group').agg(
        n_halos    = ('mvir', 'count'),
        mass_total = ('mvir', 'sum'),
        mass_max   = ('mvir', 'max'),
        x_mean     = ('x',   'mean'),
        y_mean     = ('y',   'mean'),
        z_mean     = ('z',   'mean'),
        x_min      = ('x',   'min'),
        x_max      = ('x',   'max'),
        y_min      = ('y',   'min'),
        y_max      = ('y',   'max'),
        z_min      = ('z',   'min'),
        z_max      = ('z',   'max'),
    ).reset_index()

    agg['extent_mpc'] = np.sqrt(
        (agg['x_max'] - agg['x_min'])**2 +
        (agg['y_max'] - agg['y_min'])**2 +
        (agg['z_max'] - agg['z_min'])**2
    )

    # Attach centre counts using raw FoF group id
    agg['n_centers']   = agg['_group'].map(lambda g: len(sc_center_map.get(g, [])))
    agg['center_ids']  = agg['_group'].map(lambda g: sc_center_map.get(g, []))

    agg = agg.sort_values('mass_total', ascending=False).reset_index(drop=True)
    agg.index += 1
    agg.index.name = 'supercluster_id'

    return agg


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_results(cat, linking_length, n_centers_total, plotfile):
    has_centers = 'n_centers' in cat.columns and n_centers_total > 0

    ncols = 4 if has_centers else 3
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))

    # 1. Membership histogram
    ax = axes[0]
    ax.hist(cat['n_halos'], bins=range(2, min(cat['n_halos'].max() + 2, 80)),
            color='steelblue', edgecolor='white', linewidth=0.5)
    ax.set_xlabel("Halos per supercluster", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Membership distribution", fontsize=10)
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=0.4, linestyle='--')

    # 2. Total mass histogram
    ax = axes[1]
    ax.hist(np.log10(cat['mass_total']), bins=30,
            color='tomato', edgecolor='white', linewidth=0.5)
    ax.set_xlabel(r"$\log_{10}(M_{\rm total}\ [M_\odot/h])$", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Supercluster total mass", fontsize=10)
    ax.grid(axis='y', alpha=0.4, linestyle='--')

    # 3. Extent histogram
    ax = axes[2]
    ax.hist(cat['extent_mpc'], bins=30,
            color='mediumseagreen', edgecolor='white', linewidth=0.5)
    ax.set_xlabel("Extent [Mpc/h]", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Supercluster extent (diagonal)", fontsize=10)
    ax.grid(axis='y', alpha=0.4, linestyle='--')

    # 4. MUSIC_PLANCK centres per supercluster (only superclusters that have ≥1)
    if has_centers:
        ax = axes[3]
        with_centers = cat[cat['n_centers'] > 0]['n_centers']
        bins = range(1, with_centers.max() + 2)
        ax.hist(with_centers, bins=bins,
                color='mediumpurple', edgecolor='white', linewidth=0.5)
        ax.set_xlabel("MUSIC_PLANCK centres per supercluster", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title("Centres per matched supercluster", fontsize=10)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(axis='y', alpha=0.4, linestyle='--')

        n_matched_sc = int((cat['n_centers'] > 0).sum())
        n_matched_c  = int(cat['n_centers'].sum())
        ax.set_title(
            f"Centres per matched SC\n"
            f"{n_matched_c}/{n_centers_total} centres in {n_matched_sc} SCs",
            fontsize=9
        )

    n_sc  = len(cat)
    n_halo_in_sc = cat['n_halos'].sum()
    fig.suptitle(
        f"FoF superclusters  |  linking length {linking_length} Mpc/h  |  "
        f"{n_sc} superclusters  |  {n_halo_in_sc:,} halos linked",
        fontsize=11, y=1.01
    )
    plt.tight_layout()
    if plotfile:
        plt.savefig(plotfile, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {plotfile}")
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="FoF supercluster finder")
    ap.add_argument("input_csv",          type=str)
    ap.add_argument("--linking-length",   type=float, default=15.0)
    ap.add_argument("--box-size",         type=float, default=1000.0)
    ap.add_argument("--min-members",      type=int,   default=2)
    ap.add_argument("--centers",          type=str,
                    help="MUSIC_PLANCK centres file (n x y z in Mpc)")
    ap.add_argument("--centers-radius",   type=float, default=15.0,
                    help="Max distance (Mpc/h) to nearest halo for centre match (default: 15)")
    ap.add_argument("--output",           type=str,   default="superclusters.csv")
    ap.add_argument("--plotfile",         type=str)
    ap.add_argument("--min-centers",      type=int,   default=0,
                    help="Skip superclusters with fewer than N MUSIC_PLANCK centres (default: 0 = show all)")
    args = ap.parse_args()

    # ── Load halos ────────────────────────────────────────────────────────────
    print(f"Loading {args.input_csv} ...")
    df = pd.read_csv(args.input_csv)
    pos = df[['x', 'y', 'z']].values.astype(np.float64)
    print(f"  {len(df):,} halos  |  box {args.box_size} Mpc/h  |  "
          f"linking length {args.linking_length} Mpc/h")

    # ── FoF ───────────────────────────────────────────────────────────────────
    print("Running FoF ...")
    labels = fof_periodic(pos, args.linking_length, args.box_size)

    n_in_groups  = int((labels >= 0).sum())
    n_singletons = int((labels < 0).sum())
    raw_groups   = len(np.unique(labels[labels >= 0]))
    print(f"  {raw_groups} raw groups  |  {n_in_groups:,} linked  |  "
          f"{n_singletons:,} singletons")

    if args.min_members > 2:
        unique, counts = np.unique(labels[labels >= 0], return_counts=True)
        small = set(unique[counts < args.min_members])
        labels[np.isin(labels, list(small))] = -1

    # ── Cross-match centres ───────────────────────────────────────────────────
    centers_df     = None
    sc_center_map  = {}
    n_centers_total = 0

    if args.centers:
        print(f"\nCross-matching centres from {args.centers} ...")
        centers_df = load_centers(args.centers)
        n_centers_total = len(centers_df)
        centers_df, sc_center_map = match_centers_to_superclusters(
            centers_df, df, labels, args.centers_radius, args.box_size
        )
        n_matched = int((centers_df['fof_group'] >= 0).sum())
        n_matched_sc = len(sc_center_map)
        print(f"  {n_matched}/{n_centers_total} centres matched to a supercluster halo "
              f"within {args.centers_radius} Mpc/h")
        print(f"  {n_matched_sc} superclusters contain ≥1 centre")

    # ── Build catalogue ───────────────────────────────────────────────────────
    cat = build_catalogue(df, labels, args.box_size, sc_center_map, {})

    # ── Filter by minimum centre membership ──────────────────────────────────
    if args.min_centers > 0:
        before = len(cat)
        cat = cat[cat["n_centers"] >= args.min_centers]
        print(f"\nFiltered to superclusters with ≥{args.min_centers} centres: "
              f"{len(cat)} / {before}")

    print(f"\n{len(cat)} superclusters (≥{args.min_members} members)")
    print(f"  Largest : {cat.iloc[0]['n_halos']:.0f} halos  "
          f"mass {cat.iloc[0]['mass_total']:.3e} Msun/h  "
          f"extent {cat.iloc[0]['extent_mpc']:.1f} Mpc/h")
    print(f"  Halos in superclusters : {cat['n_halos'].sum():,} / {len(df):,} "
          f"({100*cat['n_halos'].sum()/len(df):.1f}%)")

    if args.centers:
        n_sc_with = int((cat['n_centers'] > 0).sum())
        n_c_in_sc = int(cat['n_centers'].sum())
        print(f"\n  MUSIC_PLANCK centres matched : {n_c_in_sc} / {n_centers_total} "
              f"({100*n_c_in_sc/n_centers_total:.1f}%)")
        print(f"  Superclusters with ≥1 centre : {n_sc_with} / {len(cat)}")

        print(f"\nTop superclusters by total mass (showing centre membership):\n")
        display_cols = ['n_halos','mass_total','mass_max',
                        'x_mean','y_mean','z_mean','extent_mpc','n_centers','center_ids']
        pd.set_option('display.max_colwidth', 60)
        pd.set_option('display.float_format', '{:.3e}'.format)
        print(cat[display_cols].head(30).to_string())

        # Also print which superclusters have the most centres
        top_by_centers = cat[cat['n_centers'] > 0].sort_values(
            'n_centers', ascending=False).head(20)
        print(f"\nSuperclusters with most MUSIC_PLANCK centres:\n")
        print(top_by_centers[display_cols].to_string())
    else:
        pd.set_option('display.float_format', '{:.3e}'.format)
        display_cols = ['n_halos','mass_total','mass_max',
                        'x_mean','y_mean','z_mean','extent_mpc']
        print(cat[display_cols].head(20).to_string())

    # ── Save ──────────────────────────────────────────────────────────────────
    save_cols = [c for c in cat.columns if c != 'center_ids']
    cat[save_cols].to_csv(args.output)
    print(f"\nCatalogue saved to: {args.output}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_results(cat, args.linking_length, n_centers_total, args.plotfile)


main()
