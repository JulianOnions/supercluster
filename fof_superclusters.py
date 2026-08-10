"""
Friends-of-Friends supercluster finder.

Reads a halo catalogue (Rockstar CSV with columns x, y, z in Mpc/h and mvir
in Msun/h), links halos separated by less than a linking length into groups,
and outputs a supercluster catalogue sorted by total mass.

Periodic boundary conditions are applied so clusters spanning the box edge
are correctly identified.

Usage
-----
python fof_superclusters.py mdpl2_rockstar_mvir1e14.csv \
    --linking-length 15.0 \
    --box-size 1000.0 \
    --min-members 2 \
    --output superclusters.csv \
    --plotfile supercluster_mass_hist.png
"""

import argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt


# ── FoF with periodic boundaries ─────────────────────────────────────────────

def fof_periodic(pos, linking_length, box_size):
    """
    Friends-of-Friends grouping with periodic boundary conditions.

    Parameters
    ----------
    pos : (N, 3) array of float — halo positions in Mpc/h
    linking_length : float — maximum separation for linking (Mpc/h)
    box_size : float — side length of the periodic box (Mpc/h)

    Returns
    -------
    labels : (N,) int array — group index for each halo (-1 = ungrouped singleton)
    """
    N = len(pos)

    # Build KD-tree on the un-wrapped positions; query with periodic distance
    # by using boxsize parameter (scipy >= 1.6).
    tree = cKDTree(pos, boxsize=box_size)
    pairs = tree.query_pairs(linking_length, output_type='ndarray')  # shape (M, 2)

    # Union-Find (path-compressed) to build connected components
    parent = np.arange(N, dtype=np.int32)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]   # path compression
            a = parent[a]
        return a

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    # Flatten parents to canonical roots
    roots = np.array([find(i) for i in range(N)])

    # Assign compact group IDs; singletons get -1
    unique, counts = np.unique(roots, return_counts=True)
    group_of_root  = {r: (gid if cnt > 1 else -1)
                      for gid, (r, cnt) in enumerate(zip(unique, counts))}
    labels = np.array([group_of_root[roots[i]] for i in range(N)], dtype=np.int32)

    return labels


# ── Summary table ─────────────────────────────────────────────────────────────

def build_catalogue(df, labels, box_size):
    """
    Aggregate per-supercluster properties from the halo catalogue.
    Returns a DataFrame sorted by total mass descending.
    """
    mask   = labels >= 0
    df_grp = df[mask].copy()
    df_grp['_group'] = labels[mask]

    agg = df_grp.groupby('_group').agg(
        n_halos   = ('mvir',  'count'),
        mass_total= ('mvir',  'sum'),
        mass_max  = ('mvir',  'max'),
        x_mean    = ('x',     'mean'),
        y_mean    = ('y',     'mean'),
        z_mean    = ('z',     'mean'),
        x_min     = ('x',     'min'),
        x_max     = ('x',     'max'),
        y_min     = ('y',     'min'),
        y_max     = ('y',     'max'),
        z_min     = ('z',     'min'),
        z_max     = ('z',     'max'),
    ).reset_index(drop=True)

    # Extent: max pairwise separation in any axis (approximate; ignores wrapping)
    agg['extent_mpc'] = np.sqrt(
        np.maximum(agg['x_max'] - agg['x_min'], 0)**2 +
        np.maximum(agg['y_max'] - agg['y_min'], 0)**2 +
        np.maximum(agg['z_max'] - agg['z_min'], 0)**2
    )

    agg = agg.sort_values('mass_total', ascending=False).reset_index(drop=True)
    agg.index += 1          # 1-based supercluster ID
    agg.index.name = 'supercluster_id'
    return agg


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(cat, linking_length, plotfile):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1. Membership histogram
    ax = axes[0]
    ax.hist(cat['n_halos'], bins=range(2, cat['n_halos'].max() + 2),
            color='steelblue', edgecolor='white', linewidth=0.5)
    ax.set_xlabel("Halos per supercluster", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Membership distribution", fontsize=10)
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=0.4, linestyle='--')

    # 2. Total mass histogram
    ax = axes[1]
    log_mass = np.log10(cat['mass_total'])
    ax.hist(log_mass, bins=30, color='tomato', edgecolor='white', linewidth=0.5)
    ax.set_xlabel(r"$\log_{10}(M_{\rm total}\ [M_\odot/h])$", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Supercluster total mass", fontsize=10)
    ax.grid(axis='y', alpha=0.4, linestyle='--')

    # 3. Extent histogram
    ax = axes[2]
    ax.hist(cat['extent_mpc'], bins=30, color='mediumseagreen',
            edgecolor='white', linewidth=0.5)
    ax.set_xlabel("Extent [Mpc/h]", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Supercluster extent (diagonal)", fontsize=10)
    ax.grid(axis='y', alpha=0.4, linestyle='--')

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
    ap.add_argument("input_csv",         type=str,
                    help="Halo catalogue CSV (must have columns x, y, z, mvir)")
    ap.add_argument("--linking-length",  type=float, default=15.0,
                    help="FoF linking length in Mpc/h (default: 15)")
    ap.add_argument("--box-size",        type=float, default=1000.0,
                    help="Periodic box side length in Mpc/h (default: 1000)")
    ap.add_argument("--min-members",     type=int,   default=2,
                    help="Minimum halos to count as a supercluster (default: 2)")
    ap.add_argument("--output",          type=str,   default="superclusters.csv",
                    help="Output CSV for supercluster catalogue")
    ap.add_argument("--plotfile",        type=str,
                    help="Path to save summary plots")
    args = ap.parse_args()

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"Loading {args.input_csv} ...")
    df = pd.read_csv(args.input_csv)
    required = {'x', 'y', 'z', 'mvir'}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    pos = df[['x', 'y', 'z']].values.astype(np.float64)
    print(f"  {len(df):,} halos  |  box {args.box_size} Mpc/h  |  "
          f"linking length {args.linking_length} Mpc/h")

    # ── FoF ───────────────────────────────────────────────────────────────────
    print("Running FoF ...")
    labels = fof_periodic(pos, args.linking_length, args.box_size)

    n_in_groups  = int((labels >= 0).sum())
    n_singletons = int((labels < 0).sum())
    raw_groups   = len(np.unique(labels[labels >= 0]))
    print(f"  {raw_groups} raw groups  |  {n_in_groups:,} halos linked  |  "
          f"{n_singletons:,} singletons")

    # ── Filter by min membership ──────────────────────────────────────────────
    if args.min_members > 2:
        # Re-label groups with fewer members than threshold as singletons
        unique, counts = np.unique(labels[labels >= 0], return_counts=True)
        small = set(unique[counts < args.min_members])
        labels[np.isin(labels, list(small))] = -1

    # ── Build catalogue ───────────────────────────────────────────────────────
    cat = build_catalogue(df, labels, args.box_size)
    print(f"\n{len(cat)} superclusters (≥{args.min_members} members):")
    print(f"  Largest : {cat.iloc[0]['n_halos']:.0f} halos  "
          f"mass {cat.iloc[0]['mass_total']:.3e} Msun/h  "
          f"extent {cat.iloc[0]['extent_mpc']:.1f} Mpc/h")
    print(f"  Median members : {cat['n_halos'].median():.0f}")
    print(f"  Halos in superclusters : {cat['n_halos'].sum():,} / {len(df):,} "
          f"({100*cat['n_halos'].sum()/len(df):.1f}%)")

    # ── Print top 20 ──────────────────────────────────────────────────────────
    pd.set_option('display.float_format', '{:.3e}'.format)
    pd.set_option('display.max_columns', 10)
    print(f"\nTop 20 superclusters by total mass:\n")
    print(cat[['n_halos','mass_total','mass_max','x_mean','y_mean','z_mean','extent_mpc']]
          .head(20).to_string())

    # ── Save ──────────────────────────────────────────────────────────────────
    cat.to_csv(args.output)
    print(f"\nCatalogue saved to: {args.output}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_results(cat, args.linking_length, args.plotfile)


main()
