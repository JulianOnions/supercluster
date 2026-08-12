#!/usr/bin/env python3
"""
Friends-of-Friends (FoF) supercluster finder for a Rockstar halo catalogue.

Input:
    mdpl2_rockstar_mvir1e14.csv

The catalogue is expected to contain:
    x, y, z   : halo positions in Mpc/h
    mvir      : halo virial mass
    rockstarid: halo identifier

The default interpretation is:
    - use halos with mvir >= MASS_MIN as supercluster members
    - connect halos if their 3-D separation is <= LINKING_LENGTH
    - use periodic boundary conditions in a BOX_SIZE x BOX_SIZE x BOX_SIZE box
    - retain groups containing at least MIN_MEMBERS halos

Outputs:
    superclusters.csv
        One row per detected supercluster.

    supercluster_members.csv
        One row per halo assigned to a detected supercluster.

    superclusters_3d.png
        3-D visualization of the detected superclusters.

Dependencies:
    numpy, pandas, scipy, matplotlib
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def fof_periodic(positions: np.ndarray, linking_length: float, box_size: float):
    """Return FoF group labels using periodic boundaries."""
    if len(positions) == 0:
        return np.empty(0, dtype=int)

    # cKDTree(boxsize=...) applies minimum-image periodic distances.
    tree = cKDTree(positions, boxsize=box_size)

    # query_pairs returns every pair separated by <= linking_length.
    pairs = tree.query_pairs(linking_length, output_type="ndarray")

    n = len(positions)

    if pairs.size == 0:
        return np.arange(n, dtype=int)

    # Build an undirected graph and find connected components.
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.uint8)

    graph = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    _, labels = connected_components(graph, directed=False, return_labels=True)

    return labels


def periodic_displacement(a: np.ndarray, b: np.ndarray, box_size: float):
    """Minimum-image displacement a-b for a periodic box."""
    d = a - b
    return d - box_size * np.rint(d / box_size)


def periodic_bbox_size(values: np.ndarray, box_size: float) -> float:
    """Smallest 1-D periodic interval containing all values."""
    if len(values) <= 1:
        return 0.0

    x = np.sort(values % box_size)
    gaps = np.diff(x)
    wrap_gap = x[0] + box_size - x[-1]

    # Remove the largest empty interval; the remainder is the minimum
    # periodic interval containing all points.
    largest_gap = max(gaps.max(initial=0.0), wrap_gap)
    return box_size - largest_gap


def periodic_bbox(positions: np.ndarray, box_size: float):
    """Return the minimum periodic bounding-box lengths (dx, dy, dz)."""
    return np.array([
        periodic_bbox_size(positions[:, 0], box_size),
        periodic_bbox_size(positions[:, 1], box_size),
        periodic_bbox_size(positions[:, 2], box_size),
    ])


def group_properties(group_positions, group_masses, group_ids, box_size):
    """Calculate useful properties for one FoF supercluster."""
    # Circular/periodic mean is preferable to an ordinary mean near a box edge.
    theta = 2.0 * np.pi * group_positions / box_size
    circular_mean = np.arctan2(
        np.sin(theta).mean(axis=0),
        np.cos(theta).mean(axis=0),
    )
    center = (circular_mean % (2.0 * np.pi)) * box_size / (2.0 * np.pi)

    # Maximum member distance from the group centre, using minimum-image distance.
    d = periodic_displacement(group_positions, center, box_size)
    radius = np.sqrt((d * d).sum(axis=1)).max()

    # Sum of halo masses is useful as a simple richness-weighted mass estimate.
    total_mass = group_masses.sum()

    # Most massive member.
    imax = np.argmax(group_masses)

    bbox = periodic_bbox(group_positions, box_size)

    return {
        "n_members": len(group_positions),
        "total_mvir": total_mass,
        "max_mvir": group_masses[imax],
        "bbox_x": bbox[0],
        "bbox_y": bbox[1],
        "bbox_z": bbox[2],
        "bbox_max": bbox.max(),
        "most_massive_rockstarid": group_ids[imax],
        "x": center[0],
        "y": center[1],
        "z": center[2],
        "radius": radius,
    }


def make_3d_plot(halos, groups, output, box_size, mass_min, linking_length, min_members, max_bbox):
    """Plot detected superclusters and all selected halos."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Background: all halos used by the FoF calculation.
    ax.scatter(
        halos["x"], halos["y"], halos["z"],
        marker='.', s=0.1, alpha=0.15, label="candidate halos"
    )

    # Plot each accepted supercluster.
    for sid, g in groups.groupby("supercluster_id"):
        ax.scatter(
            g["x"], g["y"], g["z"],
            s=12, alpha=0.75,
            label=f"SC {sid} ({len(g)} members)"
        )

    ax.set_xlabel("x [Mpc/h]")
    ax.set_ylabel("y [Mpc/h]")
    ax.set_zlabel("z [Mpc/h]")
    ax.set_xlim(0, box_size)
    ax.set_ylim(0, box_size)
    ax.set_zlim(0, box_size)
    ax.set_title(f"FoF superclusters (found {groups['supercluster_id'].nunique()} superclusters > {min_members} members, linking length = {linking_length:.2f} Mpc/h, max bbox = {max_bbox:.2f} Mpc/h)")

    # Avoid an unreadable legend for very large catalogues.
    if groups["supercluster_id"].nunique() <= 20:
        ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Find superclusters using a 3-D periodic FoF algorithm."
    )

    parser.add_argument(
        "--input",
        default="mdpl2_rockstar_mvir1e14.csv",
        help="Input Rockstar CSV file."
    )
    parser.add_argument(
        "--mass-min",
        type=float,
        default=1.0e14,
        help="Minimum halo mvir in Msun/h used as a candidate member."
    )
    parser.add_argument(
        "--linking-length",
        type=float,
        default=20.0,
        help="FoF linking length in Mpc/h."
    )
    parser.add_argument(
        "--min-members",
        type=int,
        default=5,
        help="Minimum number of halos required for a supercluster."
    )
    parser.add_argument(
        "--max-bbox",
        type=float,
        default=100.0,
        help="Maximum allowed periodic bounding-box size in Mpc/h along EACH axis."
             " Set to 0 to disable this constraint."
    )
    parser.add_argument(
        "--box-size",
        type=float,
        default=1000.0,
        help="Periodic box size in Mpc/h."
    )
    parser.add_argument(
        "--output-prefix",
        default="superclusters",
        help="Prefix for output files."
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    required = {"x", "y", "z", "mvir", "rockstarid"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Candidate halos.
    halos = df.loc[
        df["mvir"].notna()
        & (df["mvir"] >= args.mass_min)
        & df[["x", "y", "z"]].notna().all(axis=1)
    ].copy()

    # Keep positions inside the periodic box.
    halos["x"] = halos["x"] % args.box_size
    halos["y"] = halos["y"] % args.box_size
    halos["z"] = halos["z"] % args.box_size

    halos = halos.reset_index(drop=True)

    print(f"Read {len(df):,} halos")
    print(
        f"Selected {len(halos):,} candidate halos with "
        f"mvir >= {args.mass_min:.3e} Msun/h"
    )
    print(f"FoF linking length = {args.linking_length:.2f} Mpc/h")
    print(f"Minimum members = {args.min_members}")
    if args.max_bbox > 0:
        print(f"Maximum periodic bounding box = {args.max_bbox:.2f} Mpc/h per axis")
    else:
        print("Maximum bounding box constraint disabled")
    print(f"Periodic box = {args.box_size:.1f} Mpc/h")

    positions = halos[["x", "y", "z"]].to_numpy(float)

    labels = fof_periodic(
        positions,
        args.linking_length,
        args.box_size,
    )

    halos["fof_group"] = labels

    # Group sizes.
    counts = halos.groupby("fof_group").size()

    accepted = counts[counts >= args.min_members].index.to_numpy()

    richness_candidates = counts[counts >= args.min_members].index.to_numpy()

    accepted = []
    rejected_bbox = 0

    for fof_group in richness_candidates:
        mask = halos["fof_group"].to_numpy() == fof_group
        positions_g = halos.loc[mask, ["x", "y", "z"]].to_numpy(float)
        bbox = periodic_bbox(positions_g, args.box_size)

        if args.max_bbox <= 0 or np.all(bbox <= args.max_bbox):
            accepted.append(fof_group)
        else:
            rejected_bbox += 1

    accepted = sorted(
        accepted,
        key=lambda g: counts.loc[g],
        reverse=True,
    )

    print(f"FoF groups found: {len(counts):,}")
    print(
        f"FoF groups with >= {args.min_members} members: "
        f"{len(richness_candidates):,}"
    )
    if args.max_bbox > 0:
        print(f"Rejected by bounding-box constraint: {rejected_bbox:,}")
    print(f"Accepted superclusters: {len(accepted):,}")

    # Sort accepted groups by richness, largest first.
    accepted = sorted(
        accepted,
        key=lambda g: counts.loc[g],
        reverse=True,
    )

    # Assign human-friendly supercluster IDs.
    group_id_map = {g: i + 1 for i, g in enumerate(accepted)}

    member_rows = []
    summary_rows = []

    for fof_group in accepted:
        mask = halos["fof_group"].to_numpy() == fof_group
        members = halos.loc[mask]

        positions_g = members[["x", "y", "z"]].to_numpy(float)
        masses_g = members["mvir"].to_numpy(float)
        ids_g = members["rockstarid"].to_numpy()

        props = group_properties(
            positions_g,
            masses_g,
            ids_g,
            args.box_size,
        )

        scid = group_id_map[fof_group]

        summary_rows.append({
            "supercluster_id": scid,
            "fof_group": fof_group,
            **props,
        })

        for _, row in members.iterrows():
            member_rows.append({
                "supercluster_id": scid,
                "rockstarid": row["rockstarid"],
                "mvir": row["mvir"],
                "x": row["x"],
                "y": row["y"],
                "z": row["z"],
            })

    summary = pd.DataFrame(summary_rows)
    member_table = pd.DataFrame(member_rows)

    # Write outputs.
    summary_file = f"{args.output_prefix}_summary.csv"
    members_file = f"{args.output_prefix}_members.csv"
    plot_file = f"{args.output_prefix}_3d.png"

    summary.to_csv(summary_file, index=False, header=True)
    member_table.to_csv(members_file, index=False, header=True)

    if len(member_table):
        make_3d_plot(
            halos,
            member_table,
            plot_file,
            args.box_size,
            args.mass_min,
            args.linking_length,
            args.min_members,
            args.max_bbox
        )

    print()
    print("Largest superclusters:")
    if len(summary):
        print(
            summary[
                [
                    "supercluster_id",
                    "n_members",
                    "total_mvir",
                    "max_mvir",
                    "x",
                    "y",
                    "z",
                    "radius",
                    "bbox_x",
                    "bbox_y",
                    "bbox_z",
                    "bbox_max",
                ]
            ].head(20).to_string(index=False)
        )
    else:
        print("None found.")

    print()
    print(f"Wrote: {summary_file}")
    print(f"Wrote: {members_file}")
    if len(member_table):
        print(f"Wrote: {plot_file}")


if __name__ == "__main__":
    main()
