#!/usr/bin/env python3
"""
Plot one FoF supercluster in the X-Y plane and overlay matched centres.

Input files:
    SSCsuperclusters_members.csv
    SSCsuperclusters_centers.csv
    SSCsuperclusters_summary.csv

Usage:
    python plot_supercluster_xy.py 1

or:
    python plot_supercluster_xy.py --supercluster 1 --output sc1_xy.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(
        description="Plot a selected supercluster in X-Y and overlay matched centres."
    )
    parser.add_argument(
        "supercluster_id",
        nargs="?",
        type=int,
        help="Supercluster number to plot."
    )
    parser.add_argument(
        "--supercluster",
        dest="supercluster_opt",
        type=int,
        help="Supercluster number to plot (alternative to positional argument)."
    )
    parser.add_argument(
        "--members",
        default="SSCsuperclusters_members.csv",
        help="Supercluster member catalogue."
    )
    parser.add_argument(
        "--centers",
        default="SSCsuperclusters_centers.csv",
        help="Centre catalogue."
    )
    parser.add_argument(
        "--summary",
        default="SSCsuperclusters_summary.csv",
        help="Supercluster summary catalogue."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output PNG filename. Default: <prefix>_<ID>_xy.png"
    )
    parser.add_argument(
        "--prefix",
        default="supercluster",
        help="Filename prefix used when --output is not given. Default: supercluster"
    )
    parser.add_argument(
        "--show-all-centers",
        action="store_true",
        help="Also show all centres in the box faintly in the background."
    )

    args = parser.parse_args()

    scid = args.supercluster_opt
    if scid is None:
        scid = args.supercluster_id

    if scid is None:
        parser.error("Give a supercluster number, e.g. 'python plot_supercluster_xy.py 1'.")

    members_file = Path(args.members)
    centers_file = Path(args.centers)
    summary_file = Path(args.summary)

    for path in (members_file, centers_file):
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    members = pd.read_csv(members_file)
    centers = pd.read_csv(centers_file)

    required_members = {"supercluster_id", "x", "y"}
    required_centers = {"center_id", "supercluster_id", "x", "y"}

    missing = required_members - set(members.columns)
    if missing:
        raise ValueError(
            f"{members_file} is missing columns: {sorted(missing)}"
        )

    missing = required_centers - set(centers.columns)
    if missing:
        raise ValueError(
            f"{centers_file} is missing columns: {sorted(missing)}"
        )

    sc_members = members[members["supercluster_id"] == scid].copy()
    sc_centers = centers[centers["supercluster_id"] == scid].copy()

    if sc_members.empty:
        available = sorted(members["supercluster_id"].dropna().unique())
        raise ValueError(
            f"Supercluster {scid} was not found in the member catalogue. "
            f"Available IDs include: {available[:20]}"
        )

    # Optional summary information.
    summary_row = None
    if summary_file.exists():
        summary = pd.read_csv(summary_file)
        rows = summary[summary["supercluster_id"] == scid]
        if not rows.empty:
            summary_row = rows.iloc[0]

    fig, (ax, ax_hist) = plt.subplots(1, 2, figsize=(16, 7),
                                          gridspec_kw={"width_ratios": [1.6, 1]})

    # Plot members. Marker size is scaled by halo mass if available.
    if "rvir" in sc_members.columns:
        radii = sc_members["rvir"].clip(lower=1e-30)
        sizes = radii # 20 + 100 * (radii / radii.max()) ** 0.5
        print(f"scale by rvir {sizes.min():.1f} – {sizes.max():.1f} (marker size) for rvir {radii.min():.1e} – {radii.max():.1e}")
    elif "mvir" in sc_members.columns:
        masses = sc_members["mvir"].clip(lower=1e-30)
        sizes = 20 + 100 * (masses / masses.max()) ** 0.5
        print(f"scale by {sizes.min():.1f} – {sizes.max():.1f} (marker size) for mass {masses.min():.1e} – {masses.max():.1e}")
    else:
        sizes = 30

    ax.scatter(
        sc_members["x"],
        sc_members["y"],
        s=sizes,
        alpha=0.70,
        label=f"FoF members ({len(sc_members)})",
    )

    # Optional: show all centres very faintly so the matched centres
    # are visibly distinguished from the rest of the centre catalogue.
    if args.show_all_centers:
        ax.scatter(
            centers["x"],
            centers["y"],
            s=10,
            alpha=0.12,
            marker="x",
            label="all centres",
        )

    # Overlay centres that were explicitly matched to this supercluster.
    if not sc_centers.empty:
        ax.scatter(
            sc_centers["x"],
            sc_centers["y"],
            s=130,
            marker="*",
            edgecolors="black",
            linewidths=0.8,
            label=f"matched centres ({len(sc_centers)})",
        )

        for _, row in sc_centers.iterrows():
            ax.annotate(
                f"C{int(row['center_id'])}",
                (row["x"], row["y"]),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
            )

    # Mark the FoF supercluster centre from the summary, if available.
    if summary_row is not None:
        if "x" in summary_row and "y" in summary_row:
            ax.scatter(
                summary_row["x"],
                summary_row["y"],
                s=110,
                marker="+",
                linewidths=2.0,
                label="FoF centre",
            )

    ax.set_xlabel("X [Mpc/h]")
    ax.set_ylabel("Y [Mpc/h]")
    ax.set_aspect("equal", adjustable="box")

    # Focus the axes on the selected structure, with a modest margin.
    xmin, xmax = sc_members["x"].min(), sc_members["x"].max()
    ymin, ymax = sc_members["y"].min(), sc_members["y"].max()

    span = max(xmax - xmin, ymax - ymin, 1.0)
    margin = 0.12 * span

    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)

    title = f"Supercluster {scid}: X-Y projection"
    if summary_row is not None and "n_members" in summary_row:
        title += f"  ({int(summary_row['n_members'])} members)"
    ax.set_title(title)

    ax.grid(alpha=0.25)
    ax.legend(loc="best")

    # ── Mass histogram ───────────────────────────────────────────────────────
    masses = sc_members["mvir"].clip(lower=1e-30)
    log_masses = (masses / 1e14).apply(lambda m: m)   # keep in units of 1e14
    import numpy as np
    log_m = np.log10(masses.values)
    bins = np.linspace(log_m.min() - 0.05, log_m.max() + 0.05, 14)
    ax_hist.hist(log_m, bins=bins, color='steelblue', edgecolor='white',
                 linewidth=0.6, orientation='vertical')

    # Mark the most massive halo
    ax_hist.axvline(log_m.max(), color='tomato', linewidth=1.2,
                    linestyle='--', label=f'max: {10**log_m.max():.2e}')

    # Mark matched-centre halos if we can link them (nearest halo proxy)
    ax_hist.set_xlabel(r'$\log_{10}(M_{\rm vir}\;[M_\odot/h])$', fontsize=10)
    ax_hist.set_ylabel('Number of halos', fontsize=10)
    ax_hist.set_title('Halo mass distribution', fontsize=10)
    ax_hist.yaxis.get_major_locator().set_params(integer=True)
    ax_hist.legend(fontsize=8)
    ax_hist.grid(axis='y', alpha=0.3, linestyle='--')

    # Annotate median and mean
    med = np.median(log_m)
    mn  = np.mean(log_m)
    ax_hist.axvline(med, color='gold', linewidth=1.1, linestyle=':',
                    label=f'median: {10**med:.2e}')
    ax_hist.axvline(mn,  color='limegreen', linewidth=1.1, linestyle='-.',
                    label=f'mean: {10**mn:.2e}')
    ax_hist.legend(fontsize=7.5)

    plt.tight_layout()

    output = (
        Path(args.output)
        if args.output
        else Path(f"{args.prefix}_{scid}_xy.png")
    )

    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)

    print(f"Supercluster: {scid}")
    print(f"FoF members:  {len(sc_members)}")
    print(f"Matched centres: {len(sc_centers)}")
    if not sc_centers.empty:
        print(
            "Centre IDs:",
            ", ".join(str(int(x)) for x in sc_centers["center_id"])
        )
    print(f"Plot written to: {output}")


if __name__ == "__main__":
    main()
