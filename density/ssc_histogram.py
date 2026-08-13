"""
ssc_histogram.py
================
Histogram of SSC supercluster membership data.

Usage
-----
python ssc_histogram.py SSCsuperclusters_members.csv \
    --plotfile ssc_histogram.png
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── Data ──────────────────────────────────────────────────────────────────────

def load_and_aggregate(csv_path):
    """Read member CSV and return one row per supercluster."""
    df = pd.read_csv(csv_path)
    sc = df.groupby('supercluster_id').agg(
        n_halos    = ('rockstarid', 'count'),
        mass_total = ('mvir',       'sum'),
        x_mean     = ('x',          'mean'),
        y_mean     = ('y',          'mean'),
        z_mean     = ('z',          'mean'),
    ).sort_values('n_halos', ascending=False).reset_index()
    return sc


def print_summary(sc):
    print(f"Superclusters : {len(sc)}")
    print(f"Halos per SC  : min={sc.n_halos.min()}  "
          f"max={sc.n_halos.max()}  "
          f"median={sc.n_halos.median():.1f}  "
          f"mean={sc.n_halos.mean():.1f}")
    print(f"Total mass    : {sc.mass_total.min():.2e} – "
          f"{sc.mass_total.max():.2e} M☉/h")


# ── Individual panels ─────────────────────────────────────────────────────────

def plot_membership_histogram(ax, sc):
    """Bar chart: how many SCs have each membership count."""
    bins = np.arange(sc.n_halos.min(), sc.n_halos.max() + 2) - 0.5
    counts, edges, _ = ax.hist(
        sc.n_halos, bins=bins,
        color='steelblue', edgecolor='white', linewidth=0.7
    )
    for count, left, right in zip(counts, edges[:-1], edges[1:]):
        if count > 0:
            ax.text((left + right) / 2, count + 0.1, str(int(count)),
                    ha='center', va='bottom', fontsize=7)

    ax.set_xlabel("Halos per supercluster", fontsize=11)
    ax.set_ylabel("Number of superclusters", fontsize=11)
    ax.set_title(f"Membership distribution\n"
                 f"{len(sc)} superclusters  |  "
                 f"median = {sc.n_halos.median():.0f} halos", fontsize=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(axis='y', alpha=0.35, linestyle='--')


def plot_mass_histogram(ax, sc):
    """Histogram of total supercluster mass (log scale)."""
    log_mass = np.log10(sc.mass_total)
    ax.hist(log_mass, bins=12, color='tomato', edgecolor='white', linewidth=0.7)
    ax.set_xlabel(r"$\log_{10}(M_{\rm total}\ [M_\odot/h])$", fontsize=11)
    ax.set_ylabel("Number of superclusters", fontsize=11)
    ax.set_title(f"Total mass distribution\n"
                 f"range {sc.mass_total.min():.1e} – {sc.mass_total.max():.1e}",
                 fontsize=10)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(axis='y', alpha=0.35, linestyle='--')


def plot_ranked_bars(ax, sc):
    """One bar per SC ranked by halo count, labelled with SC ID."""
    x    = np.arange(len(sc))
    bars = ax.bar(x, sc.n_halos,
                  color='mediumseagreen', edgecolor='white', linewidth=0.5)
    for bar, scid in zip(bars, sc.supercluster_id):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(int(scid)),
                ha='center', va='bottom', fontsize=5.5, rotation=90)

    ax.set_xlabel("Supercluster (ranked by size)", fontsize=11)
    ax.set_ylabel("Halos", fontsize=11)
    ax.set_title(f"Halos per supercluster (ranked)\n"
                 f"total halos = {sc.n_halos.sum():,}", fontsize=10)
    ax.set_xticks([])
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(axis='y', alpha=0.35, linestyle='--')


# ── Figure assembly ───────────────────────────────────────────────────────────

def make_figure(sc, plotfile):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    plot_membership_histogram(axes[0], sc)
    plot_mass_histogram(axes[1], sc)
    plot_ranked_bars(axes[2], sc)
    fig.suptitle("SSC Supercluster Member Statistics",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(plotfile, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {plotfile}")
    plt.show()


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description="Histogram of SSC supercluster members")
    ap.add_argument("input_csv", type=str,
                    help="CSV with columns: supercluster_id, rockstarid, mvir, x, y, z")
    ap.add_argument("--plotfile", type=str, default="ssc_histogram.png",
                    help="Output image path (default: ssc_histogram.png)")
    return ap.parse_args()


def main():
    args = parse_args()
    sc   = load_and_aggregate(args.input_csv)
    print_summary(sc)
    make_figure(sc, args.plotfile)


main()
