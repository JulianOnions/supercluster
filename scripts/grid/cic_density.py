#!/usr/bin/env python3
"""
cic_density.py
==============
Cloud-in-Cell (CIC) mass assignment from a Rockstar halo catalogue
to a regular 3-D grid, then normalise to mean-density units
(delta + 1 = rho / rho_mean).

Each halo deposits its mass into the 8 surrounding grid vertices,
weighted trilinearly by distance (standard CIC scheme). Periodic
boundary conditions are applied at every box face.

Outputs
-------
<output>.npy        -- 3-D float32 density array, shape (N, N, N)
<output>_slice.png  -- Quick-look projected slice plot (optional)

Usage
-----
python cic_density.py mdpl2_rockstar_mvir1e14.csv \\
    --grid 128 \\
    --box-size 1000.0 \\
    --weight mvir \\
    --output dmdens128 \\
    --slice
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ── CIC kernel ────────────────────────────────────────────────────────────────

def cic_assign(positions: np.ndarray, weights: np.ndarray,
               n_grid: int, box_size: float) -> np.ndarray:
    """
    Cloud-in-Cell mass assignment.

    Parameters
    ----------
    positions : (N, 3) float array  -- halo positions in Mpc/h
    weights   : (N,)   float array  -- mass (or 1.0 for number counts)
    n_grid    : int                 -- number of grid cells per side
    box_size  : float               -- periodic box side length (same units as positions)

    Returns
    -------
    grid : (n_grid, n_grid, n_grid) float64 array
        Total weight deposited in each cell.
    """
    grid     = np.zeros((n_grid, n_grid, n_grid), dtype=np.float64)
    cell_size = box_size / n_grid

    # Shift positions to cell-centre frame: cell index of the left neighbour
    # is floor((x - 0.5*cell) / cell) = floor(x/cell - 0.5)
    # Using the standard convention: position of cell-centre i is (i + 0.5)*cell
    pos_cell = positions / cell_size - 0.5   # continuous cell index

    i0 = np.floor(pos_cell).astype(np.int32)   # left-lower-front corner index
    d1 = pos_cell - i0                          # fractional distance to right
    d0 = 1.0 - d1                               # fractional distance to left

    # Loop over all 8 CIC neighbours
    for di in range(2):
        wx = d1[:, 0] if di == 1 else d0[:, 0]
        for dj in range(2):
            wy = d1[:, 1] if dj == 1 else d0[:, 1]
            for dk in range(2):
                wz = d1[:, 2] if dk == 1 else d0[:, 2]

                ix = (i0[:, 0] + di) % n_grid
                iy = (i0[:, 1] + dj) % n_grid
                iz = (i0[:, 2] + dk) % n_grid

                w = weights * wx * wy * wz
                np.add.at(grid, (ix, iy, iz), w)

    return grid


# ── Normalisation ─────────────────────────────────────────────────────────────

def normalise_to_overdensity(grid: np.ndarray) -> np.ndarray:
    """
    Convert raw mass grid to rho / rho_mean.
    Returns float32 to keep file sizes manageable.
    """
    mean = grid.mean()
    if mean == 0:
        raise ValueError("Grid is empty — no halos were deposited.")
    return (grid / mean).astype(np.float32)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_slice(grid: np.ndarray, output_stem: str, box_size: float,
               weight_label: str, n_grid: int):
    """
    Three-panel quick-look: XY, XZ, YZ projections (mean along the third axis).
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    proj = [
        grid.mean(axis=2),   # XY (mean over Z)
        grid.mean(axis=1),   # XZ (mean over Y)
        grid.mean(axis=0),   # YZ (mean over X)
    ]
    labels = [("X [Mpc/h]", "Y [Mpc/h]"),
              ("X [Mpc/h]", "Z [Mpc/h]"),
              ("Y [Mpc/h]", "Z [Mpc/h]")]
    titles = ["XY projection", "XZ projection", "YZ projection"]

    extent = [0, box_size, 0, box_size]
    # shared colour scale across panels
    vmin = max(min(p[p > 0].min() for p in proj), 1e-3)
    vmax = max(p.max() for p in proj)
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    for ax, p, (xl, yl), title in zip(axes, proj, labels, titles):
        im = ax.imshow(p.T, origin="lower", extent=extent,
                       cmap="inferno", norm=norm, aspect="equal")
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, label=r"$\rho\,/\,\bar\rho$", fraction=0.046, pad=0.04)

    fig.suptitle(
        f"CIC density field  |  grid {n_grid}³  |  "
        f"box {box_size:.0f} Mpc/h  |  weight: {weight_label}",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    out = f"{output_stem}_slice.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Slice plot written to: {out}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(
        description="CIC mass assignment from a Rockstar halo catalogue to a 3-D density grid."
    )
    ap.add_argument("input_csv",
                    help="Rockstar CSV halo catalogue (must have columns x, y, z).")
    ap.add_argument("--grid", type=int, default=128,
                    help="Grid resolution N (produces N³ array). Default: 128.")
    ap.add_argument("--box-size", type=float, default=1000.0,
                    help="Periodic box side length in Mpc/h. Default: 1000.")
    ap.add_argument("--weight", default="mvir",
                    help="Column to use as the CIC weight (halo mass). "
                         "Use 'count' for unweighted number counts. Default: mvir.")
    ap.add_argument("--mass-min", type=float, default=0.0,
                    help="Minimum mvir (Msun/h) to include. Default: 0 (all halos).")
    ap.add_argument("--output", default="dmdens",
                    help="Output filename stem (no extension). Default: dmdens.")
    ap.add_argument("--slice", action="store_true",
                    help="Save a projection slice PNG alongside the .npy file.")
    return ap.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def load_halos(csv_path: str, mass_min: float) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"x", "y", "z"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")
    if mass_min > 0 and "mvir" in df.columns:
        df = df[df["mvir"] >= mass_min]
    df = df.dropna(subset=["x", "y", "z"])
    return df.reset_index(drop=True)


def main():
    args = parse_args()

    print(f"Loading {args.input_csv} ...")
    halos = load_halos(args.input_csv, args.mass_min)
    print(f"  {len(halos):,} halos selected")
    print(f"  x: {halos.x.min():.2f} – {halos.x.max():.2f} Mpc/h")
    
    hpos = halos[["x", "y", "z"]].to_numpy(float)
    if np.any(hpos < 0) or np.any(hpos > args.box_size):
        print(f"Warning: Some halo positions are outside the box [0, {args.box_size}] Mpc/h. "
              f"They will be wrapped into the box.")
    # Wrap positions into [0, box_size)
    pos = hpos % args.box_size

    # Weights
    if args.weight == "count":
        weights      = np.ones(len(halos), dtype=np.float64)
        weight_label = "number count"
    elif args.weight in halos.columns:
        weights      = halos[args.weight].to_numpy(float)
        weight_label = args.weight
    else:
        raise ValueError(
            f"Weight column '{args.weight}' not found. "
            f"Available: {halos.columns.tolist()}"
        )

    print(f"\nRunning CIC assignment ...")
    print(f"  Grid       : {args.grid}³")
    print(f"  Box size   : {args.box_size} Mpc/h")
    print(f"  Cell size  : {args.box_size / args.grid:.3f} Mpc/h")
    print(f"  Weight     : {weight_label}")

    raw_grid = cic_assign(pos, weights, args.grid, args.box_size)

    print(f"  Raw grid sum  : {raw_grid.sum():.4e}")
    print(f"  Raw grid mean : {raw_grid.mean():.4e}")

    density = normalise_to_overdensity(raw_grid)

    print(f"\nDensity grid (rho / rho_mean):")
    print(f"  min   : {density.min():.4f}")
    print(f"  mean  : {density.mean():.4f}")
    print(f"  max   : {density.max():.4f}")
    print(f"  shape : {density.shape}")

    # Save
    out_npy = f"{args.output}.npy"
    np.save(out_npy, density)
    print(f"\nDensity field written to: {out_npy}  "
          f"({Path(out_npy).stat().st_size / 1e6:.1f} MB)")

    if args.slice:
        plot_slice(density, args.output, args.box_size,
                   weight_label, args.grid)


if __name__ == "__main__":
    main()
