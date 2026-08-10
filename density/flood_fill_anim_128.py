"""
GIF animation of 3D flood fill on dmdens128.npy.
Seed = highest-density peak, cutoff = 1x mean density.
BFS stored as numpy arrays; ~60 frames sampled evenly across all waves.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import io
import argparse

argparse = argparse.ArgumentParser(description="3D flood fill animation")
argparse.add_argument("input_field", type=str, help="Path to the input 3D field (.npy file)", default="dmdens128.npy")
argparse.add_argument("--cutoff", type=float, help="Density cutoff for flood fill", default=1.0)
argparse.add_argument("--giffile", type=str, help="Output GIF file", default="flood_fill_3d.gif")
args = argparse.parse_args()


RNG = np.random.default_rng(42)

# ── 1. Load field ─────────────────────────────────────────────────────────────
field  = np.load(args.input_field)
SIZE   = field.shape[0]
CUTOFF = float(field.mean()*args.cutoff)
SEED   = tuple(int(v) for v in np.unravel_index(np.argmax(field), field.shape))
print(f"Shape={field.shape}  mean={CUTOFF:.4f}  peak={SEED}  val={field[SEED]:.2f}")

# ── 2. BFS — record filled mask + frontier mask at sampled waves ──────────────
TARGET_FRAMES = 60

# First pass: count total waves
rows, cols, depths = field.shape
neighbors = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]

above = field >= CUTOFF   # boolean mask of passable voxels

# BFS with numpy boolean arrays
filled   = np.zeros(field.shape, dtype=bool)
frontier = np.zeros(field.shape, dtype=bool)
filled[SEED]   = True
frontier[SEED] = True

wave_snapshots = []   # list of (wave_idx, filled_copy, frontier_copy)
wave = 0

# Collect all waves first to know total, then we'll subsample
all_waves = []   # (filled_snapshot, frontier_snapshot) — store indices

# To save RAM, store frontier as list-of-coord-arrays; rebuild filled from them
frontier_waves = []   # frontier coords at each wave
sx = np.array([SEED[0]], dtype=np.int32)
sy = np.array([SEED[1]], dtype=np.int32)
sz = np.array([SEED[2]], dtype=np.int32)
frontier_waves.append((sx.copy(), sy.copy(), sz.copy()))

visited_mask = np.zeros(field.shape, dtype=bool)
visited_mask[SEED] = True
fx, fy, fz = sx.copy(), sy.copy(), sz.copy()

while len(fx):
    candidates = set()
    for dx, dy, dz in neighbors:
        nx = (fx + dx) % rows; ny = (fy + dy) % cols; nz = (fz + dz) % depths
        passable = above[nx, ny, nz] & ~visited_mask[nx, ny, nz]
        nx, ny, nz = nx[passable], ny[passable], nz[passable]
        for i in range(len(nx)):
            candidates.add((int(nx[i]), int(ny[i]), int(nz[i])))
    if not candidates:
        break
    arr = np.array(list(candidates), dtype=np.int32)
    fx, fy, fz = arr[:,0], arr[:,1], arr[:,2]
    visited_mask[fx, fy, fz] = True
    frontier_waves.append((fx.copy(), fy.copy(), fz.copy()))
    wave += 1
    if wave % 40 == 0:
        print(f"  BFS wave {wave}  frontier={len(fx):,}  filled={visited_mask.sum():,}")

total_waves = len(frontier_waves)
print(f"Total waves: {total_waves}  Final filled: {visited_mask.sum():,}")

# Sample evenly, always include first and last
sample_idx = sorted(set(
    [0] +
    list(np.linspace(0, total_waves - 1, TARGET_FRAMES, dtype=int)) +
    [total_waves - 1]
))
print(f"Rendering {len(sample_idx)} frames from {total_waves} waves")

# Rebuild cumulative filled mask up to each sampled wave
def build_filled_up_to(wave_idx):
    mask = np.zeros(field.shape, dtype=bool)
    for i in range(wave_idx + 1):
        wx, wy, wz = frontier_waves[i]
        mask[wx, wy, wz] = True
    return mask

# ── 3. Render frames ──────────────────────────────────────────────────────────
BG      = "#0d1117"
FG      = "#c9d1d9"
C_FILL  = "#2196F3"
C_FRONT = "#FF5722"
C_SEED  = "#FFEB3B"
MAX_FILL  = 8_000
MAX_FRONT = 2_500

norm_field = field / field.max()
azimuths   = np.linspace(30, 210, len(sample_idx))
pil_frames = []

prev_filled = None

for frame_num, wi in enumerate(sample_idx):
    # Rebuild filled mask incrementally from previous
    if prev_filled is None:
        filled_mask = build_filled_up_to(wi)
    else:
        # add waves from last sampled wave up to wi
        filled_mask = prev_filled.copy()
        last_wi = sample_idx[frame_num - 1] if frame_num > 0 else 0
        for i in range(last_wi + 1, wi + 1):
            wx, wy, wz = frontier_waves[i]
            filled_mask[wx, wy, wz] = True
    prev_filled = filled_mask

    fx, fy, fz = frontier_waves[wi]
    frontier_mask = np.zeros(field.shape, dtype=bool)
    if len(fx):
        frontier_mask[fx, fy, fz] = True

    fig = plt.figure(figsize=(6, 5.6), facecolor=BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#2a313c")
    ax.tick_params(colors=FG, labelsize=6)

    # Interior (filled minus frontier)
    interior_mask = filled_mask & ~frontier_mask
    interior_mask[SEED] = False
    ix, iy, iz = np.where(interior_mask)
    if len(ix):
        if len(ix) > MAX_FILL:
            # Bias towards high-density voxels
            dens = norm_field[ix, iy, iz]
            probs = dens / dens.sum()
            idx = RNG.choice(len(ix), MAX_FILL, replace=False, p=probs)
            ix, iy, iz = ix[idx], iy[idx], iz[idx]
            dens = norm_field[ix, iy, iz]
        else:
            dens = norm_field[ix, iy, iz]
        alphas = 0.12 + 0.55 * dens
        r, g, b = matplotlib.colors.to_rgb(C_FILL)
        rgba = np.column_stack([
            np.full(len(ix), r),
            np.full(len(ix), g),
            np.full(len(ix), b),
            alphas,
        ])
        ax.scatter(ix, iy, iz, c=rgba, s=3, linewidths=0, depthshade=False)

    # Frontier
    if len(fx):
        pfx, pfy, pfz = fx, fy, fz
        if len(pfx) > MAX_FRONT:
            idx = RNG.choice(len(pfx), MAX_FRONT, replace=False)
            pfx, pfy, pfz = pfx[idx], pfy[idx], pfz[idx]
        ax.scatter(pfx, pfy, pfz, c=C_FRONT, s=12,
                   linewidths=0, depthshade=False, alpha=0.95)

    # Seed
    ax.scatter(*SEED, c=C_SEED, s=100, marker="*",
               linewidths=0, depthshade=False, zorder=10)

    ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE); ax.set_zlim(0, SIZE)
    ax.set_xlabel("X", color=FG, fontsize=7, labelpad=1)
    ax.set_ylabel("Y", color=FG, fontsize=7, labelpad=1)
    ax.set_zlabel("Z", color=FG, fontsize=7, labelpad=1)
    ax.view_init(elev=22, azim=azimuths[frame_num])

    n_filled = int(filled_mask.sum())
    pct = 100 * n_filled / SIZE**3
    fig.suptitle(
        f"3D Flood Fill  —  wave {wi}/{total_waves-1}  |  "
        f"{n_filled:,} voxels  ({pct:.1f}%)",
        color=FG, fontsize=9, y=0.97
    )
    ax.text2D(0.02, 0.97,
              f"filled   frontier   seed\ncutoff = {CUTOFF:.3f} (1× mean)",
              transform=ax.transAxes, color=FG, fontsize=6.5, va="top")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    pil_frames.append(Image.open(buf).copy())

    if frame_num % 10 == 0 or frame_num == len(sample_idx) - 1:
        print(f"  rendered frame {frame_num+1}/{len(sample_idx)}  wave={wi}")

# ── 4. Save GIF ───────────────────────────────────────────────────────────────
n = len(pil_frames)
durations = [300] + [80] * (n - 2) + [1500]
OUT = args.giffile
pil_frames[0].save(
    OUT, save_all=True, append_images=pil_frames[1:],
    duration=durations, loop=0, optimize=False,
)
print(f"\nGIF saved → {OUT}  ({n} frames)")
