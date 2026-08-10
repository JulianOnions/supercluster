"""
Animated GIF of a 3D flood-fill algorithm.

A small synthetic density field is created so the animation is self-contained.
The flood fill grows from a seed voxel; each frame shows the current frontier
(bright) and the already-filled region (dimmer), rendered as a 3D scatter plot
viewed from a slowly rotating camera.
"""

import numpy as np
from collections import deque
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from PIL import Image
import io

# ── 1. Build a synthetic 3D density field ────────────────────────────────────

RNG  = np.random.default_rng(42)
SIZE = 28          # grid size — keep small so fill is visible step-by-step

field = np.zeros((SIZE, SIZE, SIZE))

# Place a few Gaussian blobs to create interesting connected structure
blobs = [
    (14, 14, 14, 7.0),   # big central blob
    (8,  8,  18, 4.5),
    (20, 9,  10, 4.0),
    (10, 20, 8,  4.0),
    (18, 19, 20, 5.0),
    (6,  14, 6,  3.5),
]
xs, ys, zs = np.mgrid[0:SIZE, 0:SIZE, 0:SIZE]
for cx, cy, cz, sig in blobs:
    field += np.exp(-((xs-cx)**2 + (ys-cy)**2 + (zs-cz)**2) / (2*sig**2))

field += RNG.uniform(0, 0.08, field.shape)   # small noise floor

CUTOFF  = 0.25 * field.mean() + 0.75 * field.max()   # threshold ~75% of peak
SEED    = (14, 14, 14)

# ── 2. Run flood fill, recording the frontier at each BFS step ───────────────

def flood_fill_steps(field, seed, cutoff, max_frames=120):
    """
    BFS flood fill; yields (filled_set, frontier_set) after each wave
    (one wave = all nodes at the same BFS depth).
    """
    if field[seed] < cutoff:
        return

    visited  = set()
    visited.add(seed)
    frontier = {seed}

    neighbors = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
    rows, cols, depths = field.shape
    frames = 0

    yield set(visited), set(frontier)

    while frontier and frames < max_frames:
        next_frontier = set()
        for cx, cy, cz in frontier:
            for dx, dy, dz in neighbors:
                nx, ny, nz = cx+dx, cy+dy, cz+dz
                if (0 <= nx < rows and 0 <= ny < cols and 0 <= nz < depths
                        and (nx,ny,nz) not in visited
                        and field[nx,ny,nz] >= cutoff):
                    visited.add((nx,ny,nz))
                    next_frontier.add((nx,ny,nz))
        frontier = next_frontier
        frames  += 1
        yield set(visited), set(frontier)

steps = list(flood_fill_steps(field, SEED, CUTOFF))
print(f"Field size : {SIZE}^3   Cutoff : {CUTOFF:.4f}")
print(f"BFS waves  : {len(steps)}   Final filled voxels: {len(steps[-1][0])}")

# ── 3. Render each frame ─────────────────────────────────────────────────────

COLORS = {
    "filled"  : "#2196F3",   # blue  — already flooded
    "frontier": "#FF5722",   # orange-red — current wave
    "seed"    : "#FFEB3B",   # yellow  — origin
}
BG       = "#0d1117"
FG       = "#c9d1d9"
MAX_PTS  = 1_800             # cap scatter points per set for speed

def subsample(coords, max_n):
    if len(coords) <= max_n:
        return coords
    idx = RNG.choice(len(coords), max_n, replace=False)
    return coords[idx]

# Camera azimuth rotates slowly across all frames
n_frames   = len(steps)
azimuths   = np.linspace(30, 30 + 180, n_frames)

pil_frames = []

for frame_idx, (filled, frontier) in enumerate(steps):
    fig = plt.figure(figsize=(6, 5.5), facecolor=BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)

    # Style the panes
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#333a47")

    ax.tick_params(colors=FG, labelsize=6)
    for spine in ax.spines.values():
        spine.set_color("#333a47")

    # ---- Filled voxels (excluding frontier) ----
    interior = filled - frontier - {SEED}
    if interior:
        arr = np.array(list(interior))
        arr = subsample(arr, MAX_PTS)
        # colour intensity by density value
        dens = field[arr[:,0], arr[:,1], arr[:,2]]
        dens_n = (dens - dens.min()) / (dens.max() - dens.min() + 1e-9)
        alphas = 0.18 + 0.42 * dens_n
        rgba = np.zeros((len(arr), 4))
        r, g, b = matplotlib.colors.to_rgb(COLORS["filled"])
        rgba[:, 0], rgba[:, 1], rgba[:, 2] = r, g, b
        rgba[:, 3] = alphas
        ax.scatter(arr[:,0], arr[:,1], arr[:,2],
                   c=rgba, s=8, linewidths=0, depthshade=False)

    # ---- Current frontier ----
    if frontier:
        arr = np.array(list(frontier))
        arr = subsample(arr, MAX_PTS // 2)
        ax.scatter(arr[:,0], arr[:,1], arr[:,2],
                   c=COLORS["frontier"], s=22, linewidths=0,
                   depthshade=False, alpha=0.95)

    # ---- Seed voxel ----
    ax.scatter(*SEED, c=COLORS["seed"], s=60, marker="*",
               linewidths=0, depthshade=False, zorder=10)

    ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE); ax.set_zlim(0, SIZE)
    ax.set_xlabel("X", color=FG, fontsize=7, labelpad=2)
    ax.set_ylabel("Y", color=FG, fontsize=7, labelpad=2)
    ax.set_zlabel("Z", color=FG, fontsize=7, labelpad=2)

    ax.view_init(elev=22, azim=azimuths[frame_idx])

    pct  = 100 * len(filled) / SIZE**3
    wave = frame_idx
    fig.suptitle(
        f"3D Flood Fill  —  wave {wave}  |  "
        f"{len(filled):,} voxels filled  ({pct:.1f}% of grid)",
        color=FG, fontsize=9, y=0.97
    )

    # Legend text in corner
    ax.text2D(0.02, 0.96,
              f"● filled   ● frontier   ★ seed\n"
              f"cutoff = {CUTOFF:.3f}",
              transform=ax.transAxes, color=FG, fontsize=6.5,
              va="top")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    pil_frames.append(Image.open(buf).copy())

    if frame_idx % 10 == 0:
        print(f"  Rendered frame {frame_idx+1}/{n_frames} ...")

# ── 4. Save GIF ───────────────────────────────────────────────────────────────

OUT = "flood_fill_3d.gif"

# Hold longer on the first and last frames
durations = [120] + [80] * (n_frames - 2) + [800]

pil_frames[0].save(
    OUT,
    save_all=True,
    append_images=pil_frames[1:],
    duration=durations,
    loop=0,
    optimize=False,
)
print(f"\nGIF saved → {OUT}  ({n_frames} frames)")
