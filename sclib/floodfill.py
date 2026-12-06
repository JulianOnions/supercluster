"""Peak finding and flood fill on a periodic 3-D density grid."""

from collections import deque

import numpy as np


def flood_fill_3d(field, seed_coord, cutoff, existing_mask=None):
    """
    Performs a 3D flood fill starting from seed_coord.
    Returns a boolean mask of the connected region.
    Skips voxels already claimed by existing_mask to avoid overlap between peaks.
    Uses 6-connectivity (faces only) and periodic boundaries.
    """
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
    """
    Return up to n peak positions, highest first. After each peak, voxels
    within min_distance of it are excluded (not wrapped at the box edge).
    """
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
