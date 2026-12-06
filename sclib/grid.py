"""Mapping physical positions onto a density grid."""

import numpy as np


def infer_box_size(coords):
    """Guess the box size from the largest coordinate, rounded up to 100 Mpc/h."""
    return np.ceil(coords.max() / 100) * 100


def centers_to_voxels(coords, field_shape, box_size):
    """Voxel indices (N, 3) of positions in a box of box_size on a grid of field_shape."""
    nx, ny, nz = field_shape
    vox = np.floor(coords / box_size * np.array([nx, ny, nz])).astype(int)
    vox[:, 0] = np.clip(vox[:, 0], 0, nx - 1)
    vox[:, 1] = np.clip(vox[:, 1], 0, ny - 1)
    vox[:, 2] = np.clip(vox[:, 2], 0, nz - 1)
    return vox
