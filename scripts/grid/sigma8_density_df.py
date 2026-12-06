#!/usr/bin/env python3
"""
sigma8_density_df_v2.py

Memory-safe reader for the MDPL2 z=0 CIC density field, with coarse-grid
shrinking and MUSIC cluster-cell density diagnostics.

Default task
------------
Read
    ./data/dmdens_cic_130.dat          full 2048^3 density field
    ./MUSIC_PLANCK_centers.txt         324 MUSIC cluster positions

Build
    den128.npy                         coarse density cube, indexed [z,y,x]
    sigma8_cluster_cell_densities.txt  one row per MUSIC centre
    sigma8_density_df.png              density distribution function

The full 2048^3 cube is never loaded.  The code streams one 2048^2 slab at a
time and accumulates directly into the coarse cube.

The input file is expected to be Fortran unformatted, as in the old denmerge.f:
    read(3) gridx,gridy,gridz
    read(3) ((rho(ii,jj),ii=1,grid),jj=1,grid)
for kk=1..grid.

This version avoids scipy.io.FortranFile because some SciPy/Numpy combinations
fall over on large-record files or marker-size mismatches.  It implements the
minimal record reader directly and can auto-detect 4- or 8-byte record markers.

Tested for Python 3.7+ syntax.
"""

from __future__ import print_function

import argparse
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import struct
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BOX_SIZE_MPC_H = 1000.0


class FortranRecordReader(object):
    """Small Fortran-unformatted sequential-record reader.

    Supports 4- or 8-byte record markers and little/big/native endian.  The
    returned payload is raw bytes; callers interpret the dtype.
    """

    def __init__(self, filename, marker_bytes=4, endian="<"):
        if marker_bytes not in (4, 8):
            raise ValueError("marker_bytes must be 4 or 8")
        if endian not in ("<", ">", "="):
            raise ValueError("endian must be '<', '>' or '='")
        self.filename = filename
        self.marker_bytes = marker_bytes
        self.endian = endian
        self.fh = open(filename, "rb")
        self.marker_fmt = endian + ("i" if marker_bytes == 4 else "q")

    def close(self):
        self.fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _read_marker(self):
        b = self.fh.read(self.marker_bytes)
        if len(b) == 0:
            raise EOFError("end of file while reading record marker")
        if len(b) != self.marker_bytes:
            raise IOError("truncated Fortran record marker")
        n = struct.unpack(self.marker_fmt, b)[0]
        if n < 0:
            raise IOError("negative Fortran record length {}; wrong endian/marker size?".format(n))
        return n

    def read_record(self):
        n1 = self._read_marker()
        payload = self.fh.read(n1)
        if len(payload) != n1:
            raise IOError("truncated Fortran record payload: expected {}, got {}".format(n1, len(payload)))
        n2 = self._read_marker()
        if n2 != n1:
            raise IOError(
                "Fortran record marker mismatch: start={}, end={}. "
                "Wrong marker size/endian, or file is not sequential unformatted.".format(n1, n2)
            )
        return payload


def detect_fortran_format(filename):
    """Return (marker_bytes, endian) that makes the first record length 12."""
    candidates = [(4, "<"), (4, ">"), (8, "<"), (8, ">")]
    for marker_bytes, endian in candidates:
        try:
            with FortranRecordReader(filename, marker_bytes, endian) as r:
                pos0 = r.fh.tell()
                n1 = r._read_marker()
                if n1 != 12:
                    continue
                payload = r.fh.read(n1)
                n2 = r._read_marker()
                if n2 != n1 or len(payload) != 12:
                    continue
                dims = np.frombuffer(payload, dtype=np.dtype(endian + "i4"))
                if dims.size == 3 and np.all(dims > 0):
                    return marker_bytes, endian
                r.fh.seek(pos0)
        except Exception:
            pass
    raise RuntimeError(
        "Could not auto-detect Fortran record format. Try --record-format fortran4 "
        "or --record-format fortran8, and/or --endian little/big."
    )


def parse_args():
    p = argparse.ArgumentParser(
        description="Stream-shrink MDPL2 2048^3 density field and plot MUSIC cluster-cell density DF."
    )
    p.add_argument("--density-file", default=os.path.join(ROOT, "data", "grids", "dmdens_cic_130.dat"))
    p.add_argument("--centres-file", default=os.path.join(ROOT, "data", "centres", "MUSIC_PLANCK_centers.txt"))
    p.add_argument("--full-grid", type=int, default=2048)
    p.add_argument("--coarse-grid", type=int, default=128)
    p.add_argument("--box-size", type=float, default=BOX_SIZE_MPC_H)
    p.add_argument("--out-cube", default=None, help="Default: den{coarse_grid}.npy")
    p.add_argument("--out-table", default="sigma8_cluster_cell_densities.txt")
    p.add_argument("--out-fig", default="sigma8_density_df.png")
    p.add_argument("--force", action="store_true")
    p.add_argument("--bins", type=int, default=100)
    p.add_argument("--log-range", type=float, nargs=2, default=(-1.5, 2.0))
    p.add_argument("--record-format", choices=("auto", "fortran4", "fortran8", "raw"), default="auto",
                   help="raw means no Fortran record markers: optional 3-int header then raw float32 slabs")
    p.add_argument("--endian", choices=("auto", "little", "big", "native"), default="auto")
    p.add_argument("--raw-has-header", action="store_true",
                   help="Only used with --record-format raw: first 3 int32 values are nx,ny,nz")
    p.add_argument("--max-slices", type=int, default=None,
                   help="Debug only: stop after this many input z-slices")
    return p.parse_args()


def endian_code(name):
    if name == "little":
        return "<"
    if name == "big":
        return ">"
    if name == "native":
        return "="
    raise ValueError("endian must be little, big, or native")


def read_music_centres(path):
    data = np.loadtxt(str(path), comments="#")
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 4:
        raise ValueError("{} must contain at least id, x, y, z columns".format(path))
    return data


def centre_cells_zyx(centres, coarse_grid, box_size):
    """Return columns [id, iz, iy, ix], matching cube indexing rho[iz,iy,ix]."""
    ids = centres[:, 0].astype(np.int64)
    xyz = centres[:, 1:4]
    cells_xyz = np.floor((xyz % box_size) / box_size * coarse_grid).astype(np.int64)
    cells_xyz = np.clip(cells_xyz, 0, coarse_grid - 1)
    ix = cells_xyz[:, 0]
    iy = cells_xyz[:, 1]
    iz = cells_xyz[:, 2]
    return np.column_stack((ids, iz, iy, ix))


def block_sum_plane_yx(flat, ny, nx, shrink):
    """Return coarse [yc,xc] block sums for one fine z-plane."""
    plane_yx = flat.reshape((ny, nx))
    nyc = ny // shrink
    nxc = nx // shrink
    return plane_yx.reshape(nyc, shrink, nxc, shrink).sum(axis=(1, 3), dtype=np.float64)


def downsample_fortran_density(density_file, out_cube, full_grid, coarse_grid,
                               record_format="auto", endian="auto", max_slices=None):
    if full_grid % coarse_grid != 0:
        raise ValueError("full_grid must be an integer multiple of coarse_grid")

    shrink = full_grid // coarse_grid
    rho_sum = np.zeros((coarse_grid, coarse_grid, coarse_grid), dtype=np.float64)

    density_file = str(density_file)

    if record_format == "auto":
        marker_bytes, ecode = detect_fortran_format(density_file)
    elif record_format == "fortran4":
        marker_bytes = 4
        ecode = "<" if endian == "auto" else endian_code(endian)
    elif record_format == "fortran8":
        marker_bytes = 8
        ecode = "<" if endian == "auto" else endian_code(endian)
    else:
        return downsample_raw_density(density_file, out_cube, full_grid, coarse_grid,
                                      endian=endian, raw_has_header=False,
                                      max_slices=max_slices)

    print("Reading Fortran unformatted file: marker_bytes={}, endian={}".format(marker_bytes, ecode))

    with FortranRecordReader(density_file, marker_bytes, ecode) as r:
        header = r.read_record()
        dims = np.frombuffer(header, dtype=np.dtype(ecode + "i4"))
        if dims.size != 3:
            raise ValueError("Expected 3 int32 dimensions in first record, got {}".format(dims))
        nx, ny, nz = [int(v) for v in dims]
        print("Input grid from file: nx={}, ny={}, nz={}".format(nx, ny, nz))

        if (nx, ny, nz) != (full_grid, full_grid, full_grid):
            raise ValueError("File grid {} does not match --full-grid={}^3".format((nx, ny, nz), full_grid))

        dtype_f4 = np.dtype(ecode + "f4")
        nread = nz if max_slices is None else min(nz, max_slices)
        expected_bytes = nx * ny * 4

        for kz in range(nread):
            payload = r.read_record()
            if len(payload) != expected_bytes:
                raise ValueError(
                    "Slice {}: expected {} bytes = {} float32 values, got {} bytes".format(
                        kz, expected_bytes, nx * ny, len(payload)
                    )
                )
            flat = np.frombuffer(payload, dtype=dtype_f4, count=nx * ny)
            zc = kz // shrink
            rho_sum[zc] += block_sum_plane_yx(flat, ny, nx, shrink)

            if (kz + 1) % 64 == 0 or kz == 0 or kz + 1 == nread:
                print("Read z-slice {}/{}".format(kz + 1, nread))

    if max_slices is not None and max_slices < full_grid:
        print("WARNING: --max-slices used; output cube is incomplete and for debugging only.")

    rho_mean = rho_sum / float(shrink ** 3)
    np.save(str(out_cube), rho_mean)
    print("Saved coarse cube: {} shape={}".format(out_cube, rho_mean.shape))
    return rho_mean


def downsample_raw_density(density_file, out_cube, full_grid, coarse_grid,
                           endian="auto", raw_has_header=False, max_slices=None):
    if full_grid % coarse_grid != 0:
        raise ValueError("full_grid must be an integer multiple of coarse_grid")
    ecode = "<" if endian == "auto" else endian_code(endian)
    shrink = full_grid // coarse_grid
    rho_sum = np.zeros((coarse_grid, coarse_grid, coarse_grid), dtype=np.float64)

    nx = ny = nz = full_grid
    with open(str(density_file), "rb") as fh:
        if raw_has_header:
            dims = np.fromfile(fh, dtype=np.dtype(ecode + "i4"), count=3)
            if dims.size != 3:
                raise IOError("Could not read raw 3-int header")
            nx, ny, nz = [int(v) for v in dims]
            print("Raw input header: nx={}, ny={}, nz={}".format(nx, ny, nz))

        if (nx, ny, nz) != (full_grid, full_grid, full_grid):
            raise ValueError("File grid {} does not match --full-grid={}^3".format((nx, ny, nz), full_grid))

        nread = nz if max_slices is None else min(nz, max_slices)
        count = nx * ny
        dtype_f4 = np.dtype(ecode + "f4")
        for kz in range(nread):
            flat = np.fromfile(fh, dtype=dtype_f4, count=count)
            if flat.size != count:
                raise IOError("Slice {}: expected {} float32 values, got {}".format(kz, count, flat.size))
            zc = kz // shrink
            rho_sum[zc] += block_sum_plane_yx(flat, ny, nx, shrink)
            if (kz + 1) % 64 == 0 or kz == 0 or kz + 1 == nread:
                print("Read raw z-slice {}/{}".format(kz + 1, nread))

    rho_mean = rho_sum / float(shrink ** 3)
    np.save(str(out_cube), rho_mean)
    print("Saved coarse cube: {} shape={}".format(out_cube, rho_mean.shape))
    return rho_mean


def load_or_build_cube(args):
    out_cube = Path(args.out_cube or "den{}.npy".format(args.coarse_grid))
    if out_cube.exists() and not args.force:
        print("Reading existing coarse cube: {}".format(out_cube))
        rho = np.load(str(out_cube), mmap_mode="r")
        expected = (args.coarse_grid, args.coarse_grid, args.coarse_grid)
        if rho.shape != expected:
            raise ValueError("Existing cube has shape {}, expected {}".format(rho.shape, expected))
        return rho, out_cube

    if args.record_format == "raw":
        rho = downsample_raw_density(
            Path(args.density_file), out_cube, args.full_grid, args.coarse_grid,
            endian=args.endian, raw_has_header=args.raw_has_header,
            max_slices=args.max_slices,
        )
    else:
        rho = downsample_fortran_density(
            Path(args.density_file), out_cube, args.full_grid, args.coarse_grid,
            record_format=args.record_format, endian=args.endian,
            max_slices=args.max_slices,
        )
    return rho, out_cube


def write_cluster_density_table(path, centres, cells_zyx, rho):
    ids = cells_zyx[:, 0].astype(np.int64)
    iz = cells_zyx[:, 1].astype(np.int64)
    iy = cells_zyx[:, 2].astype(np.int64)
    ix = cells_zyx[:, 3].astype(np.int64)

    dens = np.asarray(rho[iz, iy, ix], dtype=np.float64)
    logdens = np.full(dens.shape, np.nan, dtype=np.float64)
    good = dens > 0.0
    logdens[good] = np.log10(dens[good])

    overdensity = centres[:, 4] if centres.shape[1] > 4 else np.full(len(ids), np.nan)
    out = np.column_stack((ids, ix, iy, iz, dens, logdens, overdensity))
    header = "id ix iy iz rho_mean log10_rho_mean music_overdensity"
    np.savetxt(str(path), out,
               fmt=["%6d", "%5d", "%5d", "%5d", "%.8e", "%.8f", "%.8f"],
               header=header)
    print("Saved cluster-cell densities: {}".format(path))
    return logdens


def plot_density_df(rho, cluster_logrho, out_fig, bins, log_range):
    flat = np.asarray(rho).ravel()
    positive = flat > 0.0
    nbad = int((~positive).sum())
    if nbad:
        print("WARNING: {} non-positive cells omitted from log10 histogram".format(nbad))

    logrho = np.log10(flat[positive])
    cluster_logrho = np.asarray(cluster_logrho)
    cluster_logrho = cluster_logrho[np.isfinite(cluster_logrho)]

    edges = np.linspace(float(log_range[0]), float(log_range[1]), int(bins) + 1)

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.hist(logrho, bins=edges, histtype="step", linewidth=1.5,
            label="All coarse cells")
    ax.hist(cluster_logrho, bins=edges, histtype="stepfilled", alpha=0.35,
            label="Cells containing MUSIC clusters")

    ymax = ax.get_ylim()[1]
    if cluster_logrho.size:
        ax.plot(cluster_logrho, np.full(cluster_logrho.shape, 0.015 * ymax), "|",
                markersize=8, label="Individual cluster cells")

    ax.set_xlabel(r"$\log_{10}\rho$")
    ax.set_ylabel("Number of coarse cells")
    ax.set_yscale("log")
    ax.set_xlim(float(log_range[0]), float(log_range[1]))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(str(out_fig), dpi=200)
    plt.close(fig)
    print("Saved figure: {}".format(out_fig))


def main():
    args = parse_args()
    rho, out_cube = load_or_build_cube(args)

    centres = read_music_centres(Path(args.centres_file))
    cells = centre_cells_zyx(centres, args.coarse_grid, args.box_size)
    print("Read {} MUSIC centres".format(len(centres)))
    print("Unique occupied coarse cells: {}".format(len(np.unique(cells[:, 1:4], axis=0))))

    cluster_logrho = write_cluster_density_table(
        Path(args.out_table), centres, cells, rho
    )
    plot_density_df(
        rho, cluster_logrho, Path(args.out_fig), args.bins, tuple(args.log_range)
    )

    dens = 10.0 ** cluster_logrho[np.isfinite(cluster_logrho)]
    if dens.size:
        print("Cluster-cell rho: min={:.6g}, median={:.6g}, max={:.6g}".format(
            np.min(dens), np.median(dens), np.max(dens)
        ))


if __name__ == "__main__":
    main()
