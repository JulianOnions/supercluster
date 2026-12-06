import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import sys
import numpy as np
import matplotlib.pyplot as plt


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

scale = int(sys.argv[1]) if len(sys.argv) > 1 else 128
box_size = 1000.0
coarse_grid = scale
rhos = np.load(f"dmdens{scale}.npy")
print("Density grid shape:", rhos.shape)

centers = np.loadtxt(os.path.join(ROOT, "data", "centres", "MUSIC_PLANCK_centers.txt"), comments="#")
ids = centers[:, 0].astype(np.int64)
xyz = centers[:, 1:4]
print(f"Loaded {len(ids)} cluster centers from MUSIC_PLANCK_centers.txt")
print(f"Value {ids[0]} corresponds to position {xyz[0]} Mpc/h")
cells_xyz = np.floor((xyz % box_size) / box_size * coarse_grid).astype(np.int64)
cells_xyz = np.clip(cells_xyz, 0, coarse_grid - 1)
print(f"Value {ids[0]} corresponds to cell {cells_xyz[0]} in {coarse_grid}^3 grid")
        
ix = cells_xyz[:, 0].astype(np.int64)
iy = cells_xyz[:, 1].astype(np.int64)
iz = cells_xyz[:, 2].astype(np.int64)

print("Mapped centers", ix[0], iy[0], iz[0], "to cell indices for cluster", ids[0])
dens = np.asarray(rhos[ix, iy, iz], dtype=np.float64)
# print(f"Density values for cluster {ids[0:10]}: {dens[0:10]} (log10: {np.log10(dens[0]) if dens[0] > 0.0 else 'N/A'})"    )
logdens = np.full(dens.shape, np.nan, dtype=np.float64)
good = dens > 0.0
logdens[good] = np.log10(dens[good])

minx, maxx = np.log10(rhos[rhos>0].min())-0.5, np.log10(rhos.max())+0.5
# if minx > 0.5: minx = minx - 0.5
# if maxx < 5.0: maxx = maxx + 0.5
print(f"Range of log10 densities at cluster centers: {minx} to {maxx}")
plot_density_df(rhos, cluster_logrho=logdens, out_fig=f"jpo_density_histogram_{scale}.png", bins=100, log_range=(minx, maxx))