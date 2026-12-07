"""Druck und Darcy-Geschwindigkeit im L-Prisma darstellen."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from grids.Lshape_3D import LShape3D


def plot_lshape_3d(N=4, K=1.0, p_inlet=1.0, p_outlet=0.0):
    problem = LShape3D(N=N, K=K, p_inlet=p_inlet, p_outlet=p_outlet)
    p, ux, uy, uz = problem.solve_3d()
    h = 1 / N
    edges = np.linspace(0, 1, N + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    cmap = plt.get_cmap("viridis")
    norm = Normalize(min(p_inlet, p_outlet), max(p_inlet, p_outlet))

    fig = plt.figure(figsize=(11, 5.3), layout="constrained")
    fig.suptitle("Darcy-Strömung im L-Prisma", fontsize=17)
    volume = fig.add_subplot(121, projection="3d")
    # Der Solver indiziert [z, y, x], voxels erwartet [x, y, z].
    coords = np.meshgrid(edges, edges, edges, indexing="ij")
    volume.voxels(
        *coords,
        np.isfinite(p.T),
        facecolors=cmap(norm(p.T)),
        edgecolor="#586275",
        linewidth=0.5,
        shade=False,
    )
    volume.set(
        xlabel="x", ylabel="y", zlabel="z", title="Druck auf den äußeren Zellflächen"
    )
    volume.set_box_aspect((1, 1, 1))
    volume.view_init(elev=27, azim=48)

    # Je zwei gegenüberliegende Flussdichten zum Zellmittelpunkt mitteln.
    iz = N // 2
    u = (ux[iz, :, :-1] + ux[iz, :, 1:]) / 2
    v = (uy[iz, :-1, :] + uy[iz, 1:, :]) / 2
    section = fig.add_subplot(122)
    section.pcolormesh(edges, edges, p[iz], cmap=cmap, norm=norm)
    speed = np.nanmax(np.hypot(u, v))
    if speed > 0:
        section.quiver(
            centers,
            centers,
            u,
            v,
            angles="xy",
            scale_units="xy",
            scale=speed / (0.72 * h),
            pivot="mid",
            color="white",
        )
    section.plot([1, 1], [0, 0.5], color="#243246", lw=3)
    section.plot([0, 0.5], [1, 1], color="#243246", lw=3)
    section.text(1.025, 0.25, "Einlass", rotation=90, va="center")
    section.text(0.25, 1.025, "Auslass", ha="center")
    section.set(
        xlim=(-0.03, 1.12),
        ylim=(-0.03, 1.12),
        aspect="equal",
        xlabel="x",
        ylabel="y",
        title=f"Strömung im Schnitt bei z = {centers[iz]:g}",
    )
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=section, shrink=0.74, label="Druck p"
    )
    return fig


if __name__ == "__main__":
    fig = plot_lshape_3d(N=32, K=1.0, p_inlet=1.0, p_outlet=0.0)
    fig.savefig(Path(__file__).with_name("Lshape_3D_Ansicht.png"), dpi=180)
    plt.show()
