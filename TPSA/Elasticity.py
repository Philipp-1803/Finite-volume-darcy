"""TPSA-Experimente mit Eigengewicht auf Einheitsquadrat und Einheitswürfel."""

import matplotlib.pyplot as plt
import numpy as np

from grids.cartesian_grid import CartesianGrid
from TPSA.TPSA_2D import solve as solve_2d
from TPSA.TPSA_3D import solve as solve_3d


def experiment_2d(N=12, mu=1.0, lame_lambda=1.0, rho=1.0, g=1.0):
    grid = CartesianGrid((N, N))
    displacement, rotation, pressure = solve_2d(grid, mu, lame_lambda, rho, g)
    magnitude = np.linalg.norm(displacement, axis=1)
    print(f"Zellen: {N*N}, Unbekannte: {4*N*N}")
    print(f"Maximale Verschiebung: {magnitude.max():.6g}")

    x, y = grid.centers.T
    ux, uy = displacement.T
    fig, ax = plt.subplots()
    arrows = ax.quiver(
        x, y, ux, uy, magnitude, angles="xy", scale_units="xy", scale=1, cmap="viridis"
    )
    fig.colorbar(arrows, ax=ax, label="Betrag der Verschiebung")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        aspect="equal",
        xlabel="x",
        ylabel="y",
        title="Verschiebung unter Eigengewicht",
    )
    fig.tight_layout()
    plt.show()
    return displacement, rotation, pressure


def experiment_3d(N=6, mu=1.0, lame_lambda=1.0, rho=1.0, g=1.0, support="all_fixed"):
    grid = CartesianGrid((N, N, N))
    u, rotation, pressure = solve_3d(grid, mu, lame_lambda, rho, g, support)
    print(f"Zellen: {N**3}, Unbekannte: {7*N**3}")
    print(f"Maximale Verschiebung: {np.linalg.norm(u, axis=1).max():.6g}")

    # Rekonstruktion an den Flächenmitten der Oberseite z = 1.
    top = [face for face in grid.boundary if face.label == "front"]
    cells = [face.cell for face in top]
    top_z = np.ones(len(cells))
    if support == "bottom_fixed":
        distance = np.array([face.distance for face in top])
        top_z += u[cells, 2] - distance * pressure[cells] / (2 * mu)
    print(
        f"Höhe der Oberseite an Flächenmitten: {top_z.min():.6g} bis {top_z.max():.6g}"
    )

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.quiver(*grid.centers.T, *u.T, length=1, normalize=False)
    ax.scatter(
        *grid.centers[cells, :2].T,
        top_z,
        color="tab:red",
        s=10,
        label="Höhe der Oberseite über ursprünglichem (x,y)",
    )
    ax.set(
        xlabel="x",
        ylabel="y",
        zlabel="z",
        xlim=(0, 1),
        ylim=(0, 1),
        zlim=(min(0, top_z.min(), (grid.centers + u)[:, 2].min()), 1),
        title="Verschiebung unter Eigengewicht",
    )
    ax.set_box_aspect((1, 1, 1))
    ax.legend()
    fig.tight_layout()
    plt.show()
    return u, rotation, pressure


if __name__ == "__main__":
    experiment_3d()
