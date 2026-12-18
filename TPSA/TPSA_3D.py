"""3D-TPSA auf uniformen kartesischen Gittern, konstante Lamé-Parameter.

Zellwerte: (ux, uy, uz, rx, ry, rz, p); r = mu curl(u), p = lambda div(u).
Die positive z-Richtung zeigt nach oben.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from TPSA.boundary_conditions import validate_neumann_faces

NORMALS = {
    "left": (-1, 0, 0),
    "right": (1, 0, 0),
    "down": (0, -1, 0),
    "up": (0, 1, 0),
    "back": (0, 0, -1),
    "front": (0, 0, 1),
}


def cross_matrix(normal):
    """Matrix C mit C @ v = normal x v."""
    x, y, z = normal
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def assemble_system(grid, mu, lame_lambda, rho, g, neumann_faces=()):
    if grid.centers.shape[1] != 3 or mu <= 0 or lame_lambda <= 0:
        raise ValueError("Erwartet werden ein 3D-Gitter und positive Lamé-Parameter.")

    neumann_faces = validate_neumann_faces(grid, neumann_faces)

    side_faces = {"left", "right", "down", "up"}

    if side_faces <= neumann_faces and grid.array_shape[-2:] == (1, 1):
        raise ValueError("Bei freiem Mantel braucht x oder y mindestens zwei Zellen.")

    rows, cols, values = [], [], []

    def add_block(row_cell, col_cell, block):
        i, j = np.nonzero(block)
        rows.extend(7 * row_cell + i)
        cols.extend(7 * col_cell + j)
        values.extend(block[i, j])

    eye = np.eye(3)  # np.eye erzeugt Einheitsmatrix
    # Hier kommen die Einträge von (K), (R) und (P) vor die nicht von der Fläche e abhängen, sondern nur vom Würfel K
    for cell, volume in enumerate(grid.volumes):
        local = np.zeros((7, 7))
        local[3:6, 3:6] = volume / mu * eye
        local[6, 6] = volume / lame_lambda
        add_block(cell, cell, local)

    for face in grid.interior:
        i, j = face.left, face.right
        area, h = face.measure, face.distance
        normal = (grid.centers[j] - grid.centers[i]) / h
        C = cross_matrix(normal)

        # Fluss aus Zelle i: Anteil der Mittelwerte beider Zellzustände.
        mean = np.zeros((7, 7))
        mean[:3, 3:6] = -area / 2 * C
        mean[:3, 6] = -area / 2 * normal
        mean[3:6, :3] = -area / 2 * C
        mean[6, :3] = -area / 2 * normal

        # Anteil der Differenzen (Zellwert i minus Zellwert j).
        difference = np.zeros((7, 7))
        difference[:3, :3] = 2 * mu * area / h * eye
        difference[6, 6] = area * h / (8 * mu)
        add_block(i, i, mean + difference)
        add_block(i, j, mean - difference)
        add_block(j, i, -mean - difference)
        add_block(j, j, -mean + difference)

    for face in grid.boundary:
        normal = np.array(NORMALS[face.label])
        C = cross_matrix(normal)
        area, d = face.measure, face.distance
        local = np.zeros((7, 7))
        if face.label not in neumann_faces:
            # u_F = 0. Die Randkraft ist eine unbekannte Reaktionskraft.
            local[:3, :3] = 2 * mu * area / d * eye
            local[:3, 3:6] = -area * C
            local[:3, 6] = -area * normal
        else:
            # Spannungsfreier Rand: einseitige Traktionsformel nach u_F auflösen.
            # u_F = u_K - d/(2 mu) * (n x r_K + p_K n).
            trace = np.zeros((3, 7))
            trace[:, :3] = eye
            trace[:, 3:6] = -d / (2 * mu) * C
            trace[:, 6] = -d / (2 * mu) * normal
            local[3:6, :] = -area * C @ trace
            local[6, :] = -area * normal @ trace
        add_block(face.cell, face.cell, local)

    count = len(grid.volumes)
    A = coo_matrix((values, (rows, cols)), shape=(7 * count, 7 * count)).tocsr()
    rhs = np.zeros((count, 7))
    rhs[:, 2] = -rho * g * grid.volumes
    return A, rhs.ravel()


def solve(grid, mu, lame_lambda, rho, g, neumann_faces=()):
    A, rhs = assemble_system(grid, mu, lame_lambda, rho, g, neumann_faces)
    fields = spsolve(A, rhs).reshape(-1, 7)
    return fields[:, :3], fields[:, 3:6], fields[:, 6]
