"""TPSA auf einem uniformen kartesischen 2D-Gitter, u = 0 am ganzen Rand.

Zellweise Reihenfolge (ux, uy, r, p), mit r = mu * curl(u)
und p = lame_lambda * div(u). Alle Materialparameter sind konstant.
"""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from TPSA.boundary_conditions import validate_neumann_faces

NORMALS = {
    "left": (-1, 0),
    "right": (1, 0),
    "down": (0, -1),
    "up": (0, 1),
}


def assemble_rhs(grid, rho, g):
    rhs = np.zeros((len(grid.volumes), 4))
    rhs[:, 1] = -rho * g * grid.volumes
    return rhs.ravel()


def assemble_system(grid, mu, lame_lambda, rho, g, neumann_faces=()):
    if grid.centers.shape[1] != 2 or mu <= 0 or lame_lambda <= 0:
        raise ValueError("Erwartet werden ein 2D-Gitter und positive Lamé-Parameter.")

    neumann_faces = validate_neumann_faces(grid, neumann_faces)

    size = 4 * len(grid.volumes)
    A = lil_matrix((size, size))
    for cell, volume in enumerate(grid.volumes):
        i = 4 * cell
        A[i + 2, i + 2] = volume / mu
        A[i + 3, i + 3] = volume / lame_lambda

    for face in grid.interior:
        left, right = face.left, face.right
        distance, length = face.distance, face.measure
        normal = (grid.centers[right] - grid.centers[left]) / distance
        tangent = (-normal[1], normal[0])
        stiffness = 2 * mu * length / distance
        stabilization = length * distance / (8 * mu)
        i, j = 4 * left, 4 * right

        # Gemeinsamer Kantenbeitrag mit entgegengesetztem Vorzeichen
        # in den Bilanzen der beiden Zellen.
        for row, sign in ((i, 1), (j, -1)):
            for d in range(2):
                A[row + d, i + d] += sign * stiffness
                A[row + d, j + d] -= sign * stiffness
                for col in (i, j):
                    half_length = sign * length / 2
                    A[row + d, col + 2] += half_length * tangent[d]
                    A[row + d, col + 3] -= half_length * normal[d]
                    A[row + 2, col + d] -= half_length * tangent[d]
                    A[row + 3, col + d] -= half_length * normal[d]
            A[row + 3, i + 3] += sign * stabilization
            A[row + 3, j + 3] -= sign * stabilization

    for face in grid.boundary:
        i = 4 * face.cell
        normal = NORMALS[face.label]
        tangent = (-normal[1], normal[0])
        length, distance = face.measure, face.distance

        if face.label not in neumann_faces:
            # Homogene Dirichlet-Randbedingung
            for d in range(2):
                A[i + d, i + d] += 2 * mu * length / distance
                A[i + d, i + 2] += length * tangent[d]
                A[i + d, i + 3] -= length * normal[d]

        else:
            # Homogene Neumann-Randbedingung
            beta = distance / (2 * mu)

            for d in range(2):
                A[i + 2, i + d] -= length * tangent[d]
                A[i + 3, i + d] -= length * normal[d]

            A[i + 2, i + 2] -= length * beta
            A[i + 3, i + 3] += length * beta

    return A.tocsr(), assemble_rhs(grid, rho, g)


def solve(grid, mu, lame_lambda, rho, g, neumann_faces=()):
    A, rhs = assemble_system(grid, mu, lame_lambda, rho, g, neumann_faces)
    values = spsolve(A, rhs).reshape(-1, 4)
    return values[:, :2], values[:, 2], values[:, 3]
