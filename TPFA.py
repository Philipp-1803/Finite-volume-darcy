from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class InteriorFace:
    left: int  # Startzelle der Orientierung
    right: int  # Zielzelle
    measure: float
    distance: float


@dataclass(frozen=True)
class BoundaryFace:
    cell: int
    label: str
    measure: float
    distance: float


def assemble_system(grid, K, pressure_bc, outward_bc, source=None):
    n = len(grid.centers)
    A = lil_matrix((n, n), dtype=float)
    rhs = np.zeros(n)
    if source is not None:
        rhs[:] = [source(*point) for point in grid.centers]
        rhs *= grid.volumes

    for face in grid.interior:
        i, j = face.left, face.right
        T = K * face.measure / face.distance
        A[i, i] += T
        A[i, j] -= T
        A[j, j] += T
        A[j, i] -= T

    for face in grid.boundary:
        i = face.cell
        if face.label in pressure_bc:
            T = K * face.measure / face.distance
            A[i, i] += T
            rhs[i] += T * pressure_bc[face.label]
        else:
            rhs[i] -= face.measure * outward_bc[face.label]
    return A.tocsr(), rhs


def compute_fluxes(grid, K, pressure, pressure_bc, outward_bc):
    """Integrierte Flüsse, innen von left nach right, am Rand nach außen."""
    interior = []
    boundary = []
    for face in grid.interior:
        T = K * face.measure / face.distance
        interior.append(T * (pressure[face.left] - pressure[face.right]))
    for face in grid.boundary:
        if face.label in pressure_bc:
            T = K * face.measure / face.distance
            flux = T * (pressure[face.cell] - pressure_bc[face.label])
        else:
            flux = face.measure * outward_bc[face.label]
        boundary.append(flux)
    return np.asarray(interior), np.asarray(boundary)


def solve(grid, K, pressure_bc, outward_bc, source=None):
    A, rhs = assemble_system(grid, K, pressure_bc, outward_bc, source)
    pressure = spsolve(A, rhs)
    return pressure, compute_fluxes(grid, K, pressure, pressure_bc, outward_bc)
