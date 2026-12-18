from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class InteriorFace:
    left: int
    right: int
    measure: float
    distance: float


@dataclass(frozen=True)
class BoundaryFace:
    cell: int
    label: str  # An welchem Rand die Kante sitzt
    measure: float
    distance: float


class FaceArrays:
    """Geometriedaten in derselben Reihenfolge wie die Flächen des Gitters."""

    def __init__(self, grid):
        n = len(grid.interior)
        self.left = np.empty(n, dtype=np.intp)
        self.right = np.empty(n, dtype=np.intp)
        self.inner_factor = np.empty(n)

        for k, face in enumerate(grid.interior):
            self.left[k] = face.left
            self.right[k] = face.right
            self.inner_factor[k] = face.measure / face.distance

        n = len(grid.boundary)
        self.cell = np.empty(n, dtype=np.intp)
        self.area = np.empty(n)
        self.boundary_factor = np.empty(n)
        groups = (
            {}
        )  # groups sammelt Indeizes der Randkanten die dasselbe Randlabel haben

        for k, face in enumerate(grid.boundary):
            self.cell[k] = face.cell
            self.area[k] = face.measure
            self.boundary_factor[k] = face.measure / face.distance
            groups.setdefault(face.label, []).append(k)

        self.groups = {
            label: np.asarray(indices, dtype=np.intp)
            for label, indices in groups.items()
        }


def prepare_face_arrays(grid):
    """Erstellt die Arrays einmal pro festem Gitter, auch für ältere Gitterklassen."""
    if getattr(grid, "tpfa_faces", None) is None:
        grid.tpfa_faces = FaceArrays(grid)
    return grid.tpfa_faces


def assemble_system(grid, K, pressure_bc, outward_bc, source=None):
    f = prepare_face_arrays(grid)
    n = len(grid.centers)
    rhs = np.zeros(n)

    if source is not None:
        rhs[:] = [source(*point) for point in grid.centers]
        rhs *= grid.volumes

    i, j = f.left, f.right
    T = K * f.inner_factor
    """Für Zelle i: T(p_i-p_j);
       Für Zelle j: T(p_j-p_i)"""
    rows = [i, i, j, j]
    cols = [i, j, j, i]
    values = [T, -T, T, -T]

    for label, idx in f.groups.items():
        cell = f.cell[idx]  # Randkante idx gehört zu Zelle cell

        if label in pressure_bc:
            Tb = K * f.boundary_factor[idx]
            rows.append(cell)
            cols.append(cell)
            values.append(Tb)
            np.add.at(rhs, cell, Tb * pressure_bc[label])
        else:
            np.add.at(rhs, cell, -f.area[idx] * outward_bc[label])

    A = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return A.tocsr(), rhs


def compute_fluxes(grid, K, pressure, pressure_bc, outward_bc):
    """Integrierte Flüsse, innen von left nach right, am Rand nach außen."""
    f = prepare_face_arrays(grid)
    pressure = np.asarray(pressure)

    T = K * f.inner_factor
    interior = T * (pressure[f.left] - pressure[f.right])

    boundary = np.empty(len(f.cell))
    for label, idx in f.groups.items():
        if label in pressure_bc:
            Tb = K * f.boundary_factor[idx]
            boundary[idx] = Tb * (pressure[f.cell[idx]] - pressure_bc[label])
        else:
            boundary[idx] = f.area[idx] * outward_bc[label]

    return interior, boundary


def solve(grid, K, pressure_bc, outward_bc, source=None):
    A, rhs = assemble_system(grid, K, pressure_bc, outward_bc, source)
    pressure = spsolve(A, rhs)
    return pressure, compute_fluxes(grid, K, pressure, pressure_bc, outward_bc)
