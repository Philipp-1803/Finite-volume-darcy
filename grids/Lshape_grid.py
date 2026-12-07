"""Gemeinsames TPFA-Gitter fuer das 2D-L und das 3D-L-Prisma."""

from dataclasses import dataclass

import numpy as np

from TPFA.TPFA import BoundaryFace, InteriorFace, solve

directions_2d = {
    "left": (0, -1),
    "right": (0, 1),
    "down": (-1, 0),
    "up": (1, 0),
}
directions_3d = {
    "left": (0, 0, -1),
    "right": (0, 0, 1),
    "down": (0, -1, 0),
    "up": (0, 1, 0),
    "back": (-1, 0, 0),
    "front": (1, 0, 0),
}


def lshape_cell_ids(N, dim):
    if dim not in (2, 3):
        raise ValueError("dim muss 2 oder 3 sein.")
    if N < 2 or N % 2:
        raise ValueError("N muss eine positive gerade Zellzahl sein.")
    active = np.ones(
        (N,) * dim, dtype=bool
    )  # bei dim=2 array: (N,N) und bei dim=3 array: (N,N,N)
    half = N // 2
    active[..., half:, half:] = False
    ids = np.full(active.shape, -1, dtype=int)
    ids[active] = np.arange(np.count_nonzero(active))
    return ids  # Array mit Nummerierung der aktiven Zellen; sonst -1


def boundary_label(index, direction, N):
    iy, ix = index[-2:]
    if direction == "right" and ix == N - 1:
        return "inlet"
    if direction == "up" and iy == N - 1:
        return "outlet"
    return "wall"


class LShapeGrid:
    def __init__(self, N, dim):
        self.cell_ids = lshape_cell_ids(N, dim)
        directions = directions_2d if dim == 2 else directions_3d
        n_cells = np.count_nonzero(self.cell_ids >= 0)
        h = 1.0 / N
        measure = h ** (dim - 1)
        self.centers = np.empty((n_cells, dim))
        self.volumes = np.full(n_cells, h**dim)
        self.interior = []
        self.boundary = []
        self._interior_slots = []
        self._boundary_slots = []

        for index in np.ndindex(
            self.cell_ids.shape
        ):  # Index ist Position im Array und Cell_id ist die Nummerierung
            cell = self.cell_ids[index]
            if cell == -1:
                continue
            # NumPy: (z, y, x). Geometrische Koordinaten: (x, y, z).
            self.centers[cell] = [
                (i + 0.5) * h for i in reversed(index)
            ]  # Mittelpunkte berechnen
            for direction, step in directions.items():
                adjacent = tuple(i + delta for i, delta in zip(index, step))
                neighbor = -1
                if all(0 <= i < N for i in adjacent):
                    neighbor = self.cell_ids[adjacent]

                sign = sum(step)
                array_axis = step.index(sign)
                axis = dim - 1 - array_axis
                face_index = adjacent if sign > 0 else index

                if neighbor == -1:
                    label = boundary_label(index, direction, N)
                    self.boundary.append(BoundaryFace(cell, label, measure, h / 2))
                    self._boundary_slots.append((axis, face_index, sign))
                elif sign > 0:
                    self.interior.append(InteriorFace(cell, neighbor, measure, h))
                    self._interior_slots.append((axis, face_index))

    def flux_arrays(self, interior, boundary):
        arrays = []
        for axis in range(self.cell_ids.ndim):
            shape = list(self.cell_ids.shape)
            shape[-1 - axis] += 1
            arrays.append(np.full(shape, np.nan))

        for (axis, idx), face, flux in zip(
            self._interior_slots, self.interior, interior
        ):
            arrays[axis][idx] = flux / face.measure
        for (axis, idx, sign), face, flux in zip(
            self._boundary_slots, self.boundary, boundary
        ):
            arrays[axis][idx] = sign * flux / face.measure
        return tuple(arrays)


@dataclass
class LShapeProblem:
    N: int = 4
    K: float = 1.0
    p_inlet: float = 1.0
    p_outlet: float = 0.0

    def solve_on(self, grid):
        pressures = {"inlet": self.p_inlet, "outlet": self.p_outlet}
        pressure, fluxes = solve(grid, self.K, pressures, {"wall": 0.0})
        active = grid.cell_ids >= 0
        pressuregrid = np.full(grid.cell_ids.shape, np.nan)
        pressuregrid[active] = pressure[grid.cell_ids[active]]
        return pressuregrid, *grid.flux_arrays(*fluxes)
