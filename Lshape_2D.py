from dataclasses import dataclass

import numpy as np

from TPFA import BoundaryFace, InteriorFace, solve

directions = {
    "left": (0, -1),
    "right": (0, 1),
    "down": (-1, 0),
    "up": (1, 0),
}


def lshape_cell_ids(N):
    if N < 2 or N % 2 != 0:
        raise ValueError("N muss eine positive gerade Zellzahl sein.")

    active = np.ones((N, N), dtype=bool)
    half = N // 2
    active[half:, half:] = False

    cell_ids = np.full(active.shape, -1, dtype=int)
    cell_ids[active] = np.arange(np.count_nonzero(active))
    return cell_ids


def neighbor_cell_id(cell_ids, iy, ix, dy, dx):
    ny, nx = cell_ids.shape
    neighbor_y = iy + dy
    neighbor_x = ix + dx

    if 0 <= neighbor_y < ny and 0 <= neighbor_x < nx:
        return int(cell_ids[neighbor_y, neighbor_x])

    return -1


def boundary_label(cell_ids, iy, ix, direction):
    """Bestimmt das Label einer bereits erkannten Randkante."""
    ny, nx = cell_ids.shape

    if direction == "right" and ix == nx - 1:
        return "inlet"

    if direction == "up" and iy == ny - 1:
        return "outlet"

    return "wall"


class LShapeGrid2D:
    def __init__(self, N):
        self.cell_ids = lshape_cell_ids(N)
        h = 1.0 / N
        n_cells = np.count_nonzero(self.cell_ids >= 0)

        self.centers = np.empty((n_cells, 2))
        self.volumes = np.full(n_cells, h**2)
        self.interior = []
        self.boundary = []

        self._interior_slots = []
        self._boundary_slots = []

        for iy, ix in np.ndindex(self.cell_ids.shape):
            cell = int(self.cell_ids[iy, ix])
            if cell == -1:
                continue

            self.centers[cell] = ((ix + 0.5) * h, (iy + 0.5) * h)

            for direction, (dy, dx) in directions.items():
                neighbor = neighbor_cell_id(self.cell_ids, iy, ix, dy, dx)

                axis = 0 if dx != 0 else 1
                face_index = (iy + max(dy, 0), ix + max(dx, 0))

                if neighbor == -1:
                    label = boundary_label(self.cell_ids, iy, ix, direction)
                    self.boundary.append(
                        BoundaryFace(cell, label, measure=h, distance=h / 2)
                    )
                    sign = dx if axis == 0 else dy
                    self._boundary_slots.append((axis, face_index, sign))
                elif direction in ("right", "up"):
                    self.interior.append(
                        InteriorFace(cell, neighbor, measure=h, distance=h)
                    )
                    self._interior_slots.append((axis, face_index))

    def flux_arrays(self, interior, boundary):
        ny, nx = self.cell_ids.shape
        fluxgrid_x = np.full((ny, nx + 1), np.nan)
        fluxgrid_y = np.full((ny + 1, nx), np.nan)
        arrays = (fluxgrid_x, fluxgrid_y)

        for (axis, idx), face, flux in zip(
            self._interior_slots, self.interior, interior
        ):
            arrays[axis][idx] = flux / face.measure

        for (axis, idx, sign), face, flux in zip(
            self._boundary_slots, self.boundary, boundary
        ):
            arrays[axis][idx] = sign * flux / face.measure

        return fluxgrid_x, fluxgrid_y


@dataclass
class LShape2D:
    N: int = 4
    K: float = 1.0
    p_inlet: float = 1.0
    p_outlet: float = 0.0

    def solve_2d(self):
        grid = LShapeGrid2D(self.N)
        pressures = {"inlet": self.p_inlet, "outlet": self.p_outlet}
        outward = {"wall": 0.0}

        pressure, fluxes = solve(grid, self.K, pressures, outward)

        active = grid.cell_ids >= 0
        pressuregrid = np.full(grid.cell_ids.shape, np.nan)
        pressuregrid[active] = pressure[grid.cell_ids[active]]

        return pressuregrid, *grid.flux_arrays(*fluxes)
