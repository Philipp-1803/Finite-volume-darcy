from dataclasses import dataclass

import numpy as np

from grids.cartesian_grid import CartesianGrid
from TPFA.TPFA import solve


@dataclass
class Darcy3D:
    N: int = 4
    a: float = 0.0
    b: float = 1.0
    K: float = 1.0
    p_left: float = 1.0
    p_right: float = 0.0
    u_down: float = 2.0
    u_up: float = 0.0

    def source(self, x, y, z):
        return 8 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * z)

    def solve_3d(self):
        grid = CartesianGrid((self.N, self.N, self.N), self.a, self.b)
        pressures = {"left": self.p_left, "right": self.p_right}
        outward = {"down": self.u_down, "up": self.u_up, "back": 0.0, "front": 0.0}
        pressure, fluxes = solve(grid, self.K, pressures, outward, self.source)
        return (pressure.reshape(grid.array_shape), *grid.flux_arrays(*fluxes))


if __name__ == "__main__":
    print(Darcy3D().solve_3d())
