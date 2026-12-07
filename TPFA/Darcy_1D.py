from dataclasses import dataclass

from grids.cartesian_grid import CartesianGrid
from TPFA.TPFA import solve


@dataclass
class Darcy1D:
    N: int = 4
    a: float = 0.0
    b: float = 1.0
    K: float = 1.0
    p_left: float = 1.0
    p_right: float = 0.0

    def solve_1d(self):
        grid = CartesianGrid((self.N,), self.a, self.b)
        pressures = {"left": self.p_left, "right": self.p_right}
        outward = {}
        pressure, fluxes = solve(grid, self.K, pressures, outward)
        return (pressure.reshape(grid.array_shape), *grid.flux_arrays(*fluxes))


if __name__ == "__main__":
    print(Darcy1D().solve_1d())
