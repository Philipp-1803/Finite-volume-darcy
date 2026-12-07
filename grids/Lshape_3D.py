from grids.Lshape_grid import LShapeGrid, LShapeProblem


class LShapeGrid3D(LShapeGrid):
    def __init__(self, N):
        super().__init__(N, dim=3)


class LShape3D(LShapeProblem):
    def solve_3d(self):
        return self.solve_on(LShapeGrid3D(self.N))


if __name__ == "__main__":
    import numpy as np

    pressure, ux, uy, uz = LShape3D().solve_3d()
    print("Druck in der ersten z-Schicht:\n", pressure[0])
    print("Maximaler Betrag von u_z:", np.nanmax(np.abs(uz)))
