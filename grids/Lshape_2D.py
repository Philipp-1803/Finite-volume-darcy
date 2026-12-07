from grids.Lshape_grid import LShapeGrid, LShapeProblem


class LShapeGrid2D(LShapeGrid):
    def __init__(self, N):
        super().__init__(N, dim=2)


class LShape2D(LShapeProblem):
    def solve_2d(self):
        return self.solve_on(LShapeGrid2D(self.N))
