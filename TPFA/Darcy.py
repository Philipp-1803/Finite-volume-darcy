from TPFA import Darcy_1D, Darcy_2D, Darcy_3D
from grids import Lshape_2D, Lshape_3D


def experiment_1d():
    problem = Darcy_1D.Darcy1D(N=4)
    pressure, fluxgrid_x = problem.solve_1d()

    print("1D")
    print("Pressure", pressure)
    print("Flux", fluxgrid_x)


def experiment_2d():
    problem = Darcy_2D.Darcy2D(N=4)
    pressuregrid, fluxgrid_x, fluxgrid_y = problem.solve_2d()

    print("2D")
    print("Pressure", pressuregrid)
    print("Flux_x", fluxgrid_x)
    print("Flux_y", fluxgrid_y)


def experiment_lshape_2d():
    problem = Lshape_2D.LShape2D(N=4)
    pressuregrid, fluxgrid_x, fluxgrid_y = problem.solve_2d()

    print("L-shape 2D")
    print("Pressure", pressuregrid)
    print("Flux_x", fluxgrid_x)
    print("Flux_y", fluxgrid_y)


def experiment_3d():
    problem = Darcy_3D.Darcy3D(N=4)
    pressuregrid, fluxgrid_x, fluxgrid_y, fluxgrid_z = problem.solve_3d()

    print("3D")
    print("Pressure", pressuregrid)
    print("Flux_x", fluxgrid_x)
    print("Flux_y", fluxgrid_y)
    print("Flux_z", fluxgrid_z)


def experiment_lshape_3d():
    problem = Lshape_3D.LShape3D(N=4)
    pressuregrid, fluxgrid_x, fluxgrid_y, fluxgrid_z = problem.solve_3d()

    print("L-shape 3D")
    print("Pressure", pressuregrid)
    print("Flux_x", fluxgrid_x)
    print("Flux_y", fluxgrid_y)
    print("Flux_z", fluxgrid_z)


if __name__ == "__main__":
    experiment_1d()
    experiment_2d()
    experiment_lshape_2d()
    experiment_3d()
    experiment_lshape_3d()
