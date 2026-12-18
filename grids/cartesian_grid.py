import math
import numpy as np

from TPFA.TPFA import InteriorFace, BoundaryFace, prepare_face_arrays


class CartesianGrid:
    def __init__(self, shape, a=0.0, b=1.0):
        if not 1 <= len(shape) <= 3 or min(shape) < 1 or b <= a:
            raise ValueError("Erwartet werden 1 bis 3 positive Zellzahlen und a < b.")
        self.array_shape = tuple(reversed(shape))  # NumPy indiziert [z, y, x]
        widths = [(b - a) / n for n in shape]
        volume = math.prod(widths)
        n_cells = math.prod(shape)
        self.volumes = np.full(n_cells, volume)
        self.centers = np.empty((n_cells, len(shape)))  # Liste mit n_cells Koordinaten
        self.interior = []
        self.boundary = []
        self._interior_slots = []
        self._boundary_slots = []
        labels = (("left", "right"), ("down", "up"), ("back", "front"))

        for cell, index in enumerate(
            np.ndindex(self.array_shape)
        ):  # Nummerierung der Zellen und Ausgabe aller Zellen nacheinander
            stride = 1
            for axis, (n, h) in enumerate(zip(shape, widths)):
                pos = index[-1 - axis]
                self.centers[cell, axis] = a + (pos + 0.5) * h
                area = volume / h
                upper = list(index)
                upper[-1 - axis] += 1
                if pos == 0:
                    self.boundary.append(
                        BoundaryFace(cell, labels[axis][0], area, h / 2)
                    )
                    self._boundary_slots.append((axis, index, -1))
                if pos + 1 == n:
                    self.boundary.append(
                        BoundaryFace(cell, labels[axis][1], area, h / 2)
                    )
                    self._boundary_slots.append((axis, tuple(upper), 1))
                else:
                    self.interior.append(InteriorFace(cell, cell + stride, area, h))
                    self._interior_slots.append((axis, tuple(upper)))
                stride *= n

        prepare_face_arrays(self)

    def flux_arrays(self, interior, boundary):
        """Flussdichten in positiver Achsenrichtung für die bisherige Ausgabe."""
        arrays = []
        for axis in range(len(self.array_shape)):
            shape = list(self.array_shape)
            shape[-1 - axis] += 1
            arrays.append(np.empty(shape))
        for (axis, idx), face, flux in zip(
            self._interior_slots, self.interior, interior
        ):
            arrays[axis][idx] = flux / face.measure
        for (axis, idx, sign), face, flux in zip(
            self._boundary_slots, self.boundary, boundary
        ):
            arrays[axis][idx] = sign * flux / face.measure
        return tuple(arrays)
