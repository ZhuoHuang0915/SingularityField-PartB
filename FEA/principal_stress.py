"""Q4 element helpers used to assemble the element stiffness matrices."""

import numpy as np

# fe.py stores element dofs in [TL, TR, BR, BL]; B expects [BL, BR, TR, TL].
EDOF_TO_Q4_PERMUTATION = np.array([6, 7, 4, 5, 2, 3, 0, 1], dtype=int)
GAUSS_POINT = 1.0 / np.sqrt(3.0)
GAUSS_POINTS = [
    (-GAUSS_POINT, -GAUSS_POINT),
    (GAUSS_POINT, -GAUSS_POINT),
    (GAUSS_POINT, GAUSS_POINT),
    (-GAUSS_POINT, GAUSS_POINT),
]


def compute_B_matrix(dx, dy, xi=0.0, eta=0.0):
    dNdxi = 0.25 * np.array([
        -(1.0 - eta),
        (1.0 - eta),
        (1.0 + eta),
        -(1.0 + eta),
    ])
    dNdeta = 0.25 * np.array([
        -(1.0 - xi),
        -(1.0 + xi),
        (1.0 + xi),
        (1.0 - xi),
    ])

    dNdx = (2.0 / dx) * dNdxi
    dNdy = (2.0 / dy) * dNdeta

    B = np.zeros((3, 8))
    B[0, 0::2] = dNdx
    B[1, 1::2] = dNdy
    B[2, 0::2] = dNdy
    B[2, 1::2] = dNdx
    return B
