import numpy as np


def build_example(parameters):
    exampleName = parameters['exampleName']
    if(exampleName == 'Michell'):
        nelx = 60
        nely = 20
        elemSize = np.array([1.0, 1.0])
    else:
        raise ValueError(f"Unsupported exampleName: {exampleName}.")

    mesh = {'nelx': nelx, 'nely': nely, 'elemSize': elemSize}
    bc = build_bc_by_name(exampleName, nelx, nely, elemSize)
    if bc.get('linearBaseAxis') not in ('x', 'y'):
        raise ValueError(
            f"Example {exampleName} must set linearBaseAxis to 'x' or 'y' "
            "(axis of the initial linear toolpath field)."
        )
    return mesh, bc


def build_bc_by_name(exampleName, nelx, nely, elemSize):

    if(exampleName == 'Michell'):
        physics = 'Structural'
        ndof = 2*(nelx + 1)*(nely + 1)
        force = np.zeros((ndof,1))

        left_bottom_node = 0
        right_bottom_node = nelx*(nely + 1)
        fixed = np.array([
            2*left_bottom_node,
            2*left_bottom_node + 1,
            2*right_bottom_node + 1
        ], dtype=int)

        # Concentrated 1000 N downward load at the top-center node.
        top_center_node = int(round(0.5*nelx))*(nely + 1) + nely
        force[2*top_center_node + 1, 0] = -1000.0

        symXAxis = {'isOn':False, 'midPt':0.5*nely}
        symYAxis = {'isOn':True, 'midPt':0.5*nelx}
        bc = {
            'exampleName': exampleName,
            'physics': physics,
            'force': force,
            'fixed': fixed,
            'symXAxis': symXAxis,
            'symYAxis': symYAxis,
            # Initial linear toolpath field psi = y/h, i.e. horizontal toolpaths.
            'linearBaseAxis': 'y',
        }
        return bc

    raise ValueError(
        f"Unsupported exampleName: {exampleName}. "
        "Supported examples: Michell."
    )
