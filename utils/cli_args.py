"""Command-line parameters for the topology and toolpath optimization run."""

import argparse
import math


LOSS_WEIGHTS = {
    'complianceLossWeight': ('--w-comp', 1.0, 'Compliance objective weight.'),
    'lambda1Max': ('--w-space', 7.0, 'Maximum toolpath-spacing loss weight.'),
    'singularityChargeTernaryLossWeight': ('--w-q', 2.0, 'Final singularity-charge ternarization weight.'),
    'singularityFailureLossWeight': ('--w-fail', 1.0, 'Initial local resin-failure loss weight.'),
    'singularitySeparationLossWeight': ('--w-sep', 1.0, 'Initial singularity-separation loss weight.'),
    'curvatureLossWeight': ('--w-curv', 1.0, 'Initial background-field curvature loss weight.'),
    'jointVolumePenaltyWeight': ('--w-vol', 1.0, 'Initial volume-constraint weight for joint optimization.'),
}


# Fixed settings, not available on the command line; change them here.
FIXED_SETTINGS = {
    'learningRate': 1.0e-3,                    # Initial scalar-field network learning rate.
    'jointDensityLearningRate': 5.0e-3,        # Initial density-network learning rate (joint only).
    'singularityCoordinateLearningRate': 1.0,  # Initial singularity-coordinate learning rate.
    'singularityChargeLearningRate': 2.0e-1,   # Initial singularity-charge parameter learning rate.
    'numEpochs': 500,                          # Minimum iterations before convergence stopping.
    'maxNumEpochs': 1000,                      # Maximum optimization iterations.
}


def build_parser():
    parser = argparse.ArgumentParser(
        description='Optimize toolpaths on a fixed topology or jointly optimize topology and toolpaths.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        '--case', dest='exampleName',
        choices=('Michell',),
        default='Michell',
        help='Example defining the mesh, loads, boundary conditions, symmetry and initial field axis.',
    )
    parser.add_argument('--spacing', type=float, metavar='MM', default=1.0, help='Target toolpath spacing in mm.')
    parser.add_argument(
        '--sing', dest='useSingularityTerm', action=argparse.BooleanOptionalAction, default=True,
        help='Include explicit singularities in the scalar field.',
    )
    parser.add_argument(
        '--ns', dest='psiSingularityCount', type=int, metavar='N', default=18,
        help='Candidate count before mirroring; symmetric examples add mirrored candidates.',
    )
    parser.add_argument(
        '--joint', dest='jointOptimization', action=argparse.BooleanOptionalAction, default=False,
        help='Jointly optimize topology and toolpaths; otherwise keep the topology fixed.',
    )
    parser.add_argument(
        '--vol', dest='desiredVolumeFraction', type=float, metavar='V', default=1.0,
        help='Initial density and, for joint optimization, target volume fraction.',
    )
    for name, (option, default, help_text) in LOSS_WEIGHTS.items():
        parser.add_argument(option, dest=name, type=float, metavar='W', default=default, help=help_text)
    parser.add_argument('--out', dest='resultPath', metavar='PATH', default='result.npz',
                        help='NPZ file for the final psi, rho and singularities.')
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.spacing) or args.spacing <= 0:
        parser.error('--spacing must be finite and greater than zero.')
    if not 0.0 <= args.desiredVolumeFraction <= 1.0:
        parser.error('--vol must be between zero and one.')
    if args.psiSingularityCount < 0:
        parser.error('--ns must be nonnegative.')
    for name, (option, _default, _help) in LOSS_WEIGHTS.items():
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(option + ' must be finite and nonnegative.')
    for name, value in FIXED_SETTINGS.items():
        setattr(args, name, value)
    return args
