"""Run topology-toolpath co-optimization or fixed-topology toolpath optimization."""

from pathlib import Path

from utils.cli_args import parse_args


def main(argv=None):
    parameters = vars(parse_args(argv))
    result_path = Path(parameters.pop('resultPath'))

    import numpy as np
    from modules.TOoptimizer import TopologyOptimizer

    topOpt = TopologyOptimizer.from_parameters(parameters)
    topOpt.trainPsiField(parameters, stressDensity=topOpt.density)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, 'wb') as file:
        np.savez_compressed(file, **topOpt.buildResultArrays())
    print(f'Result saved to {result_path}')


if __name__ == '__main__':
    main()
