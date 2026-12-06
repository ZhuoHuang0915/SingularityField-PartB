# Singularity-Controlled Scalar Fields for Topology-Toolpath Co-Optimization of Continuous Fiber-Reinforced Composites

## 💡 Overview

The mechanical performance of topology-optimized continuous fiber composites
strongly depends on fiber toolpath layout. Existing topology–toolpath
co-optimization methods often face a trade-off between structural performance
and manufacturability, such as uniform toolpath spacing. Introducing
singularities into the underlying toolpath field can improve this balance, but
current representations lack direct control over the presence and locations of
these singularities. In this work, we introduce a singularity-controlled
scalar-field representation for topology-toolpath co-optimization of continuous
fiber-reinforced composites. The proposed representation enables direct control
over the presence and locations of singularities, thereby facilitating the
generation of uniformly spaced, semi-continuous fiber paths while preventing
mechanically weak singular regions from occurring in structurally critical
areas. A neural-network-based computational framework is developed to jointly
optimize the scalar fields governing the structural topology and fiber
toolpaths. Structural stiffness and failure criteria are incorporated into the
optimization together with additional manufacturability objectives. Compared
with those designed using the continuous toolpath representation, composite
structures designed using our method exhibit 18.38% higher stiffness and 35.16%
higher peak load on average.

<p align="center">
  <img src="assets/overview.png" alt="Overview" title="Overview" width="56.83%"><img src="assets/singularity.jpg" alt="Singularity" title="Singularity" width="38.17%">
</p>

The main technical contributions of this work are summarized as follows:

- A new scalar-field representation with direct singularity control, enabling
  semi-continuous fiber paths to be formulated as isocurves of the scalar field;
- A Gaussian-RBF-based formulation that smoothly interpolates the constitutive
  properties around explicit singularities and identifies the corresponding
  resin-dominated neighborhoods for local failure evaluation;
- A neural-network-based computational pipeline for concurrently optimizing the
  density field and the toolpath-governing field while incorporating both
  mechanical-performance and manufacturability objectives.

## 🛠️ Installation

### Experimental setup

The computational experiments in the paper were performed on a workstation
with the following configuration:

- **OS:** Ubuntu 24.04.4 LTS
- **CPU:** AMD EPYC 9655P, 96 cores
- **Memory:** 256 GB RAM
- **GPUs:** 4 NVIDIA GeForce RTX 5090 GPUs, each with 32 GB VRAM

### Install dependencies

Install Git and [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html)
before proceeding. Then clone the repository:

```bash
git clone https://github.com/ZhuoHuang0915/SingularityField-PartB.git
cd SingularityField-PartB
```

Create and activate the environment using [environment.yml](environment.yml).
This installs Python 3.10, PyTorch 2.x, NumPy, SciPy and CVXOPT with the
version constraints specified in the file.

```bash
conda env create -f environment.yml -n singularityfield
conda activate singularityfield
```

For GPU execution, use a PyTorch build compatible with your GPU and CUDA
configuration; see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).
The code uses CUDA when available and otherwise runs on the CPU.

> **Note:** With the same parameter settings, optimization results may differ
> across hardware configurations or software versions.

## 💻 Example

Run the Michell example with fixed-topology toolpath optimization. The command
below explicitly lists the default settings and is equivalent to `python main.py`:

```bash
python main.py \
  --case Michell \
  --spacing 1.0 \
  --sing \
  --ns 18 \
  --no-joint \
  --vol 1.0 \
  --w-comp 1.0 \
  --w-space 7.0 \
  --w-q 2.0 \
  --w-fail 1.0 \
  --w-sep 1.0 \
  --w-curv 1.0 \
  --w-vol 1.0
```

For joint topology–toolpath optimization, replace `--no-joint` with `--joint`
and set the target volume fraction, for example `--vol 0.8`.

View all available options:

```bash
python main.py --help
```

## 📊 Data set & Results

The example (`--case Michell`, the default) is defined in
`modules/examples.py`, including its geometry and boundary conditions.

After optimization, the final result is saved as `result.npz` (set another path
with `--out`). It contains:

- `psi`: the final scalar field ψ, as node values on a 0.1 mm grid over the
  design domain.
- `rho`: the projected density ρ on the same grid.
- `singularities`: x, y and local failure index γˢ of each active singularity.

## 📚 Reference

- [1] T. Liu, A. Lyu, Y. Chen, Y. Jiang, M. J. Petty, and C. C. L. Wang. **Co-Optimization of Structure and Manufacturable Semi-Continuous Layers for Laminated Composites.** *ACM Transactions on Graphics*, **45**(4), Article 146, 16 pages, July 2026. [DOI: 10.1145/3811393](https://doi.org/10.1145/3811393).

- [2] T. Zhang, T. Liu, N. Dutta, Y. Chen, R. Su, Z. Zhang, W. Wang, and C. C. L. Wang. **Toolpath generation for high density spatial fiber printing guided by principal stresses.** *Composites Part B: Engineering*, **295**, Article 112154, April 2025. [DOI: 10.1016/j.compositesb.2025.112154](https://doi.org/10.1016/j.compositesb.2025.112154).

- [3] F. Knöppel, K. Crane, U. Pinkall, and P. Schröder. **Stripe Patterns on Surfaces.** *ACM Transactions on Graphics*, **34**(4), Article 39, 11 pages, July 2015. [DOI: 10.1145/2767000](https://doi.org/10.1145/2767000).

- [4] A. Chandrasekhar and K. Suresh. **TOuNN: Topology Optimization using Neural Networks.** *Structural and Multidisciplinary Optimization*, **63**(3):1135–1149, March 2021. [DOI: 10.1007/s00158-020-02748-4](https://doi.org/10.1007/s00158-020-02748-4).

## ⚖️ License

This code is provided for academic reference only. All rights reserved;
see [LICENSE](LICENSE) for details.
