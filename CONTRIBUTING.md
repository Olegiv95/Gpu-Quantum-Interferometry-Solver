# Contributing to GQIS

We welcome contributions that improve the correctness, documentation, graphics processing unit (GPU) compatibility,
or performance of the GPU Quantum Interferometry Solver (GQIS). Small fixes and independent validation results are
valuable and remain visible in the Git history.

## Issues

Search existing issues first. Reports of bugs and numerical errors should include a
minimal reproducing model, relevant console output, the output of `gqis-check`,
model and grid settings, and CUDA/CuPy or pyopencl versions. When relevant, report
the selected solver and convergence after refining the time grid. The
[accuracy benchmark](BENCHMARKS.md#benchmark-03-accuracy-and-convergence) provides examples of these comparisons.
For general ODE problems, include the SymPy derivatives and initial conditions passed to `odesolve_2D`.

Do not share credentials or confidential data. Please open an issue before
implementing a substantial application programming interface (API) change or changing a numerical convention.

## Development

Fork the repository, create a branch from `develop`, and install an editable
development environment. For CUDA 12:

```bash
python -m pip install --upgrade pip
pip install -e ".[cuda12,examples,benchmarks,test,dev]"
```

Replace `cuda12` with the matching CUDA extra when needed, and install only one
CuPy binary distribution. For the OpenCL backend, replace `cuda12` with `opencl`.

Run:

```bash
python -m ruff check .
python -m pytest -m "not gpu"
```

On a system with CUDA or OpenCL, also run `python -m pytest` and
`gqis-check --installation-test`.

## Style

Following the [QuTiP contributor guide](https://qutip.readthedocs.io/en/stable/development/contributing.html),
prioritize readability and consistency with surrounding code. Follow Python Enhancement Proposal 8 (PEP 8) and
Ruff; 120 characters is an upper line-length limit, not a target. Preserve
public names unless a breaking change has been discussed. Conventional physics
notation is welcome when documented. Update `GQIS_API.md` when a public
interface changes.

## Numerical Changes and Pull Requests

Keep pull requests focused and explain their purpose, behavior changes, and
validation. Changes to equation generation, time grids, initial states, caching,
or the CUDA kernel benefit from focused regression checks and a numerical comparison.
Use [Benchmark 03](BENCHMARKS.md#benchmark-03-accuracy-and-convergence) for Lindblad accuracy sweeps;
for general ODEs, use an analytic solution or an appropriate numerical reference.
Report the method, step size and observable being compared. If GPU validation is unavailable,
state that so a maintainer can perform it.

For performance changes, report hardware, software versions, grid, precision,
solver steps, and whether timings are measured or extrapolated. Do not commit
caches, environments, or disposable outputs. Add a generated video only when
it is a small, intentional documentation asset. Update tracked benchmark comma-separated values (CSV) and Portable
Network Graphics (PNG) files only when the change intentionally affects them.

Contributions are made available under the project's MIT License. No contributor
license agreement is currently required.
