"""Public interface for the GPU Quantum Interferometry Solver (GQIS)."""

from importlib import import_module

__all__ = ["build_independent_rho", "build_reduced_lindblad_rhs", "mesolve_2D", "odesolve_2D",
           "compile_lindblad_rhs", "compile_ode_rhs", "CompiledRHS", "select_backend", "list_devices"]
_ODE_API_NAMES = {"odesolve_2D", "compile_ode_rhs"}

__version__ = "0.4.0"
report_backend = True  # print the backend and device used (once per backend/device setting)
report_calibration = True  # print the time step chosen by a successful calibrate_timesteps run


def __getattr__(name: str):
    """Load the solver only when a public solver function is requested."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # CuPy (CUDA) and pyopencl (OpenCL) are optional; the backend is checked at the first solve call.
    solver = import_module(".gqis_ode_api" if name in _ODE_API_NAMES else ".solver", __name__)
    value = getattr(solver, name)
    globals()[name] = value
    return value
