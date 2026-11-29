import numpy as np
import pytest
import sympy as sp

from gqis.opencl_backend import cuda_to_opencl


def _opencl_available():
    try:
        from gqis.opencl_backend import list_devices
        return bool(list_devices())
    except ImportError:
        return False


def _cuda_available():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


DUMMY = sp.Symbol("dummy", real=True)


def test_cuda_kernel_is_translated_to_opencl():
    cuda = '''#define N 3
extern "C" {
__device__ __forceinline__ void f(const float* __restrict__ Const_arr) { }
__global__ KERNEL_LAUNCH_BOUNDS void time_evolution_kernel(
    const float dt,
    const float* __restrict__ ParX_list,
    const float* __restrict__ Const_arr,
    int2* __restrict__ adaptive_steps,
    float2* __restrict__ results // comment
)
{
    const int idx_ParX = blockIdx.y * blockDim.y + threadIdx.y;
    const int idx_ParY = blockIdx.x * blockDim.x + threadIdx.x;
    results[0] = make_float2(powf(dt, 2), 0.0f);
}
}
'''
    source, names = cuda_to_opencl(cuda)
    assert names == ["dt", "ParX_list", "Const_arr", "adaptive_steps", "results"]
    assert "__kernel void time_evolution_kernel" in source
    assert "__global const float* __restrict__ ParX_list" in source
    assert "__global int2* __restrict__ adaptive_steps" in source
    assert "f(__global const float* __restrict__ Const_arr)" in source
    assert "get_global_id(1)" in source and "get_global_id(0)" in source
    assert 'extern "C"' not in source and "cl_khr_fp64" not in source


def test_unknown_backend_is_rejected():
    from gqis import mesolve_2D

    with pytest.raises(ValueError, match="backend must be"):
        mesolve_2D(sp.zeros(2), sp.Integer(0), [], sp.eye(2), [0.0, 1.0],
                   var_arrays={DUMMY: np.zeros(1)}, backend="vulkan")


def test_cuda_backend_has_no_cpu_device():
    from gqis import select_backend

    with pytest.raises(ValueError, match="CUDA has no CPU device"):
        select_backend("cuda", "CPU")


@pytest.mark.opencl
@pytest.mark.skipif(not _opencl_available(), reason="no OpenCL device or pyopencl")
def test_gpu_and_cpu_select_the_fastest_device_of_that_type():
    import pyopencl as cl

    from gqis.opencl_backend import estimated_throughput, list_devices, select_device

    devices = list_devices()
    for kind, flag in (("GPU", cl.device_type.GPU), ("cpu", cl.device_type.CPU)):
        typed = [d for d in devices if d.type & flag]
        if typed:
            assert select_device(kind) == max(typed, key=estimated_throughput)
        else:
            with pytest.raises(ValueError, match=f"No OpenCL {kind.upper()} found"):
                select_device(kind)


@pytest.mark.opencl
@pytest.mark.skipif(not _opencl_available(), reason="no OpenCL device or pyopencl")
def test_list_devices_and_backend_report(monkeypatch, capsys):
    import gqis
    from gqis import solver

    rows = gqis.list_devices()
    printed = capsys.readouterr().out
    assert any(row[0] == "opencl" for row in rows) and "OpenCL devices" in printed
    assert printed.count("default") == 1
    assert all(f"[{index}] {name} ({kind})" in printed for _, index, name, kind in rows)

    monkeypatch.setattr(solver, "_BACKEND_CACHE", {})
    gqis.select_backend("opencl", 0)
    assert capsys.readouterr().out.startswith("GQIS backend: OpenCL on ")
    monkeypatch.setattr(solver, "_BACKEND_CACHE", {})
    monkeypatch.setattr(gqis, "report_backend", False)
    gqis.select_backend("opencl", 0)
    assert capsys.readouterr().out == ""


@pytest.mark.opencl
@pytest.mark.skipif(not _opencl_available(), reason="no OpenCL device or pyopencl")
def test_calibration_report_and_switch(monkeypatch, capsys):
    import gqis
    from gqis import odesolve_2D
    import gqis.solver as core

    x, v, w = sp.symbols("x v w", real=True)

    def solve():
        return odesolve_2D([v, -w**2 * x], [x, v], [1.0, 0.0], np.linspace(0.0, 4 * np.pi, 33),
                           var_arrays={w: np.linspace(0.9, 1.1, 8)}, solver_frequency=1.0,
                           calibrate_timesteps=True, backend="opencl", device=0)

    monkeypatch.setattr(core, "_TIMESTEP_CALIBRATION_CACHE", {})
    solve()
    printed = capsys.readouterr().out
    assert "GQIS calibrate_timesteps:" in printed and "per period" in printed and "dt " in printed
    solve()  # the stored step is reused: no new report
    assert "calibrate_timesteps" not in capsys.readouterr().out
    monkeypatch.setattr(core, "_TIMESTEP_CALIBRATION_CACHE", {})
    monkeypatch.setattr(gqis, "report_calibration", False)
    solve()
    assert "calibrate_timesteps" not in capsys.readouterr().out


@pytest.mark.opencl
@pytest.mark.skipif(not _opencl_available(), reason="no OpenCL device or pyopencl")
@pytest.mark.parametrize("solver", ("rk4", "lserk4", "lserk4f", "dp5", "ab5", "anas5", "tsit5",
                                    "alshina6", "dop853", "tsit5a"))
def test_opencl_pi_rotation(solver):
    from gqis import mesolve_2D

    final_rho = mesolve_2D(sp.Matrix([[0, sp.Rational(1, 2)], [sp.Rational(1, 2), 0]]), sp.Integer(0), [],
                           sp.eye(2), np.linspace(0.0, np.pi, 101, dtype=np.float32),
                           var_arrays={DUMMY: np.array([0.0], dtype=np.float32)},
                           rho0=sp.Matrix([[1, 0], [0, 0]]), output_mode="final_rho", solver=solver,
                           backend="opencl")
    assert abs(float(final_rho[0, 0, 0])) < 2.0e-5


def _driven_two_level(**options):
    from gqis import mesolve_2D

    delta, amp, gamma, t = sp.symbols("delta amp gamma t", real=True)
    drive = sp.Symbol("Drive", real=True)
    hamiltonian = sp.Matrix([[0, drive / 2], [drive / 2, delta]])
    collapse = [sp.sqrt(gamma) * sp.Matrix([[0, 1], [0, 0]])]
    return mesolve_2D(hamiltonian, {drive: amp * sp.cos(3 * t)}, collapse, sp.diag(0, 1),
                      np.linspace(0.0, 20.0, 2001), var_arrays={delta: np.linspace(-4, 4, 37),
                                                                 amp: np.linspace(0.1, 3, 21)},
                      const_values={gamma: 0.05}, keep_symbolic_consts=[gamma], runtime_consts={gamma: 0.07},
                      warmup_time=0.2, t_in=0.3, **options)


@pytest.mark.opencl
@pytest.mark.skipif(not (_opencl_available() and _cuda_available()), reason="needs CUDA and OpenCL")
def test_opencl_matches_cuda_with_runtime_constants_and_trace():
    cuda = _driven_two_level(backend="cuda", return_time_trace=True, time_trace_every=50)
    opencl = _driven_two_level(backend="opencl", return_time_trace=True, time_trace_every=50)
    for a, b in zip(cuda, opencl):
        np.testing.assert_allclose(b, a, rtol=0, atol=2e-5)


@pytest.mark.opencl
@pytest.mark.skipif(not _opencl_available(), reason="no OpenCL device or pyopencl")
def test_opencl_split_launches_give_identical_results(monkeypatch):
    from gqis import mesolve_2D, opencl_backend

    rho0_values = np.random.default_rng(1).uniform(0, 0.3, (20, 5, 3))

    def run():
        return mesolve_2D(sp.Matrix([[0, 1], [1, sp.Symbol("x", real=True)]]), sp.Integer(0), [], sp.diag(0, 1),
                          np.linspace(0.0, 2.0, 41), var_arrays={sp.Symbol("x", real=True): np.linspace(-1, 1, 20),
                                                                 DUMMY: np.zeros(5)},
                          rho0_values=rho0_values, solver="tsit5a", adaptive_options={"count_steps": True},
                          return_time_trace=True, return_timing_info=True, backend="opencl")

    single = run()
    monkeypatch.setattr(opencl_backend.OpenCLKernel, "rows_per_launch", lambda self, *args: 8)
    split = run()
    for a, b in zip(single[:3], split[:3]):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(single[3]["adaptive_steps"]["accepted"], split[3]["adaptive_steps"]["accepted"])
    assert single[3]["backend"] == "opencl"


@pytest.mark.opencl
@pytest.mark.skipif(not _opencl_available(), reason="no OpenCL device or pyopencl")
def test_opencl_odesolve_with_integer_powers_matches_analytic_solution():
    from gqis import odesolve_2D

    y, k = sp.symbols("y k", real=True)
    tlist = np.linspace(0.0, 2.0, 401)
    final = odesolve_2D([-k * y**3], [y], [1], tlist, var_arrays={k: np.array([0.5, 1.0, 2.0])},
                        backend="opencl")
    expected = 1 / np.sqrt(1 + 2 * np.array([0.5, 1.0, 2.0]) * 2.0)
    np.testing.assert_allclose(final[:, 0, 0], expected, rtol=1e-5)


@pytest.mark.opencl
@pytest.mark.skipif(not _opencl_available(), reason="no OpenCL device or pyopencl")
def test_opencl_device_output_continues_on_the_device(monkeypatch):
    import pyopencl.array as cl_array
    from gqis import odesolve_2D, opencl_backend

    y, k = sp.symbols("y k", real=True)
    rates = np.array([0.5, 1.0, 2.0])

    def run(y0_values):
        return odesolve_2D([-k * y], [y], None, np.linspace(0.0, 1.0, 101), var_arrays={k: rates},
                           y0_values=y0_values, backend="opencl", return_device=True)

    half = run(np.ones((3, 1)))
    assert isinstance(half, cl_array.Array)
    full = run(half)  # device input: no host copy
    np.testing.assert_allclose(full.get()[:, 0, 0], np.exp(-2 * rates), rtol=1e-5)
    monkeypatch.setattr(opencl_backend.OpenCLKernel, "rows_per_launch", lambda self, *args: 1)
    split = run(half)  # device arrays split over row blocks
    np.testing.assert_array_equal(split.get(), full.get())
