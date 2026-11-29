from argparse import Namespace
from itertools import combinations
import json
import sys

import numpy as np
import pytest
import sympy as sp

import Benchmark_01_two_level as benchmark_01
import Benchmark_02_four_level_Interferometry as benchmark_02
import Benchmark_03_accuracy_timestep_sweep as benchmark_03
from Benchmark_full_tools import (accuracy_divider_for_solver, base_solver, check_solver_names,
                                  collect_equipment_info, extrapolate_loglog, gqis_backend,
                                  load_accuracy_dividers, set_gqis_backend,
                                  should_extrapolate_next,
                                  sympy_to_julia_fp32,
                                  )

from gqis.cuda_solvers import available_solvers

EXPECTED_SOLVERS = {"gpu", "python_cpu", "python_ode_cpu", "qutip_cpu", "julia_gpu"} | {
    f"gqis_{name}" for name in available_solvers()}


def test_accuracy_divider_file_aliases_and_fallbacks(tmp_path):
    path = tmp_path / "dividers.json"
    path.write_text(json.dumps({
        "format": "gqis_accuracy_dividers_v1",
        "problem": "two_level",
        "solver_dividers": {"gqis_rk4": 8, "julia_gpu_fp32": 6},
    }), encoding="utf-8")
    dividers = load_accuracy_dividers(path, expected_problem="two_level")

    assert accuracy_divider_for_solver(dividers, "gpu") == 8
    assert accuracy_divider_for_solver(dividers, "julia_gpu") == 6
    assert accuracy_divider_for_solver(dividers, "qutip_cpu") == 10
    assert accuracy_divider_for_solver(dividers, "gqis_dp5") == 1


def test_backend_suffix_selects_backend_and_device(monkeypatch):
    monkeypatch.setenv("GQIS_BENCHMARK_BACKEND", "auto")  # restored after the test
    assert gqis_backend("gqis_rk4") == {"backend": "auto", "device": None}
    set_gqis_backend({"gqis_backend": "opencl:GPU"})
    assert gqis_backend("gqis_rk4") == {"backend": "opencl", "device": "GPU"}
    assert gqis_backend("gqis_rk4@cuda:1") == {"backend": "cuda", "device": 1}
    assert gqis_backend("gqis_rk4@opencl:gfx1036") == {"backend": "opencl", "device": "gfx1036"}
    assert base_solver("gqis_rk4@opencl:CPU") == "gqis_rk4"

    valid = {"gpu", "gqis_rk4", "qutip_cpu"}
    check_solver_names(("gqis_rk4", "gqis_rk4@opencl:CPU", "gpu@opencl", "qutip_cpu"), valid)
    for bad in ("qutip_cpu@opencl", "gqis_nope@opencl"):
        with pytest.raises(ValueError, match="Unknown solver"):
            check_solver_names((bad,), valid)
    dividers = {"gqis_rk4": 8.0}
    assert accuracy_divider_for_solver(dividers, "gqis_rk4@opencl") == 8.0  # suffix reuses the calibration


def test_two_level_diff_mode_accepts_every_solver_pair():
    assert set(benchmark_01.SOLVERS) == EXPECTED_SOLVERS
    for solver, solver_b in combinations(benchmark_01.SOLVERS, 2):
        args = Namespace(solver=solver, solver_b=solver_b)
        assert set(benchmark_01.selected_solvers("diff", args)) == {solver, solver_b}


def test_four_level_diff_mode_accepts_every_solver_pair():
    assert benchmark_02.SOLVER_NAMES == EXPECTED_SOLVERS
    for solver, solver_b in combinations(sorted(benchmark_02.SOLVER_NAMES), 2):
        assert benchmark_02.selected_solvers("diff", solver, solver_b) == {solver, solver_b}


def test_two_level_mode_shorthands():
    args = Namespace(mode="single", solver="gpu", mode_or_solver="qutip_cpu")
    assert benchmark_01.normalize_mode_and_solver(args) == ("single", "qutip_cpu")

    args.mode_or_solver = "full_benchmark"
    assert benchmark_01.normalize_mode_and_solver(args) == ("full_benchmark", "gpu")


def test_four_level_mode_shorthands():
    assert benchmark_02.normalize_mode_solver("qutip_cpu", "gpu") == ("single", "qutip_cpu", )
    assert benchmark_02.normalize_mode_solver("full_benchmark", "gpu") == (
        "full_benchmark", "gpu")


def test_benchmark_metadata_records_numerical_package_versions():
    metadata = collect_equipment_info()
    assert metadata["python"]
    assert metadata["gqis"] == "0.4.0"
    assert metadata["numpy"]
    assert metadata["sympy"]
    assert metadata["matplotlib"]


def test_benchmark_settings_use_solver_neutral_step_name():
    for module in (benchmark_01, benchmark_02):
        settings = module.user_settings()
        assert "solver_steps_per_period" in settings
        assert "rk4_steps_per_period" not in settings
        assert "solver_a" not in settings


def test_benchmark_settings_use_public_release_names():
    expected = {"Delta", "w/Delta", "eps_max/w", "A_max/w", "bench_min_side_size",
                "bench_max_side_size", "bench_solver_time_limit", "Output_filename"}
    obsolete = {"delta", "w_over_delta", "eps_max_factor", "A_max_factor", "full_min_side",
                "full_max_side", "full_time_limit", "full_extrapolation_points",
                "full_output_stem"}
    for module in (benchmark_01, benchmark_02):
        settings = module.user_settings()
        regime_settings = settings.get(settings.get("regime", ""), {})
        available = set(settings) | set(regime_settings)
        assert expected <= available
        assert obsolete.isdisjoint(available)


def test_benchmark_limit_cli_names(monkeypatch):
    cli = ["benchmark", "--bench-min-side-size", "32", "--bench-max-side-size", "1024",
           "--bench-solver-time-limit", "60", "--output-filename", "timing_result"]
    for module in (benchmark_01, benchmark_02):
        monkeypatch.setattr(sys, "argv", cli)
        args = module.parse_args()
        assert args.bench_min_side_size == 32
        assert args.bench_max_side_size == 1024
        assert args.bench_solver_time_limit == 60.0
        assert args.output_filename == "timing_result"


def test_four_level_normalized_ranges_preserve_original_regimes():
    settings = benchmark_02.user_settings()
    delta_abs = settings["wq1"] * settings["Delta"]
    for regime, expected_w, amplitude_factor in (("wd500", 0.5, 1.15),
                                                  ("wd1500", 1.5, 1.15 * 1.3)):
        values = settings[regime]
        w = values["w/Delta"] * delta_abs
        assert w == pytest.approx(expected_w)
        assert values["eps_max/w"] * w == pytest.approx(2.09916 * settings["wq1"])
        expected_A_max = 2.234042553191489 * amplitude_factor * settings["wq1"]
        assert values["A_max/w"] * w == pytest.approx(expected_A_max)


def test_legacy_solver_a_cli_alias_maps_to_solver(monkeypatch):
    for module in (benchmark_01, benchmark_02):
        monkeypatch.setattr(sys, "argv", [module.__name__, "--solver-a", "qutip_cpu"])
        args = module.parse_args()
        assert args.solver == "qutip_cpu"
        assert not hasattr(args, "solver_a")


def test_loglog_extrapolation_averages_last_three_measured_points():
    history = [(8, 1.0e6), (16, 10.0), (32, 40.0), (64, 60.0)]
    local_slopes = [np.log10(40.0 / 10.0) / np.log10(4.0),
                    np.log10(60.0 / 40.0) / np.log10(4.0)]
    expected = 60.0 * 4.0**np.mean(local_slopes)

    assert extrapolate_loglog(history, 128, slope_points=3) == pytest.approx(expected)


def test_loglog_extrapolation_defaults_to_last_two_measured_points():
    history = [(16, 10.0), (32, 30.0), (64, 120.0)]
    assert extrapolate_loglog(history, 128) == pytest.approx(480.0)


def test_loglog_extrapolation_fallbacks():
    assert np.isnan(extrapolate_loglog([], 32))
    assert extrapolate_loglog([(16, 2.0)], 32) == pytest.approx(8.0)


def test_predictive_stop_requires_stable_linear_scaling_near_time_limit():
    stable = [(128, 39.0), (256, 155.0)]
    assert should_extrapolate_next(stable, 300.0)
    assert not should_extrapolate_next(stable, 400.0)

    julia_outlier = [(1024, 55.7), (2048, 18.2)]
    assert not should_extrapolate_next(julia_outlier, 30.0)
    assert not should_extrapolate_next(stable[:1], 100.0)
    assert not should_extrapolate_next([(128, 10.0), (256, 35.0)], 60.0)
    assert should_extrapolate_next([(128, 10.0), (256, 100.0)], 150.0)


def test_julia_scalar_codegen_preserves_float32_and_removes_broadcast_operators():
    x = sp.Symbol("x")
    code = sympy_to_julia_fp32((x + sp.Float("0.5"))**2 + sp.Float("1e-5") * x)

    assert "0.5f0" in code
    assert "1.0f-5" in code
    assert not any(operator in code for operator in (".^", ".*", "./"))


def test_julia_rhs_uses_common_subexpressions():
    from julia_diffeqgpu import julia_model

    eps, A, t, drive = sp.symbols("eps A t Drive", real=True)
    H = (sp.sqrt(drive**2 + sp.Float("2.0")) * sp.Matrix([[1, 0], [0, -1]]) / 2
         + sp.Float("0.3") * sp.Matrix([[0, 1], [1, 0]]))
    code = julia_model(H, eps + A * sp.cos(sp.Float("0.5") * t), [sp.Float("0.1") * sp.Matrix([[0, 1], [0, 0]])],
                       sp.diag(1, 0), (eps, A)).rhs

    assert code.count("sqrt(") == 1  # shared by the equations through CSE
    assert code.count("cos(") == 1  # the drive is evaluated once per RHS call
    assert "0.5f0" in code
    assert not any(operator in code for operator in (".^", ".*", "./"))


def test_accuracy_julia_map_uses_common_observable_transform():
    from julia_diffeqgpu import julia_map_script, julia_model

    assert benchmark_03.observable_output(-0.25, "four_level") == pytest.approx(0.25)
    assert benchmark_03.observable_output(-0.25, "two_level") == pytest.approx(-0.25)
    settings = benchmark_03.user_settings()
    settings.update({"grid_side_dimension": 2, "simulation_periods": 1})
    for problem, value in (("four_level", "out[j, i] = abs(sol[idx][end]["),
                           ("two_level", "out[j, i] = sol[idx][end][")):
        settings["problem"] = problem
        cfg = benchmark_03._accuracy_config(settings, 8, reference=False)
        _, H, drive, col_ops, mean_op, const_values, sweep = benchmark_03.problem_definition(cfg)
        code = julia_map_script(julia_model(H, drive, col_ops, mean_op, sweep, const_values=const_values),
                                output_abs=problem == "four_level")
        assert value in code
