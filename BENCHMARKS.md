# Benchmark Validation And Performance

The accompanying benchmarks document GQIS solver accuracy and performance, including comparisons
with QuTiP, SciPy, Python RK4, Julia DiffEqGPU and dynamiqs. To apply GQIS to your own model, use the
[solver APIs](GQIS_API.md); the [working examples](README.md#examples) demonstrate those calls.

Use Benchmark 01/02 to compare solver results and measure how the time scales with the size of the parameter grid.
Use Benchmark 03 to choose a solver and time resolution that keep the RMS (root-mean-square)
and maximum errors within set limits against a numerical reference.
Use Benchmark 04 to see how the calculation time grows with the Hilbert-space dimension, compared with
dynamiqs and Julia DiffEqGPU. The bundled problems are Lindblad systems.
[CUDA and OpenCL](#cuda-and-opencl) compares the two GQIS backends on the same GPU and lists OpenCL
times on other devices.

## Benchmark 01 And 02: Comparison And Scaling

Both scripts have the same workflow and options; only the physical model differs:

| Script in `Benchmarks/` | Physical model |
| --- | --- |
| `Benchmark_01_two_level.py` | Driven two-level interferometry |
| `Benchmark_02_four_level_Interferometry.py` | Coupled qubit-resonator interferometry |

Edit `user_settings()` near the bottom of either script to choose the model parameters, grid,
solver, duration and output filename. Command-line arguments override those settings.
Run from the repository root, for example:

```bash
python Benchmarks/Benchmark_01_two_level.py --mode single --solver gqis_tsit5
python Benchmarks/Benchmark_02_four_level_Interferometry.py --mode diff --solver gqis_dop853 --solver-b qutip_cpu
```

| Mode | Result |
| --- | --- |
| `single` | One solver's interferogram and timing |
| `diff` | Two interferograms, timings, MSE, RMS and maximum absolute difference |
| `all` | Run all listed backends, including every GQIS method (`gpu` repeats RK4) |
| `full_benchmark` | Timings over square grids whose sides are powers of two, saved as CSV and PNG |

All four modes accept these solver names:

| Name | Implementation |
| --- | --- |
| `gqis_rk4`, `gqis_lserk4`, `gqis_lserk4f`, `gqis_dp5`, `gqis_tsit5`, `gqis_anas5`, `gqis_ab5`, `gqis_alshina6`, `gqis_dop853` | GQIS fixed-step methods; `gpu` is an RK4 default alias |
| `python_cpu` | Python fixed-step RK4 reference on CPU |
| `python_ode_cpu` | Adaptive SciPy `solve_ivp`, RK45, on CPU |
| `qutip_cpu` | Adaptive QuTiP `mesolve` on CPU |
| `julia_gpu` | Julia DifferentialEquations/DiffEqGPU on the reduced physical ODE system |

See [method choices and costs](GQIS_API.md#available-solvers) for the GQIS methods.
Anas5 uses the model's drive angular frequency as its fitted frequency.

GQIS solvers run on the `gqis_backend` setting (default `"auto"`). A suffix `@backend[:device]` runs one solver
on another backend or device, so one run can compare them: `gqis_rk4@opencl`, `gqis_rk4@opencl:GPU`,
`gqis_rk4@opencl:CPU`, `gqis_rk4@cuda:1`. The device is `GPU`, `CPU`, an index or part of a name, as listed by
`gqis.list_devices()`. For example, `--mode diff --solver gqis_rk4 --solver-b gqis_rk4@opencl` gives the RMS and
maximum difference between CUDA and OpenCL. The suffix works in Benchmarks 01-04. In Benchmarks 01/02 a
suffixed solver uses the Benchmark 03 calibration of the solver without suffix; Benchmark 04 calibrates it
separately.

For the scaling benchmark, select several backends with `--full-solvers`:

```bash
python Benchmarks/Benchmark_01_two_level.py full_benchmark --full-solvers gqis_rk4,gqis_tsit5,gqis_dop853,qutip_cpu
```

The scripts' configured `accuracy_dividers_file` loads a matching Benchmark 03 calibration.
Set that setting to `None` to use the manually configured time grids. A calibrated scaling run uses the
calibration's model, duration, adaptive settings and solver-specific step counts; only the size of the parameter grid changes.
See [calibration files](#calibration-files-and-compatibility) for overrides and older files.

Benchmark 01/02 print each solver's total steps and steps per driving period. For QuTiP and SciPy,
these counts describe requested output intervals; internal integration is adaptive. QuTiP also shows
a progress bar (`--no-progress` hides it).

Scaling CSVs record hardware, software, numerical settings and whether each timing is measured or extrapolated in
`Benchmarks/results/`. A timing is extrapolated after a solver reaches or is predicted to exceed
`bench_solver_time_limit`. CPU and Julia measurements run in separate
processes that can be stopped at the time limit. GQIS runs in the main process after a warmup call; its time limit is checked after a solve completes.
Use `--help` for all CLI options and [timing details](#timing-boundaries-and-preparation) when interpreting performance.

### Two-Level Time Scaling

![Two-level full benchmark](./Benchmarks/results/Benchmark_01_full_benchmark_plot.png)

Benchmark 01 shows calculation time for driven two-level interferograms as the number of parameter
sets increases. GQIS approaches linear scaling on large grids, reaching 1.07 billion simulations
in about **1 min 38 s** with RK4. Circles mark measurements; squares and dashed extensions mark
extrapolated timings. The largest measured QuTiP point is `2048 x 2048`, at about **12 h 9 min**.
That measurement comes from Benchmark 03 and is stored as a measured point in the Benchmark 01 CSV.

[Timing data (CSV)](./Benchmarks/results/Benchmark_01_full_benchmark.csv) | [Figure file (PNG)](./Benchmarks/results/Benchmark_01_full_benchmark_plot.png)

### Four-Level Time Scaling

![Four-level full benchmark](./Benchmarks/results/Benchmark_02_full_benchmark_plot.png)

Benchmark 02 shows the same scaling comparison for the coupled qubit-resonator model. The larger
state makes each simulation more expensive; GQIS RK4 completes the largest grid of 1.07 billion
parameter sets in about **5 min 4 s**. Circles mark measurements; squares and dashed extensions
mark extrapolated timings. The largest measured QuTiP grid is `256 x 256`, taking about
**27 min 30 s**, versus **0.023219 s** for GQIS(RK4): a speedup of about **71,100 times**.

[Timing data (CSV)](./Benchmarks/results/Benchmark_02_full_benchmark.csv) | [Figure file (PNG)](./Benchmarks/results/Benchmark_02_full_benchmark_plot.png)

### Reference Results

Reference desktop system:

- CPU: 11th Gen Intel Core i9-11900K at 3.50 gigahertz (GHz)
- GPU: NVIDIA GeForce RTX 3080 with 10 gigabytes (GB) VRAM
- precision: 32-bit floating point (FP32) for the GQIS scaling runs

For the largest `32768 x 32768` grids, with 1.07 billion independent simulations, the QuTiP estimates are
**126.20 days** for the two-level model and **248.67 days** for the four-level model; these CPU values are
extrapolated, not measured runs.

| Model | Grid | QuTiP CPU time | GQIS(RK4) calculation time | Measured speedup |
| --- | --- | --- | --- | --- |
| Two-level | `2048 x 2048` | 12 h 9 min | 0.36223 s | approximately 120,800 times |
| Four-level | `256 x 256` | about 27 min 30 s | 0.023219 s | approximately 71,100 times |

Displayed times are rounded to at most five significant digits; long durations use hours and
minutes. Speedups are calculated from the unrounded recorded times. Each ratio compares measured
QuTiP and GQIS times for the same size of the parameter grid, excluding GQIS preparation.

For the four grid sizes from `4096 x 4096` through `32768 x 32768`, arithmetic means of the
point-by-point timing ratios are approximately **118,110× over QuTiP and 17.9× over Julia** for the two-level
model, and **88,040× over QuTiP and 60.6× over Julia** for the four-level model.
These ratios use the calculation times in the [Benchmark 01](Benchmarks/results/Benchmark_01_full_benchmark.csv)
and [Benchmark 02](Benchmarks/results/Benchmark_02_full_benchmark.csv) CSV files for GQIS(RK4) and Julia's
`julia_gpu_fp32_fopt` variant, versus QuTiP's CPU run times; preparation is not added to the GPU calculation times.
Julia reconstructs FP32 time from the integer step index in this comparison (experimental).
QuTiP timings in this range, and Julia timings beyond its measured range, are extrapolated as marked in the CSV.

The calibrated time grids differ by solver. Over the 40 driving periods of one simulation, the two-level CSV
records 10,240 RK4 steps (256 per period), 1,720 DOP853 steps, 4,080 Julia steps and 1,280 QuTiP output intervals
(32 per period). The four-level CSV records 5,840 RK4 steps, 1,720 DOP853 steps, 5,840 Julia steps and 1,280
QuTiP output intervals.

## Benchmark 03: Accuracy And Convergence

Benchmark 03 varies time resolution and compares the resulting observable map with a reference.
Choose `problem`, `target_solvers`, `reference_solver`, reference resolution, and the limits
on the RMS and maximum errors in `user_settings()` or a JSON settings file. Increase reference accuracy until the reference
is sufficiently converged for the limits you want to test.
The calibration files saved here serve the benchmark scaling runs. To choose the time step automatically in
your own calculations, use the solver option [`calibrate_timesteps`](GQIS_API.md#automatic-time-step-calibration),
which applies the same limits on the RMS and maximum errors by refining the time grid until the result converges.

```bash
python Benchmarks/Benchmark_03_accuracy_timestep_sweep.py --settings Benchmarks/presets/Benchmark_03_two_level_64.json
```

Use `comparison_output="mean"` for a time-averaged interferogram or `"final"` for the final observable.
The sweep records errors and times, highlights the **coarsest tested grid passing both limits**, and can
save that selection for Benchmark 01/02 with `save_optimal_dividers=True`.
The coarsest accepted grid is not necessarily the fastest measured point when timings fluctuate.

Time resolution is shown as **steps per driving period**. For fixed-step solvers these are the integration
steps. Adaptive solvers (SciPy, QuTiP, `gqis_tsit5a`) choose their steps from their tolerances, so for them the
axis gives only the output points per period. SciPy and QuTiP average over these points, so their mean still
depends on them; `gqis_tsit5a` does not, so its curve is flat. To test an adaptive solver, refine its
tolerances.

For more Benchmark 03 options, see [presets and saved runs](#reproducing-accuracy-figures),
[calibration files](#calibration-files-and-compatibility), and [time-grid details](#time-grids-and-legacy-option-names).

The saved figures below show observable error and calculation time as time resolution changes;
the calculation times were measured in these accuracy runs. The figures and times were measured before version
0.4.0, with the mean over the step endpoints (now `mean_interpolation="piecewise_constant"`).

### Small Two-Level Grid Accuracy Scaling With Independent QuTiP Reference

![Benchmark 03: two-level convergence against QuTiP](Benchmarks/results/Benchmark_03_two_level_accuracy_timestep_sweep_GQIS_vs_QuTiP_plot.png)

The `64 x 64` sweep compares GQIS with a QuTiP reference using 2048 output intervals per period.
At fine resolution, the recorded GQIS methods agree with QuTiP to roughly `3-4e-6` RMS in the observable.

[Results (CSV)](Benchmarks/results/Benchmark_03_two_level_accuracy_timestep_sweep_GQIS_vs_QuTiP.csv)

### Dense Two-Level Grid Accuracy Scaling

![Benchmark 03: dense two-level convergence](<Benchmarks/results/Benchmark_03_two_level_accuracy_timestep_dense grid_sweep.png>)

The `2048 x 2048` sweep uses GQIS RK4 at 4096 steps per period as the reference,
with limits of `1e-3` on the RMS error and `1e-2` on the maximum error. Among the coarsest accepted GQIS points,
DOP853 has the shortest recorded time: **0.33592 s** at **43 steps per period**.
The measured QuTiP point takes about **12 h 9 min** and satisfies both limits.

[Results (CSV)](<Benchmarks/results/Benchmark_03_two_level_accuracy_timestep_dense grid_sweep.csv>)

### Dense Four-Level Grid Accuracy Scaling

![Benchmark 03: dense four-level convergence](<Benchmarks/results/Benchmark_03_four_level_accuracy_timestep_dense grid_sweep.png>)

The `2048 x 2048` sweep uses the same reference resolution and error limits as the dense two-level sweep.
Here RK4 has the shortest recorded GQIS time among the coarsest accepted points:
**0.98360 s** at **146 steps per period**. DOP853 needs only **43 steps per period** but takes
**1.5141 s**, showing that solvers of very different order, fourth for RK4 and eighth for DOP853, can take similar
time when calibrated to the same accuracy limits.

[Results (CSV)](<Benchmarks/results/Benchmark_03_four_level_accuracy_timestep_dense grid_sweep.csv>)

The errors on the dense grids measure agreement with a finer GQIS reference; the QuTiP result on the small grid
provides the independent solver comparison. Each figure shows the methods recorded in its saved run.

## Benchmark 04: Hilbert-Space Scaling

Benchmark 04 measures how the calculation and total times grow with the Hilbert-space dimension on a
fixed `1024 x 1024` parameter grid (40 drive periods, FP32). GQIS solvers are compared with two other
GPU libraries, dynamiqs and Julia DiffEqGPU, for two model families:

| System | Size parameter | Hilbert-space dimension |
| --- | --- | --- |
| `qubit_resonator` | Resonator Fock states `Nph`; `Nph=2` is the Benchmark 02 model | `2*Nph` |
| `multi_qubit` | Number `n` of Benchmark 01 qubits with nearest-neighbor ZZ coupling; one qubit is driven | `2**n` |

**Measured times.** The calculation time (solid curves) is the GPU time of one solve over the full grid. The
total time (dotted curves) is the time of a first call: model construction, symbolic ODE generation,
kernel compilation and that solve. Repeated calls with the same model cost only the calculation time.
The saved results were measured before version 0.4.0, when the `mean` of fixed-step solvers averaged over the
step endpoints and `tsit5a` ended a step at every `tlist` output time.

**Accuracy.** Each solver is calibrated so that the resulting observable map has an RMS error below
`1e-3` and a maximum error below `1e-2`, refining the time grid until the result converges, as in
[`calibrate_timesteps`](GQIS_API.md#automatic-time-step-calibration). The limits apply to the final
time-averaged map, not to each step. Solvers with adaptive step size (GQIS(TSIT5A), dynamiqs) use the same calibration procedure
but adjust `atol` and `rtol` instead of steps per period, giving per-step tolerances of about
`rtol = atol = 1.8e-4` (qubit-resonator) and `3.2e-5` (coupled qubits). Calibration is not included
in the measured times.

**Running.** Results are saved after every point, and a later run calculates only the missing points:

```bash
python Benchmarks/Benchmark_04_hilbert_space_scaling.py
python Benchmarks/Benchmark_04_hilbert_space_scaling.py --systems qubit_resonator --solvers gqis_lserk4f gqis_tsit5
python Benchmarks/Benchmark_04_plot_from_csv.py
```

With the default limit of 900 s of calculation time per point, a full run over all sizes and solvers
can take many hours. The dynamiqs measurement is a separate script,
`Benchmarks/Benchmark_04_hilbert_space_scaling_dynamiqs.py`, with the same models, grid, precision
and accuracy limits. JAX with CUDA does not run on native Windows, so run it in WSL or Linux; the
plot script adds its CSV to the same panels.

```bash
# in WSL, from Benchmarks/
python Benchmark_04_hilbert_space_scaling_dynamiqs.py
```

Time limits, recalculation of selected points and calibration settings are described in
[Benchmark 04 run options](#benchmark-04-run-options).

### Hilbert-Space Time Scaling

![Hilbert-space scaling](./Benchmarks/results/Benchmark_04_hilbert_space_scaling_calibrated_plot.png)

The saved run covers the qubit-resonator model (`Nph` 2-10, dimension 4-20) and coupled qubits
(1-5 qubits, dimension 2-32). GQIS is compared with each library through the same integrator:
GQIS(TSIT5A) with dynamiqs (Tsit5 with adaptive step size), and GQIS(TSIT5) with DiffEqGPU (Tsit5 with
fixed step size on the GQIS equations). The times of other GQIS solvers are given where they are shorter;
all times below are calculation times unless stated otherwise.

**Small systems.** While a solver's state vectors fit in GPU registers, GQIS calculations are tens to
hundreds of times faster. For one qubit, GQIS(TSIT5) takes **0.084 s** against **42 s** for dynamiqs and
**3.0 s** for DiffEqGPU; for 3 qubits, GQIS(LSERK4F) takes **2.0 s** against **271 s** and **98 s**.
The total times of the first call include preparation and differ less: **9.3 s** against **274 s** and
**121 s** for 3 qubits.

**Register spilling.** The jumps in the GQIS curves appear when a solver's state vectors no longer fit
in GPU registers and spill to slower memory: earlier for TSIT5 (`Nph = 4`, 3 qubits), later for the
low-storage LSERK4 and LSERK4F (`Nph = 6`, 4 qubits). LSERK4F stores one such vector fewer and is up to
**2.2 times** faster than LSERK4 where spilling begins (`Nph = 7`). Once most of the state is
spilled, the two become close again: 1.3 times at `Nph = 10` and 1.1 times at 5 qubits.

**Large systems.** After spilling, the GQIS advantage decreases but remains. With the same integrator,
GQIS(TSIT5) is about 2 times faster than DiffEqGPU (`Nph = 6` to `8`, 4 qubits). At 5 qubits GQIS(TSIT5A)
takes **881 s** against **2326 s** for dynamiqs, while GQIS(LSERK4F) with fixed step size takes 2291 s. At `Nph = 6` GQIS(LSERK4F) takes **34.7 s** against **624 s** for dynamiqs and **508 s** for
DiffEqGPU. At `Nph = 10` GQIS(TSIT5A) takes **251 s** against **1370 s** for dynamiqs. DiffEqGPU did not complete `Nph = 9` and 5 qubits, possibly because it ran
out of GPU memory.

[Timing data (CSV)](./Benchmarks/results/Benchmark_04_hilbert_space_scaling_calibrated.csv) | [dynamiqs data (CSV)](./Benchmarks/results/Benchmark_04_hilbert_space_scaling_dynamiqs_calibrated.csv) | [Figure file (PNG)](./Benchmarks/results/Benchmark_04_hilbert_space_scaling_calibrated_plot.png)

## CUDA And OpenCL

GQIS runs the same generated kernel through CUDA or, translated to OpenCL C, through OpenCL; see
[backend](GQIS_API.md#backend-cuda-or-opencl). Both were timed on one NVIDIA GeForce RTX 5070 Ti (16 GB) in
FP32, with the Benchmark 01-04 models; the benchmarks repeat these comparisons with the backend suffix, e.g.
`--full-solvers gqis_rk4,gqis_rk4@opencl` for times and `--mode diff --solver gqis_rk4 --solver-b gqis_rk4@opencl`
for differences. The times are calculation times of the kernel, without preparation. The RMS and maximum differences are
taken over all grid points of |OpenCL result - CUDA result| and divided by the largest absolute value of the CUDA
map.

**Same GPU.** With RK4 the OpenCL/CUDA time ratio stays close to 1:

| Sweep | Solver | OpenCL/CUDA time | RMS difference | Max. difference |
| --- | --- | --- | --- | --- |
| Benchmark 01 model, grids `16 x 16` to `32768 x 32768`, 10,240 steps | RK4 | 0.91-1.11 | 0 | 0 (identical) |
| Benchmark 02 model, grids `16 x 16` to `16384 x 16384`, 5,840 steps | RK4 | 0.80-0.98 | 6e-7 to 7e-7 | 2e-6 to 7e-6 |
| Benchmark 04 models, dimension 2-16, `1024 x 1024`, 5,120 steps | RK4 | 0.93-1.15 | 3e-7 to 4e-6 | up to 5e-5 |
| Same, dimension 2-18 | LSERK4F | 0.92-1.46 | 3e-7 to 6e-6 | 2e-6 to 6e-5 |
| Same, dimension 2-10 | TSIT5 | 0.24-1.12 | 1e-6 to 3e-6 | up to 3e-4 |
| Same, dimension 2-8 (differences: `Nph = 3`, `256 x 256`) | TSIT5A | 0.48-1.05 | 9e-6 | 9e-4 |

With RK4 on grids from `1024 x 1024` up, the two backends differ in time by less than 10%. Larger time
differences, in both directions, appear with LSERK4F after the solver state spills from registers (OpenCL up to
1.46 times slower, dimension 12 and above) and with TSIT5 and TSIT5A (OpenCL up to 4 times faster); their
cause was not analyzed further.

**Repeatability.** Repeated calls with the same settings give bitwise identical maps on each backend (tested 3
times each with RK4, TSIT5, TSIT5A and DOP853; Benchmark 04 qubit-resonator model, `Nph = 3`, `256 x 256`, 5,120
steps). The difference between the backends therefore comes from compilation: both use FP32 with the same
rounding, but the compilers fuse multiplications and additions differently, and their math functions (`sin`,
`exp`, ...), division and square root can differ in the last bit. On that sweep, the RMS / maximum differences
are 6e-7 / 5e-6 with RK4, 2e-6 / 3e-5 with DOP853, 3e-6 / 2e-4 with TSIT5 and 9e-6 / 9e-4 with TSIT5A: TSIT5
and TSIT5A amplify these last-bit differences at a few points of the map, while the RMS difference stays small.

**Accuracy.** Both backends are equally accurate. In the Benchmark 03 four-level sweep (`2048 x 2048`, 32-2048
steps per period) against the same CUDA RK4 reference (4,096 steps per period), the RMS and maximum errors of
RK4, TSIT5 and TSIT5A agree within 1% between CUDA and OpenCL at every tested step count, and the same step
counts pass the limits. The OpenCL/CUDA time ratio there is 0.91-0.98 with RK4, 0.87 with TSIT5 and 0.50 with
TSIT5A.

**Other OpenCL devices.** The same `1024 x 1024` sweeps with RK4:

| Device | Benchmark 01 model (10,240 steps) | Benchmark 02 model (5,840 steps) |
| --- | --- | --- |
| NVIDIA GeForce RTX 5070 Ti, CUDA | 0.058 s | 0.150 s |
| NVIDIA GeForce RTX 5070 Ti, OpenCL | 0.055 s | 0.145 s |
| AMD Ryzen 9 9900X CPU (12 cores, Intel OpenCL runtime) | 0.79 s | 1.90 s |
| AMD Radeon iGPU (gfx1036) | 4.57 s | 10.45 s |

## Summary

Compare maps with Benchmark 01/02 `diff`; choose accurate time grids with Benchmark 03;
then use those grids in Benchmark 01/02 `full_benchmark`. Use Benchmark 04 to compare solvers as the
Hilbert space grows, with every solver calibrated to the same accuracy. Replot the saved CSV when only figure
formatting changes. Keep each result's settings with its CSV and figure so the calculation can be reproduced.

The following sections describe plotting, saved settings, calibration files and timing details.

## Plot Saved CSV Data

All plot helpers rebuild figures without running a solver. Edit their `user_settings()` and run:

```bash
python Benchmarks/Benchmark_01_02_plot_from_csv.py
python Benchmarks/Benchmark_03_plot_from_csv.py
python Benchmarks/Benchmark_04_plot_from_csv.py
```

On Windows, use [Plot_Benchmark_01.bat](Benchmarks/Plot_Benchmark_01.bat) for the two-level figure
or [Plot_Benchmark_02.bat](Benchmarks/Plot_Benchmark_02.bat) for the four-level figure.
Each launcher selects its matching CSV and saves `Benchmark_01_full_benchmark_plot.png` or
`Benchmark_02_full_benchmark_plot.png` beside the data. The launchers use stored measurements and
estimates unchanged, keeping the figures consistent with the speedup summaries from the CSV data.
Set `GQIS_PYTHON` to select a Python environment with NumPy and Matplotlib installed.

The equivalent command for Benchmark 01 is:

```bash
python Benchmarks/Benchmark_01_02_plot_from_csv.py --csv Benchmarks/results/Benchmark_01_full_benchmark.csv --stored-points
```

Use `--no-show` to save without opening a window, `--output` to choose another PNG path, or
`--solvers gqis_rk4 julia_gpu_fp32_fopt qutip_cpu` to select curves. The batch launchers also forward
these arguments. Figure style is set in the plot helper's `user_settings()`.

Common settings are `csv_file`, `include_solvers` (empty selects all), `show_results_table`,
`show_plot`, and `output_file`. With `output_file=None`, the figure is saved beside the CSV as
`<CSV stem>_plot.png`. Select solver identifiers as stored in the CSV.

**Benchmark 01/02 plotter:** draws calculation time versus simulation count. It also supports
`title`, `dpi`, `solver_labels`, `show_side_dimensions`, and `show_startup_times`.
See [adding measurements](#adding-measurements-to-a-scaling-plot) and
[preparation curves](#timing-boundaries-and-preparation) for optional changes.

**Benchmark 03 plotter:** draws accuracy and time versus steps per period. `table_times_only=True`
hides error rows; `show_best_summary_row=True` shows each solver's coarsest accepted steps per driving period and time.
The full table and work-precision point labels also use recorded steps per period.
`show_results_table=False` gives a compact figure. See [axis controls](#time-grids-and-legacy-option-names)
for alternative spacing and labels.

**Benchmark 04 plotter:** draws calculation and total time versus Hilbert-space dimension, one panel for each
model family. See [Benchmark 04 run options](#benchmark-04-run-options) for selecting curves and adding the
dynamiqs results.

## Reproducing Accuracy Figures

The [Benchmark 03 preset details](Benchmarks/presets/Benchmark03_presets_details.md) describe
small two-level, dense two-level and dense four-level configurations. Windows launchers such as
[Run_Benchmark_03_two_level_64.bat](Benchmarks/Run_Benchmark_03_two_level_64.bat) run a preset;
[Plot_Benchmark_03_two_level_64.bat](Benchmarks/Plot_Benchmark_03_two_level_64.bat) plots its saved CSV.
Matching launchers exist for both dense profiles.

Benchmark 03 writes `<output_stem>_settings.json` alongside its results. Reproduce a saved run with:

```bash
python Benchmarks/Benchmark_03_accuracy_timestep_sweep.py --settings Benchmarks/results/<name>_settings.json
```

A preset is a starting configuration. The saved run's settings describe the actual measurement.
`--save-settings-only <name>_settings.json` exports the currently selected settings without calculating;
use that export for an older result only if those settings still match the completed run.

Enable `save_reference_map` on the first run and `load_reference_map` on later runs to reuse the
reference. Keep the reference filename and the physical and numerical settings consistent. Dense QuTiP runs
can take more than 12 hours. GQIS saves after each solver sweep; Julia and QuTiP save after each point,
so completed portions can be plotted before the whole run finishes.

## Calibration Files And Compatibility

With `save_optimal_dividers=True`, `optimal_dividers_file=None` writes
`<output_stem>_optimal_dividers.json`. Despite the legacy filename, new files record each accepted
solver's actual steps per period, errors and time, plus complete Benchmark 03 settings.
Selections are refreshed after each solver finishes.

Load a matching file in Benchmark 01/02 using `accuracy_dividers_file`, or:

```bash
python Benchmarks/Benchmark_01_two_level.py full_benchmark --accuracy-dividers-file Benchmark_03_two_level_2048_optimal_dividers.json --full-solvers gqis_rk4,gqis_dop853,julia_gpu_fp32_fopt,qutip_cpu
```

Calibrated scaling supports Benchmark 03's Julia precision variants as well as the GQIS and CPU names.
The calibration's target list is used unless `accuracy_solvers` or `--full-solvers` overrides selection.
Saved steps per period are used directly, independent of Benchmark 01/02's base density.
Create a separate calibration for each model and accuracy target.

Relative calibration paths are searched in the working directory, `Benchmarks/results/`, beside the
script and in its parent directory. The model must match. `gpu` maps to `gqis_rk4`, and `julia_gpu`
maps to `julia_gpu_fp32`. Missing accepted entries use uncalibrated fallbacks: full base density for
GPU methods and one tenth of base density for CPU methods. The fallback is printed explicitly.

For older two-level calibration files without a settings snapshot, Benchmark 01 uses its configured
two-level profile with Benchmark 03 adaptive settings. For a four-level file without a snapshot,
or to select a specific manifest, supply `--accuracy-settings <matching-settings.json>`.
Existing files retain their recorded choices; regenerate calibration to apply today's selection rule.

## Time Grids And Legacy Option Names

Fixed-step GQIS and Python RK4 evolve through the requested final time. A uniform grid made with
`np.linspace(0, duration, n_steps + 1)` includes both endpoints and defines `n_steps` updates. Adaptive solvers also reach the final time, using their own internal steps.

`solver_steps_per_period` is Benchmark 01/02's base integration density. The existing CPU settings
`python_cpu_step_density_divider`, `python_ode_output_density_divider`, and
`qutip_output_density_divider` reduce that base density. For example, base density 2048 divided by
8 requests 256 intervals per period. Keeping the same requested grid is an optional diagnostic,
not a requirement for accuracy validation.

Benchmark 03's settings and CSV schema retain divider names for compatibility. Actual rounded
`target_steps_per_period` is the meaningful resolution; the plots use steps per period by default.
In Benchmark 03 and its plot helper, `time_grid_axis="divider"` restores the alternative axis.
`divider_axis_scale="equidistant"` spaces tested grids evenly, and `divider_axis_labels="all"`
labels every tested grid. These controls keep their legacy names and also apply to the axis of steps per period.

## Adding Measurements To A Scaling Plot

In `Benchmark_01_02_plot_from_csv.py`, use `additional_csv_files` to merge another run or
`additional_measured_points` to enter measured values. Later entries replace a point with the same
solver identifier and side dimension. Combine only matching model, duration, precision, solver,
adaptive settings and solver-specific time grids; the plotter does not verify all these conditions.

For example, after replacing the illustrative time with a measurement from your matching run:

```python
"additional_measured_points": (
    {"solver": "qutip_cpu", "side_dimension": 2048, "time_s": 123.4, "status": "measured"},
),
"save_merged_csv": True,
```

The source CSV is preserved; `save_merged_csv=True` writes `<CSV stem>_merged.csv`.
With `refresh_extrapolated_points=True`, estimates between measured neighbors are interpolated in
log-log space; estimates beyond the measured range use the last two preceding measurements.
Updated estimates remain marked as extrapolated.

## Benchmark 04 Run Options

Settings are in `user_settings()` of `Benchmarks/Benchmark_04_hilbert_space_scaling.py`; the
command-line arguments in brackets override them.

| Setting | Default | Meaning |
| --- | --- | --- |
| `systems`, `sizes`, `solvers` (`--systems`, `--solvers`) | both systems | Model families, their sizes and the solvers to measure. |
| `topology`, `drive` | `"chain"`, `"single"` | Coupled qubits: `"chain"` or `"square"` coupling mesh; drive on qubit 0 only or on `"all"` qubits. |
| `action` (`--action`) | `"continue"` | `"continue"` keeps saved points and calculates the missing ones and those in `recalculate`; `"recalculate"` calculates only the listed points; `"full"` starts a new table and keeps the previous one as `<name>_previous.csv`. |
| `recalculate` (`--recalculate`) | empty | Points to calculate again: `solver:size`, `*:size`, `solver:*`, `failed`, `timeout` or `all`. |
| `point_time_limit_s` (`--time-limit`) | `900` | Time limit for each solver at each size. |
| `time_limit_on` (`--time-limit-on`) | `"calc"` | The limit applies to the calculation time (`"calc"`) or to the total time (`"total"`). |
| `preparation_time_limit_s` (`--prep-time-limit`) | `1800` | Separate limit for model construction and symbolic ODE generation. |
| `time_limit_action` | `"abort"` | `"abort"` stops the point at the limit; `"finish"` lets it finish and marks it. |
| `calibrate_timesteps` (`--calibrate`) | on | Automatic time-step calibration, saved in a separate `_calibrated` CSV; `None` uses `solver_steps_per_period`. |
| `calibrate_smallest_size_only` | `True` | Calibrate each solver at its smallest size; larger sizes reuse that step count. |
| `recalibrate_on_step_error` | `True` | If a reused step count gives non-finite output, calibrate at that size and retry once. |

A point that fails or exceeds a limit stops the larger sizes of that solver. A later `"continue"` run
with a longer limit retries the timed-out points; failed points are recalculated only when listed in
`recalculate`. A CSV is reused only with the same parameter grid, time grid, calibration and physical
settings.

The figure is drawn at the end of the run. `Benchmarks/Benchmark_04_plot_from_csv.py` redraws it
without calculating; its `include_solvers` (`--solvers`) and `exclude_points` (`--exclude`) select
the curves and points shown, and `additional_csv_files` (`--add-csv`) adds the dynamiqs results.

## Timing Boundaries And Preparation

**Julia:** the calculation timer encloses `solve(...)` and the following `CUDA.synchronize()`.
The plotted calculation time therefore includes work inside the solve call, including any transfers
performed by that interface. Symbolic preparation, Julia startup, warmup, parameter setup and output
handling outside that interval contribute to preparation instead. The wrapper measures preparation
as the total time of the wrapper or subprocess minus the solve time; each point launches a fresh Julia process.
All benchmarks print the Julia RHS from the same ODE that GQIS compiles (`compile_lindblad_rhs`,
regenerated for each point) through [`Benchmarks/julia_diffeqgpu.py`](Benchmarks/julia_diffeqgpu.py),
and compile the Julia kernel on a small batch before the timed solve.

**GQIS:** scaling measurements are made after a warmup call, so compilation is not included. Benchmark 01 times its Python GPU wrapper;
Benchmark 02 records wrapper total and the `mesolve_2D` call separately. The calibrated path times
its GQIS wrapper. These measurements include CPU work and returned results, rather than only
the CUDA kernel. The API's `gpu_kernel_s` is a separate, narrower timer.

**CPU:** recorded times include the CPU solver workflow and its multiprocessing overhead.
QuTiP's plotted time is not a comparison of GPU kernels.

Scaling plots can add dotted curves of total time to the curves of calculation time with `show_startup_times=True`.
Julia uses recorded `prep_s`; missing values use the mean available preparation as an estimate.
New GQIS runs record the startup on a small grid, including a warmup solve. Adding that startup to each
measured calculation estimates first use; it is not a measured cold run on the full grid.
Older metadata that records only the RHS stage produces a `total time*` curve identified by a footnote.
No preparation curve is drawn when preparation data is absent.

`preparation_overrides_s={"julia_gpu_fp32_fopt": seconds}` accepts a value recovered from a matching
run. `solver_labels` changes displayed names without changing CSV identifiers; retain precision and
stepping variants in the accompanying description when abbreviating a Julia name.

## Precision

FP32 represents roughly seven significant decimal digits. Observable accuracy also depends on
step-size error, accumulated roundoff, drive evaluation, averaging and reference accuracy.
Refining the time grid helps until other errors dominate. Both `mesolve_2D` and `odesolve_2D` support `fp64=True`.

In the saved small two-level QuTiP comparison, GQIS at 2048 steps per period differs by roughly
`3-4e-6` RMS and `3.5e-5` maximum. In the dense four-level sweep, GQIS at 2048 steps per period
differs from the GQIS RK4 reference with 4096 steps per period by roughly `3-4e-7` RMS and `4-6e-6` maximum.
The latter is agreement with a GQIS reference, not an independent bound on the absolute error.
These are model-specific observations, not universal FP32 accuracy limits.

## Julia Comparison Variants

The benchmarks include four variants of the Julia solver, which differ in the arithmetic used for the time
and the state. The tested stock Julia `GPUTsit5` showed drift from accumulating time in FP32 in long driven calculations.
Repeated addition of `dt` affected drive phase; finer steps did not always improve agreement.
The experimental reconstruction of time from the integer step index reduced this effect in the saved tests.
Benchmark 03 and calibrated scaling retain all four:

| Benchmark name | Time and state arithmetic |
| --- | --- |
| `julia_gpu_fp32` | Stock FP32 time and state; drift observed in the tested long runs |
| `julia_gpu_fp64` | FP64 time and state; slower on the reference GPU |
| `julia_gpu_fp32_opt` | Modified FP64 time accumulator with FP32 stages/state |
| `julia_gpu_fp32_fopt` | FP32 time reconstructed from the integer step index, with FP32 state |
