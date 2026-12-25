# Entropy-weighted flux projection with stage-wise pressure limiting for high-order simulation of shock–streamwise vortex interactions

## Solver

The solver advances the compressible Euler equations in double precision. The conserved variables are stored as density, x-momentum, y-momentum, total energy density and z-momentum.

| Method | Input name | Description |
| --- | --- | --- |
| S | scalar | Scalar limiting |
| P | proj | Entropy-weighted flux projection |
| G | guard | Projection with stage-wise pressure limiting |
| FV | fv | Finite-volume reference |

The projection is implemented in `src/five.h` and the pressure limiter in `src/guard.cu`. Case definitions and initial states are in `src/cases.py`. `experiments.csv` lists the method, resolution, output count and end-time factor for each shock interaction.

## Running a case

Use Python 3.11 with a CUDA 12 toolkit, NVRTC and a compatible NVIDIA GPU. Run the commands from the repository root.

~~~sh
python -m pip install -r requirements.txt
python src/run.py E1_guard_n48
python src/metrics.py results reports/E1 E1_guard_n48
~~~

The job name combines the case, method and resolution. Extended G1 runs use the suffix `_f91`. Each run writes snapshots and a time history under `results/`. Choose a fresh output directory with `--out` for repeated runs. Three-dimensional cases can require tens of gigabytes of disk space per run.

`src/smooth.py` and `src/trajectory.py` implement the periodic tests. `src/duct.py` handles changes in channel length. `src/benchmark.py` and `src/timing.py` measure step and trajectory costs.

## Selected data

The CSV files contain diagnostics from the study. Full flow fields and restart files are omitted.

| File in data/ | Contents |
| --- | --- |
| case_metrics.csv | Five error measures for six cases and the signed percentage changes between methods |
| field_errors.csv | Per-frame mean squared errors in vorticity and high-pass pressure |
| stations.csv | Flow angle, total pressure ratio and recovery errors at 488 station and frame pairs after arrival |
| five_methods.csv | Five-method comparison for A2 and B2 |
| ablation.csv | Projection variants for A2 and B2 |
| wall_peaks.csv | Nodal and reconstructed E1 wall-pressure peaks |
| pressure_bands.csv | B2 pressure errors by streamwise interval |
| total_pressure.csv | Total pressure error decomposition and recovery statistics |
| vortex_peaks.csv | F1 vortex peak locations and separation |
| duct_windows.csv | G1 station errors over selected time windows |
| wave.csv | Periodic compression wave errors and limiter counts |

Station positions are normalized by channel height. Flow angles are in degrees. Frame indices start at zero. Columns ending in `_pct` are percentages.
