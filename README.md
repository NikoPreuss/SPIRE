# SPIRE: Preference-Aware Linear Path Skyline Queries for Bicriteria Networks

Code for the experiments of the paper

> Niko Preuß, Christian Beth, Patrik Thomas Michalski, Yannick Wölker, Kyriakos Mouratidis,
> and Matthias Renz. 2027. SPIRE: Preference-Aware Linear Path Skyline Queries for Bicriteria
> Networks. *Proc. ACM Manag. Data* 5, 1 (SIGMOD), Article 60 (February 2027).
> https://doi.org/10.1145/3875412

It contains SPIRE, its variants SPIRE-E (preference-based embedding) and SPIRE-I
(a priori preference interval), and the baseline BLRSC on the multigraph with one
parallel edge per cost trade-off.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{preuss2027spire,
  author    = {Preu{\ss}, Niko and Beth, Christian and Michalski, Patrik Thomas and
               W{\"o}lker, Yannick and Mouratidis, Kyriakos and Renz, Matthias},
  title     = {{SPIRE}: Preference-Aware Linear Path Skyline Queries for Bicriteria Networks},
  journal   = {Proceedings of the ACM on Management of Data},
  volume    = {5},
  number    = {1},
  articleno = {60},
  month     = feb,
  year      = {2027},
  doi       = {10.1145/3875412}
}
```

## Layout

```
src/algorithms/        BLRSC (blrsc.py), SPIRE, SPIRE-E and SPIRE-I (spire.py), shared search loop (base.py)
src/data_structures/   graph, path labels, priority queues, reference-node embedding
src/objectives/        linear dominance and preference borders
src/domains/           ocean graph (H3 grid, vessel model) and DIMACS road networks
src/benchmarking/      experiment configuration, graph/query caches, result files, plotting
src/main_build_data.py           builds all graphs and query samples
src/main_benchmark.py            runs one algorithm on one graph, k and query sample
src/main_memory.py               memory of one query in a fresh process (memory table)
src/main_memory_probe.py         memory probes of one query (labels, heap, Python allocations)
src/profile_breakdown.py         per-phase runtime breakdown of SPIRE and SPIRE-E
jobscripts/            SLURM job scripts and their parameter generators
```

## Setup

```
pip install -r requirements.txt
```

Run all commands from the repository root.

**Road networks.** The six DIMACS USA road networks (NY, BAY, COL, FLA, NW, NE) of the
9th DIMACS Implementation Challenge are downloaded on the first build.

**Ocean.** The Atlantic graph needs `data/xdataset.nc`, a netCDF file with the
variables `uo`, `vo` (surface currents), `VHM0` (significant wave height),
`eastward_wind` and `northward_wind` on a regular latitude/longitude grid
(22°N–62°N, 86°W–12°E, 1/12°), taken from the Copernicus Marine Service products
GLOBAL_ANALYSISFORECAST_PHY_001_024, GLOBAL_ANALYSISFORECAST_WAV_001_027 and
WIND_GLO_PHY_L4_NRT_012_004. The first time step is used.

## Reproducing the results

1. Build graphs and queries (cached under `data/graphs` and `data/queries`):
   ```
   python src/main_build_data.py
   ```
2. Runtime experiments (BLRSC, SPIRE, SPIRE-E, SPIRE-I), as SLURM array jobs:
   ```
   python jobscripts/generate_params.py
   python jobscripts/generate_params_alpha_widths.py
   sbatch --cpus-per-task=4 --array=0-N jobscripts/array_job.sh jobscripts/params_spire_e.txt
   sbatch --cpus-per-task=1 --array=0-M jobscripts/array_job.sh jobscripts/params_1cpu.txt
   sbatch --cpus-per-task=1 --array=0-L jobscripts/array_job.sh jobscripts/params_alpha_widths.txt
   ```
   with N, M, L = number of lines of the params file minus one.
   A single run, e.g.:
   ```
   python -O src/main_benchmark.py --algorithm spire --domain dimacs --dimacs NY --k 5 --sampling 0
   ```
   Results are written to `data/benchmark_results/`.
3. Memory: `jobscripts/memory.sh`, after the runtime experiments (see the header for the steps).
4. Runtime breakdown: `jobscripts/profile_job.sh` (see the header for the steps).
5. Figures and tables (written to `data/plots/revision/`):
   ```
   python src/benchmarking/plotting/revision/plot_overview_by_k.py
   python src/benchmarking/plotting/revision/plot_labels_vs_runtime.py
   python src/benchmarking/plotting/revision/plot_runtime_vs_hops_matrix.py
   python src/benchmarking/plotting/revision/plot_runtime_breakdown_ratios.py
   python src/benchmarking/plotting/revision/plot_nodes_visited_hops.py
   python src/benchmarking/plotting/revision/plot_runtime_spire_i.py
   python src/benchmarking/plotting/revision/table_memory.py
   python src/benchmarking/plotting/revision/table_profile_breakdown.py
   ```

Parts of the code base were written with the help of an AI coding assistant.
