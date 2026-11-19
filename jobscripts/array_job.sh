#!/bin/bash
# SLURM array job for the benchmark: each array task runs one line of a
# params file (one algorithm, graph, k and sampling) through src/main_benchmark.py.
# Results are appended per query, so an interrupted task can be
# resubmitted; generate_params.py then lists only the missing combinations.
#
#   python src/main_build_data.py          (once, builds all graphs and queries)
#   python jobscripts/generate_params.py   (writes params_spire_e.txt and params_1cpu.txt)
#   sbatch --cpus-per-task=4 --array=0-N jobscripts/array_job.sh jobscripts/params_spire_e.txt
#   sbatch --cpus-per-task=1 --array=0-M jobscripts/array_job.sh jobscripts/params_1cpu.txt
#
# N, M = number of lines - 1. SPIRE-E builds its embedding with one worker per
# allocated CPU; all other algorithms are single-threaded.

#SBATCH --job-name=skyline_benchmark
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=5-00:00:00

export OMP_NUM_THREADS=1
# activate the Python environment (requirements.txt), e.g.:
conda activate spire

PARAMS_FILE="${1:?usage: sbatch ... jobscripts/array_job.sh <params file>}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$PARAMS_FILE")
echo "Job $SLURM_ARRAY_TASK_ID: $LINE"
echo "$LINE" | xargs python -O src/main_benchmark.py
