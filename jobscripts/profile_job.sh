#!/bin/bash
# Per-phase runtime breakdown of SPIRE and SPIRE-E (src/profile_breakdown.py).
# Each array task runs one line of a params file; five queries of the middle
# hop bucket per scenario (Atlantic and NY, k = 2 and k = 20). Each query runs
# twice: once uninstrumented for the query time, once with phase timers.
# Same resources as the benchmark: SPIRE-E 4 CPUs, SPIRE 1 CPU.
#
#   sbatch --cpus-per-task=4 --array=0-3 jobscripts/profile_job.sh jobscripts/params_profile_spire_e.txt
#   sbatch --cpus-per-task=1 --array=0-3 jobscripts/profile_job.sh jobscripts/params_profile_1cpu.txt
#   python src/benchmarking/plotting/revision/table_profile_breakdown.py

#SBATCH --job-name=skyline_profile
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=12:00:00

export OMP_NUM_THREADS=1
# activate the Python environment (requirements.txt), e.g.:
conda activate spire

PARAMS_FILE="${1:?usage: sbatch ... jobscripts/profile_job.sh <params file>}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$PARAMS_FILE")
echo "Job $SLURM_ARRAY_TASK_ID: $LINE"
echo "$LINE" | xargs python -O src/profile_breakdown.py
