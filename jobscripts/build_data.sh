#!/bin/bash
# Builds all graphs and query samples (src/main_build_data.py) as a SLURM job.

#SBATCH --job-name=build_data
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60000
#SBATCH --time=12:00:00

export OMP_NUM_THREADS=1
# activate the Python environment (requirements.txt), e.g.:
conda activate spire

python -O src/main_build_data.py "$@"
