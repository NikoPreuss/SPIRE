#!/bin/bash
# Memory measurement for the memory table. One array task runs one params line:
# several queries of one network, k and algorithm, separated by ";". Each query
# runs in its own process (src/main_memory.py), so its peak RSS is measured in
# isolation. Finished queries are skipped on resubmission.
#
#   python jobscripts/generate_params_memory.py            (prints one sbatch command per --mem)
#   sbatch --mem=<M>G --array=0-N jobscripts/memory.sh jobscripts/params_memory_<M>G.txt
#   python src/benchmarking/plotting/revision/table_memory.py
#
# Submit from the project root.

#SBATCH --job-name=memory
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-00:00:00

export OMP_NUM_THREADS=1
# activate the Python environment (requirements.txt), e.g.:
conda activate spire

PARAMS_FILE="${1:?usage: sbatch --mem=<M>G --array=... jobscripts/memory.sh <params file>}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$PARAMS_FILE")
echo "Job $SLURM_ARRAY_TASK_ID on $(hostname), commit $(git rev-parse --short HEAD)"

status=0
IFS=';' read -ra QUERIES <<< "$LINE"
for query in "${QUERIES[@]}"; do
    echo "$query" | xargs python -O src/main_memory.py --out-dir data/memory || status=1
done
exit $status
