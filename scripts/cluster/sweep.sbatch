#!/bin/bash
# Simulate one sweep on one whole CPU node: the corpus, its extension, the
# reproduction pilot or the noise floor.
#
# INPUT   N_TOPOLOGIES and OUT_DIR, optionally REPLICATE (a file of topology
#         ids), and the ns-3 binary setup.sh built
# OUTPUT  one run directory per simulation in OUT_DIR
#
# Run, from the repository root on a login node:
#   sbatch -p debug -t 00:30:00 --export=ALL,N_TOPOLOGIES=10,OUT_DIR=data/pilot_param scripts/cluster/sweep.sbatch
#   sbatch --export=ALL,N_TOPOLOGIES=2400,OUT_DIR=data/runs_v2 scripts/cluster/sweep.sbatch
#   sbatch --export=ALL,N_TOPOLOGIES=2400,OUT_DIR=data/floor_v2,REPLICATE=splits/test_v2.txt scripts/cluster/sweep.sbatch
#SBATCH -J wifi-sweep
#SBATCH -A iitm
#SBATCH -p small
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH -t 04:00:00
#SBATCH -o /scratch/%u/logs/%x-%j.out
#SBATCH -e /scratch/%u/logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster/environment.sh

python scripts/simulate/run_sweep.py --binary "$NS3_BINARY" \
    --out-dir "$OUT_DIR" --n-topologies "$N_TOPOLOGIES" --workers "$SLURM_CPUS_PER_TASK" \
    ${REPLICATE:+--replicate "$REPLICATE"}
