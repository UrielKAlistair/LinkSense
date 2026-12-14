#!/bin/bash
# Prepare PARAM Rudra once, on a login node: the Python environment and the
# ns-3 binary.
#
# INPUT   the ns-3.45 source tree copied to NS3_DIR, this repository on /scratch
#
# PROCESS
#   1. Create the conda environment the jobs activate, with the packages the
#      v2 results were made with.
#   2. Build the simulator in ns-3's scratch directory with GCC 14.
#
# Run, from the repository root:
#   scripts/cluster/setup.sh
set -euo pipefail

module load miniconda
conda create -y --name wifi-v2 python=3.14
source scripts/cluster/environment.sh
pip install -r requirements.txt

module load spack
. /home/apps/spack/share/spack/setup-env.sh
spack load gcc@14.2.0
ln -sf "$PWD/sim/my-wifi-test.cc" "$NS3_DIR/scratch/my-wifi-2g4.cc"
(cd "$NS3_DIR" && ./ns3 configure --build-profile=release && ./ns3 build scratch_my-wifi-2g4)
mkdir -p "/scratch/$USER/logs"
