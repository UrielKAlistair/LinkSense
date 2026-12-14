# Sourced by every job and by setup.sh: where things live on PARAM Rudra, and
# the Python environment.
export NS3_DIR=/scratch/$USER/ns-3.45
export NS3_BINARY=$NS3_DIR/build/scratch/ns3.45-my-wifi-2g4
export LD_LIBRARY_PATH=$NS3_DIR/build/lib64:$NS3_DIR/build/lib:${LD_LIBRARY_PATH:-}

module purge
module load miniconda
conda activate wifi-v2
