#!/bin/bash
set -eo pipefail
stage=${1:-all}
cd "$(dirname "$0")/.."
module load OpenMPI/4.0.0
if [[ -f /opt/rh/devtoolset-9/enable ]]; then source /opt/rh/devtoolset-9/enable; fi
export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}
dest=received/v8_mpi_gpu
mkdir -p "$dest"/{raw,logs}
{
   date -u
   hostname
   lscpu
   mpirun --version
   python3 --version
   if [[ $stage != cpu ]]; then
      nvidia-smi
      echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
   fi
} > "$dest/logs/environment.$LSB_JOBID.txt"
sha256sum -c "$dest/$stage.sha256"
python3 -E manual/mpi_gpu.py "$stage"
