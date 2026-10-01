#!/bin/bash
# Tutorial: run qesWinds on the 4-building example.
# Submit from anywhere with:   sbatch run_buildings.sbatch
#SBATCH --job-name=qes-tutorial
#SBATCH --account=cs6230
#SBATCH --partition=granite-guest
#SBATCH --qos=granite-guest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/uufs/chpc.utah.edu/common/home/u1417379/QES-project/bench/tutorial/output/%x-%j.out

PROJ=/uufs/chpc.utah.edu/common/home/u1417379/QES-project
source $PROJ/QES-Public/CHPC/loadmodules_QES.sh > /dev/null 2>&1
module unload cuda

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK   # one OpenMP thread per core we asked for
cd $PROJ/bench/tutorial/output
for case in buildings buildings_params; do
  echo "===== $case ====="
  $PROJ/QES-Public/build-omp/qesWinds/qesWinds -q ../$case.xml -s 1 -o $case
done
