#!/bin/bash
# Baseline run of the OpenMP red-black SOR solver on an exclusive CPU node.
# Runs T=<physical cores> and T=1 (pinned), checks the solver type and iteration
# count, and checks bitwise identity of u,v,w,icell across the two thread counts.
#
# Platform: idle Granite owner nodes as guest -- AMD EPYC 9654P, 96 cores, 1 socket
# (NPS1), 384 GB, numa_balancing=0, THP=never. Constrained to one owner's
# identical nodes so every job sees the same hardware. --no-requeue: if an owner
# preempts us, fail visibly instead of silently re-running.
#
# Submit:  sbatch bench/jobs/baseline.sbatch
# Env overrides: EXE, XML, THREADS (default: "<ncores> 1")
#
#SBATCH --job-name=qes-baseline
#SBATCH --account=cs6230
#SBATCH --partition=granite-guest
#SBATCH --qos=granite-guest
#SBATCH --constraint=usumae&gen&c96&m384
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --no-requeue
#SBATCH --time=00:30:00
#SBATCH --output=/uufs/chpc.utah.edu/common/home/u1417379/QES-project/bench/logs/%x-%j.out

set -uo pipefail
PROJ=/uufs/chpc.utah.edu/common/home/u1417379/QES-project
SRC=$PROJ/QES-Public
EXE=${EXE:-$SRC/build-omp/qesWinds/qesWinds}
XML=${XML:-$PROJ/bench/inputs/seoulgrid_flat2s.xml}
RUNDIR=$PROJ/bench/runs/$SLURM_JOB_ID            # small logs (home)
NCDIR=/scratch/general/vast/$USER/qes-bench/$SLURM_JOB_ID   # large NetCDF (scratch)
mkdir -p "$RUNDIR" "$NCDIR"

source $SRC/CHPC/loadmodules_QES.sh > /dev/null 2>&1
module unload cuda   # match bench/build.sh (CPU-only build)

NCORES=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)
THREADS=${THREADS:-"$NCORES 1"}
MAXIT=$(grep -oP '<maxIterations>\s*\K[0-9]+' "$XML")

echo "================ provenance ================"
date --iso-8601=seconds; hostname; uname -r
echo "job $SLURM_JOB_ID partition=$SLURM_JOB_PARTITION qos=$SLURM_JOB_QOS"
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA|L2|L3|MHz"
numactl -H
echo "kernel.numa_balancing = $(cat /proc/sys/kernel/numa_balancing)"
echo "THP enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
echo "THP defrag:  $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
grep Cpus_allowed_list /proc/self/status
echo "other jobs on this node:"; squeue -h -w "$(hostname -s)" -o "  %i %u %C" | grep -v "$SLURM_JOB_ID" || echo "  none"
echo "exe: $EXE  md5=$(md5sum < "$EXE" | cut -c1-32)"
echo "xml: $XML  md5=$(md5sum < "$XML" | cut -c1-32)  maxIterations=$MAXIT"
echo "QES-Public: $(git -C "$SRC" rev-parse --short HEAD) $(git -C "$SRC" status --porcelain -uno | wc -l) modified tracked files"
echo "ncores=$NCORES  threads=$THREADS"

export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_DISPLAY_ENV=true
export OMP_DISPLAY_AFFINITY=true

echo "================ runs ================"
status=0
for T in $THREADS; do
  export OMP_NUM_THREADS=$T
  cd "$NCDIR"
  /usr/bin/time -v "$EXE" -q "$XML" -s 1 -o "$NCDIR/T$T" > "$RUNDIR/T$T.log" 2> "$RUNDIR/T$T.err"
  rc=$?
  if grep -q "Red/Black Solver (CPU)" "$RUNDIR/T$T.log"; then solver=RB
  elif grep -q "Serial solver (CPU)" "$RUNDIR/T$T.log"; then solver=SERIAL
  else solver=NONE; fi
  iters=$(grep -oP 'Residual after \K[0-9]+' "$RUNDIR/T$T.log")
  resid=$(grep -oP 'Residual after [0-9]+ itertations: \K\S+' "$RUNDIR/T$T.log")
  tsolve=$(awk '/Residual after/{getline; print $3}' "$RUNDIR/T$T.log")
  wall=$(grep -oP 'Elapsed \(wall clock\) time.*: \K\S+' "$RUNDIR/T$T.err")
  rss=$(grep -oP 'Maximum resident set size \(kbytes\): \K\d+' "$RUNDIR/T$T.err")
  [ "$rc" = 0 ] || { echo "FATAL T=$T: exit code $rc -- see $RUNDIR/T$T.err"; status=1; }
  [ "$solver" = SERIAL ] && { echo "FATAL T=$T: serial Solver_CPU ran (built without OpenMP?), discard"; status=1; }
  [ "$solver" = NONE ] && { echo "FATAL T=$T: no solver banner (died during startup?)"; status=1; }
  [ "$iters" = "$MAXIT" ] || { echo "FATAL T=$T: '$iters' iterations, expected $MAXIT"; status=1; }
  printf "RESULT T=%-3s solver=%s iters=%s resid=%s solve_s=%s ms_per_iter=%s wall=%s maxRSS_GB=%s\n" \
    "$T" "$solver" "$iters" "$resid" "$tsolve" \
    "$(awk -v t="$tsolve" -v n="$iters" 'BEGIN{if (n > 0) printf "%.2f", 1000*t/n; else printf "NA"}')" "$wall" \
    "$(awk -v k="$rss" 'BEGIN{printf "%.1f", k/1048576}')"
done

echo "================ bitwise check across thread counts ================"
set -- $THREADS
if [ $# -ge 2 ]; then
  $PROJ/bench/tools/ncdiff_fields "$NCDIR/T$1_windsOut.nc" "$NCDIR/T$2_windsOut.nc" u v w icell || status=1
fi
exit $status
