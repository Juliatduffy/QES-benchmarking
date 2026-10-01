#!/bin/bash
# Check an optimization: run the saved baseline binary and the current build
# back to back on the same node, report ms/iteration for each, and compare the
# two wind fields bit for bit.
#
#   sbatch bench/jobs/check.sbatch                    # 96 threads (default)
#   sbatch --export=ALL,THREADS=32 bench/jobs/check.sbatch
#
#SBATCH --job-name=qes-check
#SBATCH --account=cs6230
#SBATCH --partition=granite-guest
#SBATCH --qos=granite-guest
#SBATCH --constraint=usumae&gen&c96&m384
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --no-requeue
#SBATCH --time=00:20:00
#SBATCH --output=/uufs/chpc.utah.edu/common/home/u1417379/QES-project/bench/logs/%x-%j.out

set -uo pipefail
PROJ=/uufs/chpc.utah.edu/common/home/u1417379/QES-project
BASE=$PROJ/bench/bin/qesWinds-baseline
NEW=$PROJ/QES-Public/build-omp/qesWinds/qesWinds
XML=$PROJ/bench/inputs/seoulgrid_flat2s.xml
THREADS=${THREADS:-96}
OUT=/scratch/general/vast/$USER/qes-bench/$SLURM_JOB_ID
mkdir -p "$OUT"

source $PROJ/QES-Public/CHPC/loadmodules_QES.sh > /dev/null 2>&1
module unload cuda
export OMP_NUM_THREADS=$THREADS OMP_PLACES=cores OMP_PROC_BIND=close

echo "node $(hostname)  threads $THREADS  $(date --iso-8601=seconds)"
echo "code: $(git -C $PROJ rev-parse --short HEAD 2>/dev/null || echo 'no commits') $(git -C $PROJ status --porcelain -- QES-Public/src | grep -q . && echo '+ uncommitted changes')"
[ -x "$BASE" ] || { echo "FATAL: no baseline binary at $BASE (see RUN.md)"; exit 1; }

status=0
for name in baseline new; do
  exe=$BASE; [ $name = new ] && exe=$NEW
  cd "$OUT"
  "$exe" -q "$XML" -s 1 -o "$OUT/$name" > "$OUT/$name.log" 2>&1
  rc=$?
  iters=$(grep -oP 'Residual after \K[0-9]+' "$OUT/$name.log")
  resid=$(grep -oP 'Residual after [0-9]+ itertations: \K\S+' "$OUT/$name.log")
  t=$(awk '/Residual after/{getline; print $3}' "$OUT/$name.log")
  grep -q "Red/Black Solver (CPU)" "$OUT/$name.log" || { echo "FATAL $name: red/black solver did not run (see $OUT/$name.log)"; status=1; }
  [ "$rc" = 0 ] || { echo "FATAL $name: exit code $rc (see $OUT/$name.log)"; status=1; }
  printf "%-9s %s ms/iter   (%s iterations, residual %s)\n" "$name" \
    "$(awk -v t="$t" -v n="$iters" 'BEGIN{if (n > 0) printf "%.2f", 1000*t/n; else printf "NA"}')" "$iters" "$resid"
done

echo "--- new vs baseline wind field ---"
$PROJ/bench/tools/ncdiff_fields "$OUT/baseline_windsOut.nc" "$OUT/new_windsOut.nc" u v w || status=1
rm -f "$OUT"/*_windsOut.nc   # 1.2 GB each; rerun the job if you need them
exit $status
