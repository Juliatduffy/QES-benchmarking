#!/bin/bash
# Plume field storage study: FitFloat vs other ways to shrink (or re-lay-out) the 14 read-only fields that the
# GPU particle model (qesPlumeGPU, uniform-flow case) interpolates every step.
#
#   bash plume_alt_compare.sh                      everything (defaults below), ~1-1.5 h on an A100
#   SIZES="large" NTRIALS=2 bash plume_alt_compare.sh          quicker
#   VARIANTS="h16 aos32" bash plume_alt_compare.sh             only these (the original always runs)
#   SIZES="medium large xlarge xxlarge" VARIANTS="ff-ctl ff-wt24 ff-wt20 ff-wt16 ff-wt12 bf16 h16" bash plume_alt_compare.sh
#                                                               speedup vs domain size (where FitFloat starts to pay off)
#   SIZES="fit24g" STEPS=3000 NTRIALS=1 NVERIFY=0 VARIANTS="orig-um orig-umrm ff-wt24 ff-wt20 ff-wt16 bf16" bash plume_alt_compare.sh
#                                                               too big for a 24 GB card as float (STEPS=2000 for fit12g)
#
# Environment (all optional):
#   EXE       path to an already built qesPlumeGPU (otherwise this script builds QES-FitFloat in build-gpu-sm$ARCH)
#   ARCH      CUDA architecture for the build (default: detected with nvidia-smi, e.g. 80 for an A100)
#   EXTRA_CMAKE  extra cmake arguments for the build (e.g. -DNETCDF_CXX_DIR=...)
#   SIZES     domain presets, run in this order (default "large small xlarge"):
#               small  102 x 102 x 141 (fields 83 MB)      large  402 x 202 x 141 (648 MB)
#               medium 202 x 152 x 141 (240 MB)            xlarge 802 x 402 x 141 (2.6 GB)
#               xxlarge 1202 x 602 x 141 (5.7 GB)          huge   1602 x 802 x 141 (10 GB: too big for a 12 GB card as float)
#               dense  large with 30 000 new particles per step
#               fit12g 2002 x 752 x 141, 5 000 particles/step: too big as float for a 12 GB card (RTX 3060), fits at <= 24 bits
#               fit24g 3002 x 1002 x 141: too big as float for a 24 GB card (RTX 3090), fits at <= 24 bits
#               fit12g24 2002 x 692 x 141, 5 000 particles/step: on a 12 GB card float does not fit, 28 bits and below do
#               fit12g20 2002 x 722 x 141, 13 000 particles/step: on a 12 GB card only 20 bits and below fit
#               fit24g20 3002 x 902 x 141, 20 000 particles/step: on a 24 GB card only 20 bits and below fit
#               NXxNYxNZ or NXxNYxNZxN   any other size (N = new particles per step, default 10 000)
#   VARIANTS  storage variants (default below); see QES-FitFloat/src/plume/CUDA/Interpolation_FitFloat.h.
#             ff-wt24r ff-wt20r ff-wt16r ff-wt16e5r ff-wt12r = the same widths rounded to nearest (FitFloat truncates).
#             orig-um / orig-umrm = the original code with its float fields in CUDA unified memory: the baseline on a
#             size where the original does not fit (oversubscription; needs Linux, not WSL). Speedups on such a size
#             are against orig-um (or orig-umrm if only that ran).
#   NTRIALS   timed runs per version per size, alternating (default 3); every timed run also saves its
#             concentration, so the trials double as the accuracy samples
#   STEPS     time steps per run (default 1500)
#   NVERIFY   positions for the deterministic interpolation check (default 1000000; 0 = skip it, e.g. on a size
#             where the original does not fit, since the check keeps the float fields on the GPU too)
#   NCU       1 = profile the interpolation kernels with Nsight Compute on the large domain, 0 = skip,
#             auto (default) = only if ncu is on the PATH
#   WORK      output directory (default Testing/plume_alt/<date>_<host>)
#
# Writes: $WORK/plume_alt.log (the summary to read), $WORK/speedup_by_size.csv (one row per size and version),
#         per-run outputs and *.txt next to it. Each size prints what it needs in GPU memory and host RAM first.

set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAMP=$(date +%Y-%m-%d_%H-%M-%S)
HOST=$(hostname -s)
VARIANTS=${VARIANTS:-"ff-ctl ff-wt16 ff-wt16e5 f32 nonut h16 bf16 q16 aos32 aos16"}
SIZES=${SIZES:-"large small xlarge"}
NTRIALS=${NTRIALS:-3}
STEPS=${STEPS:-1500}
NVERIFY=${NVERIFY:-1000000}
NCU=${NCU:-auto}
NCU_STEPS=${NCU_STEPS:-600}
WORK=${WORK:-$ROOT/Testing/plume_alt/${STAMP}_${HOST}}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
PY=${PY:-python3}

# with several GPUs, pick one with CUDA_VISIBLE_DEVICES=<index as nvidia-smi shows it>; PCI_BUS_ID makes CUDA number
# the GPUs the way nvidia-smi does, and every nvidia-smi query below looks at that GPU only
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
SMI_SEL=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && SMI_SEL="-i ${CUDA_VISIBLE_DEVICES%%,*}"
mkdir -p "$WORK"
LOG=$WORK/plume_alt.log
exec > >(tee "$LOG") 2>&1

GPU=$(nvidia-smi $SMI_SEL --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)
echo "plume field storage study   host: $HOST   GPU: $GPU   date: $(date '+%Y-%m-%d %H:%M')"
echo "commit: $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null) ($(git -C "$ROOT" branch --show-current 2>/dev/null)), uncommitted changes: $(git -C "$ROOT" status --porcelain 2>/dev/null | grep -c -E 'Interpolation_FitFloat|qesPlumeGPU')"
echo "variants: $VARIANTS   sizes: $SIZES   trials: $NTRIALS   steps: $STEPS   verify positions: $NVERIFY   work: $WORK"

# ---- build (unless EXE is given) ----
if [ -z "${EXE:-}" ]; then
  ARCH=${ARCH:-$(nvidia-smi $SMI_SEL --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')}
  [ -z "$ARCH" ] && { echo "could not detect the GPU architecture; set ARCH (e.g. ARCH=80)"; exit 1; }
  BUILD=${BUILD:-$ROOT/build-gpu-sm$ARCH}
  if [ -f "$BUILD/CMakeCache.txt" ] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=$ROOT/QES-FitFloat\$" "$BUILD/CMakeCache.txt"; then
    echo "$BUILD was configured for another source tree; building in $ROOT/build-plumealt-sm$ARCH instead"
    BUILD=$ROOT/build-plumealt-sm$ARCH
  fi
  EXE=$BUILD/qesPlume/qesPlumeGPU
  echo "building qesPlumeGPU for sm_$ARCH in $BUILD (log: $WORK/build.txt)"
  if [ ! -f "$BUILD/CMakeCache.txt" ]; then
    cmake -S "$ROOT/QES-FitFloat" -B "$BUILD" -DENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DCMAKE_BUILD_TYPE=Release ${EXTRA_CMAKE:-} > "$WORK/build.txt" 2>&1 \
      || { echo "cmake failed, see $WORK/build.txt"; tail -20 "$WORK/build.txt"; exit 1; }
  fi
  NJ=$(nproc 2>/dev/null || echo 8); [ "$NJ" -gt 32 ] && NJ=32
  make -C "$BUILD" -j$NJ qesPlumeGPU >> "$WORK/build.txt" 2>&1 || { echo "build failed, see $WORK/build.txt"; grep -n error "$WORK/build.txt" | head -20; exit 1; }
fi
[ -x "$EXE" ] || { echo "no executable at $EXE"; exit 1; }
for V in $VARIANTS; do
  "$EXE" -h 2>&1 | grep -q -- "$V" || { echo "this qesPlumeGPU does not know variant '$V' (old build?)"; exit 1; }
done
HAVE_NUMPY=1
$PY -c "import numpy" 2>/dev/null || { HAVE_NUMPY=0; echo "WARNING: $PY has no numpy: the concentration accuracy tables are skipped (timing and the verify check still run)"; }

size_args() {
  case $1 in
    small) echo "-x 102 -y 102 -z 141" ;;
    medium) echo "-x 202 -y 152 -z 141" ;;
    large) echo "-x 402 -y 202 -z 141" ;;
    xlarge) echo "-x 802 -y 402 -z 141" ;;
    xxlarge) echo "-x 1202 -y 602 -z 141" ;;
    huge) echo "-x 1602 -y 802 -z 141" ;;
    fit12g) echo "-x 2002 -y 752 -z 141 -N 5000" ;;    # 12 GB card: the original does not fit, 24 bits and below do
    fit24g) echo "-x 3002 -y 1002 -z 141" ;;           # 24 GB card: the original does not fit, 24 bits and below do
    fit12g24) echo "-x 2002 -y 692 -z 141 -N 5000" ;;  # 12 GB card (RTX 3060): float does not fit, 28 bits and below do; ~25 GB RAM
    fit12g20) echo "-x 2002 -y 722 -z 141 -N 13000" ;; # 12 GB card: float and 24 bits do not fit, 20 bits and below do
    fit24g20) echo "-x 3002 -y 902 -z 141 -N 20000" ;; # 24 GB card: float and 24 bits do not fit, 20 bits and below do
    dense) echo "-x 402 -y 202 -z 141 -N 30000" ;;
    [0-9]*x[0-9]*x[0-9]*)   # custom: NXxNYxNZ or NXxNYxNZxN (N = new particles per step)
      IFS=x read -r SX SY SZ SN <<< "$1"
      echo "-x $SX -y $SY -z $SZ${SN:+ -N $SN}" ;;
    *) echo "unknown size $1" >&2; exit 1 ;;
  esac
}
# what a size needs, from the same formulas as qesPlumeGPU: the original keeps 15 float fields on the GPU (3 face-
# centred winds + 12 cell-centred turbulence fields incl. tke), the storage variants 14 (no tke) at their width plus one
# float field during the packing check; particle buffers = 2 lists of 136 B + 12 B of random numbers + 4 B of sort index per particle,
# length = 1.25 x new x ceil((nx - 21.5) / 2) + new. Host RAM: about 130 B per cell (qesPlumeGPU frees what it never reads).
mem_estimate() {
  local A X Y Z NP=10000
  A=($(size_args $1)); X=${A[1]}; Y=${A[3]}; Z=${A[5]}; [ ${#A[@]} -gt 6 ] && NP=${A[7]}
  echo "$X $Y $Z $NP" | awk -v gpu="${GPU_MB:-0}" -v host="${HOST_MB:-0}" '{
    nf = ($1 + 1) * ($2 + 1) * ($3 + 1); nc = ($1 - 1) * ($2 - 1) * ($3 - 1);
    len = 1.25 * $4 * int(($1 - 21.5) / 2 + 0.999) + $4; part = len * 288 / 1e9;
    orig = (3 * nf + 12 * nc) * 4 / 1e9 + part;
    printf "%.0f M cells, %.1f M particle slots (%.2f GB). GPU memory: original %.1f GB", $1 * $2 * $3 / 1e6, len / 1e6, part, orig;
    split("28 24 20 16 12", bits, " ");
    for (b = 1; b <= 5; b++) {
      f = (3 * nf + 11 * nc) * bits[b] / 8 / 1e9; need = f + part; pk = f + nc * 4 / 1e9; if (pk > need) need = pk;
      printf ", %d-bit %.1f GB", bits[b], need; fit[b] = need
    }
    if (gpu > 0) {
      cap = gpu * 1048576 / 1e9 - 0.6;
      printf "\n         this GPU: %.1f GB usable -> original %s", cap, orig < cap ? "fits" : "does NOT fit";
      for (b = 1; b <= 5; b++) printf ", %d-bit %s", bits[b], fit[b] < cap ? "fits" : "does NOT fit";
    }
    hostgb = $1 * $2 * $3 * 130 / 1e9;
    printf "\n         host RAM about %.0f GB", hostgb;
    if (host > 0) { printf " (%.0f GB available now)", host / 1024; if (hostgb > host / 1024 * 0.9) printf " -> probably too little RAM: the run may be killed" }
  }'
}
GPU_MB=$(nvidia-smi $SMI_SEL --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
HOST_MB=$(awk '/MemAvailable/ { print int($2 / 1024) }' /proc/meminfo 2>/dev/null)
cmd_for() { # <version> <size args>
  if [ "$1" = original ]; then echo "$EXE $2 -n $STEPS"; else echo "$EXE $2 -n $STEPS -c $1"; fi
}
field() { echo "$1" | sed -n "s/.* $2=\([-0-9.e+]*\).*/\1/p"; }

# ---- 1. deterministic check: what each storage does to the values (once, on the first size) ----
FIRST=${SIZES%% *}
echo
echo "=== 1. storage statistics and deterministic interpolation check ($FIRST domain, $NVERIFY random positions) ==="
echo "    [Storage] = per field, what a read returns vs the float value (relative errors over nonzero values; bias = mean signed relative error)"
echo "    [verify]  = per interpolated output, variant kernel vs original kernel at the same positions"
[ "$NVERIFY" -gt 0 ] || { echo "  (skipped: NVERIFY=0)"; }
for V in $VARIANTS; do
  [ "$NVERIFY" -gt 0 ] || break
  echo "--- $V"
  if "$EXE" $(size_args $FIRST) -c $V -V $NVERIFY > "$WORK/verify_$V.txt" 2>&1; then
    grep -E '^\[(Storage|verify|FitFloat)\]' "$WORK/verify_$V.txt" | grep -v -E 'packing (winds|time)|GPU decode mismatches: 0' | sed 's/^\[\([A-Za-z]*\)\]\t */  [\1] /'
  else
    echo "  verify run FAILED:"; tail -5 "$WORK/verify_$V.txt"
  fi
done

# ---- 2. timing + accuracy samples per size ----
# one row per size and version, for the speedup-vs-size plot (speedup 0 = the original did not run)
CSV=$WORK/speedup_by_size.csv
echo "size,args,version,runs,loop_avg_s,interp_avg_s,loop_speedup,interp_speedup,MB_fields,active_particles" > "$CSV"
declare -A LSUM LMIN ISUM N
for SIZE in $SIZES; do
  SA=$(size_args $SIZE)
  echo
  echo "=== 2. $SIZE domain ($SA): $NTRIALS alternating trials of $STEPS steps ==="
  echo "  needs: $(mem_estimate $SIZE)"
  for NAME in original $VARIANTS; do LSUM[$NAME]=0; ISUM[$NAME]=0; LMIN[$NAME]=1000000000; N[$NAME]=0; done
  # untimed warm-up (GPU clocks, driver, file system), so the first timed version is not penalised
  $(cmd_for original "$SA" | sed "s/-n $STEPS/-n 300/") > $WORK/${SIZE}_warmup.txt 2>&1
  for ((t = 1; t <= NTRIALS; t++)); do
    for NAME in original $VARIANTS; do
      OUT=$WORK/${SIZE}_${NAME}_t$t
      $(cmd_for $NAME "$SA") -o $OUT > $OUT.txt 2>&1
      S=$(grep "summary:" $OUT.txt)
      if [ -z "$S" ]; then echo "  trial $t $NAME FAILED:"; tail -3 $OUT.txt; continue; fi
      L=$(field "$S" loop); I=$(field "$S" interp); A=$(field "$S" active); P=$(field "$S" packing); R=$(field "$S" r2)
      echo "  trial $t $(printf '%-10s' $NAME) loop $L s   interp $I s   packing $P s   active $A   r2 $R"
      if ! [[ "$L" =~ ^[0-9.]+$ && "$I" =~ ^[0-9.]+$ ]]; then echo "    (unparsable or negative time, trial not counted)"; continue; fi
      rm -f ${OUT}_plumeOut.nc
      N[$NAME]=$((N[$NAME] + 1))
      LSUM[$NAME]=$(echo "${LSUM[$NAME]} + $L" | bc -l)
      ISUM[$NAME]=$(echo "${ISUM[$NAME]} + $I" | bc -l)
      if (($(echo "$L < ${LMIN[$NAME]}" | bc -l))); then LMIN[$NAME]=$L; fi
    done
  done
  echo "  time (s), averages over the counted trials; speedup = original avg / version avg"
  printf "    %-10s %4s %9s %9s %10s %8s %9s %10s\n" version runs loop_min loop_avg interp_avg speedup interp_x MB_fields
  # speedup reference: the original, or, where it does not fit, the original in unified memory (orig-um/orig-umrm)
  REF=original
  if [ "${N[original]}" = 0 ]; then
    for U in orig-um orig-umrm; do
      if [ "${N[$U]:-0}" != 0 ]; then REF=$U; break; fi
    done
  fi
  if [ "${N[$REF]}" = 0 ]; then
    echo "    (the original did not run on this size, so there is no speedup to report: see ${SIZE}_original_t1.txt;"
    echo "     'out of GPU memory' there means only the reduced-storage versions fit; add orig-um to VARIANTS for a baseline)"
    OL=0; OI=0
  else
    [ "$REF" != original ] && echo "    (the original does not fit on this GPU: speedups are against $REF, the original code with its float fields in unified memory)"
    OL=$(echo "${LSUM[$REF]} / ${N[$REF]}" | bc -l)
    OI=$(echo "${ISUM[$REF]} / ${N[$REF]}" | bc -l)
  fi
  for NAME in original $VARIANTS; do
    if [ "${N[$NAME]}" = 0 ]; then printf "    %-10s %4d  (no runs)\n" $NAME 0; echo "$SIZE,$SA,$NAME,0,,,,,," >> "$CSV"; continue; fi
    LA=$(echo "${LSUM[$NAME]} / ${N[$NAME]}" | bc -l); IA=$(echo "${ISUM[$NAME]} / ${N[$NAME]}" | bc -l)
    MB=$(grep -h "device bytes for the 14 fields" $WORK/${SIZE}_${NAME}_t1.txt 2>/dev/null | sed -n 's/.*-> \([0-9.]*\) MB packed.*/\1/p')
    if [ "$OL" = 0 ]; then SP=0; SI=0; else SP=$(echo "$OL / $LA" | bc -l); SI=$(echo "$OI / $IA" | bc -l); fi
    if [ "$OL" = 0 ]; then
      printf "    %-10s %4d %9.3f %9.3f %10.3f %8s %9s %10s\n" $NAME ${N[$NAME]} ${LMIN[$NAME]} $LA $IA "-" "-" "${MB:-float}"
    else
      printf "    %-10s %4d %9.3f %9.3f %10.3f %7.2fx %8.2fx %10s\n" $NAME ${N[$NAME]} ${LMIN[$NAME]} $LA $IA $SP $SI "${MB:-float}"
    fi
    ACT=$(grep -h "summary:" $WORK/${SIZE}_${NAME}_t*.txt 2>/dev/null | tail -1 | sed -n 's/.* active=\([0-9]*\).*/\1/p')
    printf "%s,%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%s,%s\n" $SIZE "$SA" $NAME ${N[$NAME]} $LA $IA $SP $SI "${MB:-}" "${ACT:-}" >> "$CSV"
  done
  # accuracy against the float answer: the original, or orig-um where only that ran (same float fields, same code)
  if [ $HAVE_NUMPY = 1 ]; then $PY "$ROOT/plume_alt_analyze.py" "$WORK" "$SIZE" $REF $(echo " original $VARIANTS " | sed "s/ $REF / /"); fi
done

# ---- 3. Nsight Compute: what the interpolation kernels do in memory (large domain, one late step) ----
if [ "$NCU" = auto ]; then if command -v ncu > /dev/null; then NCU=1; else NCU=0; echo; echo "(ncu not found: profiling skipped)"; fi; fi
if [ "$NCU" = 1 ]; then
  echo
  echo "=== 3. Nsight Compute, large domain, the 3 interpolation kernels of step $NCU_STEPS (caches not flushed, clocks not locked) ==="
  M=gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sector_op_read_hit_rate.pct,l1tex__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread
  SKIP=$((3 * (NCU_STEPS - 1)))
  UNITS=""; ncu --help 2>&1 | grep -q -- --print-units && UNITS="--print-units base"
  echo "  $(ncu --version 2>&1 | tail -1)"
  CSVS=""
  for NAME in original ff-ctl ff-wt16 h16 bf16 nonut aos32 aos16; do
    [ "$NAME" != original ] && ! echo " $VARIANTS " | grep -q " $NAME " && continue
    C=""; [ "$NAME" != original ] && C="-c $NAME"
    ncu --cache-control none --clock-control none -k regex:interpolate --launch-skip $SKIP --launch-count 3 \
      --metrics $M --page raw --csv $UNITS \
      $EXE $(size_args large) -n $NCU_STEPS $C > $WORK/ncu_$NAME.csv 2> $WORK/ncu_$NAME.err
    CSVS="$CSVS $WORK/ncu_$NAME.csv"
  done
  $PY "$ROOT/plume_alt_ncu.py" $CSVS
fi
echo
echo "=== speedup of the time loop by size (original avg / version avg; '-' = did not run) ==="
printf "  %-10s" version; for SIZE in $SIZES; do printf " %9s" $SIZE; done; echo
for NAME in $VARIANTS; do
  printf "  %-10s" $NAME
  for SIZE in $SIZES; do
    V=$(awk -F, -v s=$SIZE -v n=$NAME '$1 == s && $3 == n { print ($4 == 0 ? "-" : ($7 == 0 ? "runs" : sprintf("%.2fx", $7))) }' "$CSV")
    printf " %9s" "${V:--}"
  done
  echo
done
echo "  ('runs' = this version ran but the original did not, e.g. out of GPU memory)"
echo "  table as CSV: $CSV"
echo
echo "done $(date '+%Y-%m-%d %H:%M'); log: $LOG"
