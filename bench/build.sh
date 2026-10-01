#!/bin/bash
# Configure + build qesWinds with OpenMP enabled.
# Usage: bench/build.sh [build-dir-name] [extra cmake args...]
#   default build dir: QES-Public/build-omp  (upstream Release flags: -O3 -DNDEBUG, generic x86-64)
set -eo pipefail
SRC=/uufs/chpc.utah.edu/common/home/u1417379/QES-project/QES-Public
BUILD=$SRC/${1:-build-omp}
shift || true

source $SRC/CHPC/loadmodules_QES.sh
# CPU-only build: with HAS_CUDA defined, QESout::splashScreen() calls
# cudaGetDeviceCount() and exit()s on nodes without a GPU, whatever -s says.
module unload cuda

mkdir -p "$BUILD" && cd "$BUILD"
# ENABLE_OPENMP defaults to OFF upstream; without it _OPENMP is undefined and
# SolverFactory silently builds the *serial* Solver_CPU for -s 1.
# CMAKE_CUDA_COMPILER=NOTFOUND stops check_language(CUDA) from finding /usr/local/cuda.
cmake -DENABLE_OPENMP=ON \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=NOTFOUND \
      -DNETCDF_CXX_DIR=/uufs/chpc.utah.edu/sys/installdir/netcdf-cxx/4.3.0-5.4.0g/include \
      "$@" "$SRC" 2>&1 | tee cmake.log
make -j8 qesWinds 2>&1 | tee make.log

# --- guard against benchmarking the serial solver ---
grep -q '^ENABLE_OPENMP:BOOL=ON' CMakeCache.txt || { echo "FATAL: ENABLE_OPENMP not ON"; exit 1; }
grep -q -- '-fopenmp' src/winds/CMakeFiles/qeswindscore.dir/flags.make || { echo "FATAL: -fopenmp missing from qeswindscore flags"; exit 1; }
nm -C src/winds/CMakeFiles/qeswindscore.dir/SolverFactory.cpp.o | grep 'Solver_CPU_RB' > /dev/null || { echo "FATAL: factory does not reference Solver_CPU_RB"; exit 1; }
nm src/winds/CMakeFiles/qeswindscore.dir/Solver_CPU_RB.cpp.o | grep 'GOMP_parallel' > /dev/null || { echo "FATAL: Solver_CPU_RB not OpenMP-parallel"; exit 1; }
readelf -d qesWinds/qesWinds | grep 'libgomp' > /dev/null || { echo "FATAL: qesWinds not linked to libgomp"; exit 1; }
# --- guard against a CUDA build (cannot start on CPU-only nodes) ---
grep -q '^HAS_CUDA_SUPPORT:BOOL=OFF' CMakeCache.txt || { echo "FATAL: HAS_CUDA_SUPPORT is not OFF"; exit 1; }
! grep -q -- '-DHAS_CUDA' src/winds/CMakeFiles/qeswindscore.dir/flags.make || { echo "FATAL: -DHAS_CUDA defined"; exit 1; }
! nm qesWinds/qesWinds | grep 'cudaGetDeviceCount' > /dev/null || { echo "FATAL: binary calls cudaGetDeviceCount"; exit 1; }
echo "BUILD OK (CPU-only, OpenMP red-black solver compiled in): $BUILD/qesWinds/qesWinds"
