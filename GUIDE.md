# Hands-on guide to running QES-Winds on CHPC

Written for someone new to both HPC and this codebase. Every command here has been
run on Granite as of 2026-09-27. Open this file in VS Code with **Ctrl+Shift+V** (preview) to see the pictures.

**Contents**
1. [The mental model: what happens when you run `qesWinds`](#1-the-mental-model)
2. [Map of the repo: where things live](#2-map-of-the-repo)
3. [One-time setup](#3-one-time-setup)
4. [Your first run, step by step](#4-your-first-run-step-by-step)
5. [The input XML, explained section by section](#5-the-input-xml-explained)
6. [Reading the terminal output](#6-reading-the-terminal-output)
7. [What is inside the output file](#7-what-is-inside-the-output-file)
8. [Seeing the results: three ways](#8-seeing-the-results)
9. [Experiments to try next](#9-experiments-to-try-next)
10. [The other programs: plume and fire](#10-the-other-programs)
11. [Troubleshooting](#11-troubleshooting)
12. [Glossary](#12-glossary)

---

## 1. The mental model

`qesWinds` answers one question: **given a few wind measurements, what is the wind
everywhere in a 3D box around terrain and buildings?**

```
 input XML ──►  build 3D grid  ──►  first-guess wind  ──►  building rules  ──►  SOR solver  ──►  output .nc
 (settings)    (cells, terrain,     (spread the sensor     (wakes, cavities,     (fixes the       (u, v, w in
               buildings marked)     winds everywhere)      rooftops: optional)   physics: mass     every cell)
                                                                                   conservation)
```

- **The grid.** The box is chopped into little cubes called **cells**. `<domain> 200 200 200` with
  `<cellSize> 1 1 1` means 200 × 200 × 200 cells of 1 m each, 8 million cells in total.
  Each cell is marked as air, building, terrain, and so on. That mark is the **`icell`** value.
- **The first guess.** The sensors say something like "5 m/s from the west at 10 m height". QES builds a
  vertical wind profile from that (winds get stronger with height) and spreads it horizontally.
  With several sensors, it blends them (Barnes interpolation).
- **Building rules ("parameterizations").** Decades of wind-tunnel data describe how air behaves
  around buildings: a slow, swirling zone behind them (**wake**), a pocket in front of them
  (**upwind cavity**), flow over the roof, and so on. QES can stamp these patterns into the first guess.
  Each rule is switched on or off in the XML.
- **The solver.** The first guess breaks physics: air would pile up or vanish in some cells, and
  wind would blow into walls. The solver computes the smallest correction that makes air
  conserved everywhere. It does this iteratively (red-black SOR), sweeping the whole grid up to
  `maxIterations` times. **This is the part your project optimizes.**
- **The output.** It writes the corrected wind (u = east, v = north, w = up, in m/s) for every cell into a
  NetCDF file.

It's "quick" because it skips time-dependent turbulence. It computes one consistent snapshot in
seconds, where a full CFD simulation of the same box would take hours.

## 2. Map of the repo

```
QES-project/
├── QES-Public/                 ← the upstream code (git repo)
│   ├── src/winds/              ← the wind model: solver, buildings, sensors
│   │   ├── Solver_CPU_RB.cpp   ← the OpenMP red-black SOR solver (your project)
│   │   ├── Solver_GPU_*.cu     ← GPU versions (not used here)
│   │   ├── *Params.h           ← what XML tags each section accepts (the "real" documentation)
│   │   └── Rooftop.cpp, PolygonWake.cpp, UpwindCavity.cpp ...  ← building rules
│   ├── src/plume/ src/fire/    ← particle dispersion and fire models
│   ├── qesWinds/ qesPlume/ qesFire/ qes/   ← the main() for each program
│   ├── data/InputFiles/        ← ~60 example XML inputs
│   ├── data/GISFiles/          ← terrain (DEM) files some examples need
│   ├── CHPC/loadmodules_QES.sh ← loads compiler + libraries on CHPC
│   └── build-omp/              ← our CPU+OpenMP build (made by bench/build.sh)
└── bench/                      ← our own stuff, outside the upstream repo
    ├── GUIDE.md                ← this file
    ├── build.sh                ← builds qesWinds correctly (see §3)
    ├── tutorial/               ← the example below: XMLs, job script, outputs, figures
    ├── tools/plot_winds.py     ← makes pictures from output files
    ├── tools/ncdiff_fields     ← compares two output files number by number
    ├── jobs/baseline.sbatch    ← the performance benchmark job
    └── .venv/                  ← Python environment with plotting libraries
```

When you want to know which options an XML section accepts, the fastest route is to
open the matching `*Params.h` file in `src/winds/` and read the `parsePrimitive(...)` lines.
For example, `BuildingsParams.h` lists every tag allowed inside `<buildingsParams>`.
A `true` as the first argument means the tag is **required**.

## 3. One-time setup

This is already done for you. Here's what it involved, so you can redo it.

**Modules.** CHPC software isn't "installed" in the usual sense. You **load** it into your
shell session with `module load`, and it's gone when you log out. The project's script loads everything needed:

```bash
source ~/QES-project/QES-Public/CHPC/loadmodules_QES.sh   # gcc 11.2, boost, gdal, netcdf, cmake, cuda
module unload cuda                                        # we build CPU-only (see §11)
```

Run `module list` to see what's loaded. You need these modules both to **build** and to **run**
`qesWinds`, because it uses the NetCDF and GDAL libraries at runtime.

**Build.** `bench/build.sh` configures and compiles `qesWinds` with OpenMP and without CUDA.
It stops with a `FATAL:` message if the result would secretly be the serial solver or a GPU build:

```bash
~/QES-project/bench/build.sh          # takes ~3-5 min; result: QES-Public/build-omp/qesWinds/qesWinds
```

Rebuild after you change any `.cpp` file. Only changed files recompile, so it's much faster the second time.

**Python for plotting.** The cluster's Python doesn't have NetCDF support, so we made a private
"virtual environment" (a folder with its own packages):

```bash
module load python/3.11.7
python3 -m venv ~/QES-project/bench/.venv                          # already done
source ~/QES-project/bench/.venv/bin/activate                      # do this each session before plotting
pip install netCDF4 xarray matplotlib numpy                        # already done
```

Your prompt shows `(.venv)` while it's active. `deactivate` turns it off.

## 4. Your first run, step by step

We'll use `bench/tutorial/buildings.xml`: four box-shaped buildings in a 200 m cube, with wind from the
west. It's a copy of `data/InputFiles/BuildingTest_4.xml` with one tag fixed (see §11,
"buildings silently ignored").

### Where to run: login node vs compute node

- **Login node** (where your VS Code terminal is, e.g. `granite2`): shared by everyone. Use it only
  for editing, compiling and submitting jobs. Never run `qesWinds` there, however small the case.
- **Compute node**: you ask the scheduler (**Slurm**) for one with a **job script**. The job waits in
  a queue, then runs on a machine reserved for you.

### The job script, line by line (`bench/tutorial/run_buildings.sbatch`)

```bash
#!/bin/bash
#SBATCH --job-name=qes-tutorial          # name shown in the queue
#SBATCH --account=cs6230                 # whose allocation pays (your class account)
#SBATCH --partition=granite-guest        # which group of nodes (idle owner nodes, see below)
#SBATCH --qos=granite-guest              # which set of limits/priority rules applies
#SBATCH --nodes=1                        # one machine
#SBATCH --ntasks=1                       # one program instance
#SBATCH --cpus-per-task=16               # 16 cores for that program (OpenMP threads)
#SBATCH --mem=16G                        # memory limit; the job is killed if it uses more
#SBATCH --time=00:15:00                  # max run time; the job is killed after this
#SBATCH --output=.../tutorial/output/%x-%j.out   # where the terminal output goes (%j = job id)

source $PROJ/QES-Public/CHPC/loadmodules_QES.sh    # same modules as the build
module unload cuda
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK       # tell OpenMP to use exactly the cores we got
cd $PROJ/bench/tutorial/output                    # output files land in the current directory
qesWinds -q ../buildings.xml -s 1 -o buildings    # the actual run
```

`#SBATCH` lines look like comments to bash, but Slurm reads them as the resource request.
`granite-guest` means "borrow idle nodes that other research groups own". It's free for you, but the
owner can bump your job. For a 15-minute tutorial that's fine.

### Submit, watch, read

```bash
cd ~/QES-project/bench/tutorial
sbatch run_buildings.sbatch        # → "Submitted batch job 2066405"
squeue -u $USER                    # your jobs: ST column = PD (pending) or R (running); gone = finished
cat output/qes-tutorial-2066405.out   # the terminal output of the run
sacct -j 2066405                   # after it ends: COMPLETED / FAILED / TIMEOUT, run time
scancel 2066405                    # cancel a job if needed
```

This job waited a few seconds in the queue and ran in about 10 s. It produced
`output/buildings_windsOut.nc` (128 MB).

### The command-line options

```
qesWinds -q <file.xml>   input settings (required)
         -s 1            solver type: 1 = CPU (the only one that works in our CPU-only build)
         -o <name>       write <name>_windsOut.nc   (without -o nothing is saved!)
         -w              also write <name>_windsWk.nc, a "workspace" file with solver internals
         -t              also compute turbulence (needs <turbParams> in the XML)
         -v              verbose output
         -x              skip the wind solver entirely
         -h              help
```

### Trying things interactively

To run commands by hand instead of through a job script, ask Slurm for an interactive session on a
compute node with `salloc`. It takes the same account, partition and QOS as the job script, waits for
a node, then gives you a prompt. Launch the program with `srun` so it runs on the allocated node:

```bash
salloc -A cs6230 -p granite-guest -q granite-guest -N 1 -c 8 --mem=16G -t 00:30:00
# ...wait for "Granted job allocation", then:
source ~/QES-project/QES-Public/CHPC/loadmodules_QES.sh; module unload cuda
export OMP_NUM_THREADS=8
srun -c 8 ~/QES-project/QES-Public/build-omp/qesWinds/qesWinds -q my_case.xml -s 1 -o test
exit                               # give the node back when you're done
```

The session ends when you type `exit` or when the time limit (`-t`) runs out.

## 5. The input XML explained

An XML file is nested **tags**: `<tag> value </tag>`. `<!-- ... -->` is a comment and gets ignored.
The whole file sits inside `<QESWindsParameters> ... </QESWindsParameters>` and has these sections:

### `<simulationParameters>`: the grid and the solver

```xml
<domain> 200 200 200 </domain>        <!-- number of cells in x (east), y (north), z (up) -->
<cellSize> 1.0 1.0 1.0 </cellSize>    <!-- cell size in meters → this box is 200 m on each side -->
<verticalStretching> 0 </verticalStretching>   <!-- 0 = all cells same height; 1 = list <dz_value>s -->
<totalTimeIncrements> 1 </totalTimeIncrements> <!-- how many snapshots (one per sensor timestamp) -->
<maxIterations> 500 </maxIterations>  <!-- solver stops after this many sweeps... -->
<tolerance> 1e-9 </tolerance>         <!-- ...or earlier if it has converged this well -->
<meshTypeFlag> 0 </meshTypeFlag>      <!-- 0 = stair-step cells; 1 = cut-cells (smoother terrain) -->
<DEM> ../GISFiles/hill.tif </DEM>     <!-- optional terrain elevation file (GeoTIFF) -->
<halo_x> 0 </halo_x>                  <!-- optional padding (m) added around a DEM -->
<domainRotation> 0 </domainRotation>
<UTMx> 0 </UTMx> <UTMy> 0 </UTMy> <UTMZone> 1 </UTMZone>   <!-- real-world location; unused for synthetic cases -->
```

**Stair-step or cut-cell?** With `meshTypeFlag 0` every cell is either fully solid or fully open, so a
sloped or angled surface becomes a staircase. With `1`, cells that a surface slices through are kept as
partly open (`icell` 7 or 8) and the solver's coefficients are scaled by the open fraction, which gives
smoother flow along slopes. The difference only matters when a surface cuts across cells: terrain from a
DEM, rotated buildings, or shapefile footprints. Box buildings aligned with the grid, like the tutorial's,
fit the cells exactly, so `0` loses nothing there. On flat ground with no DEM or buildings, as in the
project's benchmark input (which has `1`), the flag has no effect.

Cost grows with the number of cells: 200³ = 8 M cells is quick. Our benchmark case,
1152 × 720 × 90 = 75 M cells, takes about 10 GB of memory.

**File paths inside the XML** (DEM, shapefiles) are relative to **the XML file's folder**, not
to where you run the program. That's why `data/InputFiles/*.xml` refer to `../GISFiles/...`.

### `<metParams>`: the wind measurements ("met" = meteorological)

```xml
<sensor>
  <site_coord_flag> 1 </site_coord_flag>   <!-- 1 = position given in domain meters (2 = UTM, 3 = lat/lon) -->
  <site_xcoord> 1.0 </site_xcoord>         <!-- where the sensor is, in m from the domain's west edge -->
  <site_ycoord> 1.0 </site_ycoord>         <!-- ...and from the south edge -->
  <timeSeries>
    <timeStamp>2020-01-01T00:00:00</timeStamp>
    <boundaryLayerFlag> 1 </boundaryLayerFlag>  <!-- profile shape: 1 = log law, 2 = exponential, 3 = urban canopy, 4 = you list values -->
    <siteZ0> 0.1 </siteZ0>                  <!-- ground roughness length (m): 0.01 grass ... 1+ city -->
    <reciprocal> 0.0 </reciprocal>          <!-- 1/Monin-Obukhov length: 0 = neutral; >0 stable (night), <0 unstable (sunny day) -->
    <height> 10.0 </height>                 <!-- sensor height (m) -->
    <speed> 5.0 </speed>                    <!-- measured speed (m/s) -->
    <direction> 270.0 </direction>          <!-- where the wind comes FROM, degrees: 270 = from the west (blows east) -->
  </timeSeries>
</sensor>
```

You can list several `<sensor>` blocks, and several `<timeSeries>` per sensor for several snapshots.
Wind direction follows the weather convention: **the direction the wind comes from**. 270° means
westerly wind, so air moves toward +x (east). You can see that in the plots below.

### `<buildingsParams>`: buildings (optional)

```xml
<buildingsParams>
  <wallRoughness> 0.1 </wallRoughness>
  <rooftopFlag> 0 </rooftopFlag>            <!-- rule for flow over roofs: 0 off, 1 log profile, 2 vortex -->
  <upwindCavityFlag> 0 </upwindCavityFlag>  <!-- pocket in front of buildings: 0 off, 1-3 variants -->
  <streetCanyonFlag> 0 </streetCanyonFlag>  <!-- swirl between buildings: 0 off, 1 on -->
  <streetIntersectionFlag> 0 </streetIntersectionFlag>
  <wakeFlag> 0 </wakeFlag>                  <!-- slow zone behind buildings: 0 off, 1-3 variants -->
  <highRiseFlag> 0 </highRiseFlag>
  <sidewallFlag> 0 </sidewallFlag>          <!-- flow along the side walls: 0 off, 1 on -->

  <rectangularBuilding>                     <!-- one block per building -->
    <height> 80.0 </height>                 <!-- m -->
    <baseHeight> 0 </baseHeight>            <!-- m above ground where the building starts -->
    <xStart> 20.0 </xStart>                 <!-- m: west edge -->
    <yStart> 20.0 </yStart>                 <!-- m: south edge -->
    <length> 60.0 </length>                 <!-- m along x -->
    <width> 60.0 </width>                   <!-- m along y -->
    <buildingRotation> 0.0 </buildingRotation>
  </rectangularBuilding>
  <!-- real cities: <SHPFile>buildings.shp</SHPFile> reads footprints + heights from a GIS shapefile -->
</buildingsParams>
```

`wallRoughness` and all the `...Flag` tags are required. The program stops with a parse error if one is missing.
`tutorial/buildings.xml` has all rules off. `tutorial/buildings_params.xml` turns on rooftop (1), upwind
cavity (2), street canyon (1), wake (2) and sidewall (1).

### `<fileOptions>`: what to save

```xml
<fileOptions>
  <outputFlag>1</outputFlag>
  <outputFields>u</outputFields>   <!-- one line per field; or a single <outputFields>all</outputFields> -->
  <outputFields>v</outputFields>
  <outputFields>w</outputFields>
  <outputFields>icell</outputFields>
</fileOptions>
```

### Other sections you'll see in examples

`<turbParams>` (turbulence, used with `-t`), `<vegetationParams>`/`<canopies>` (trees),
`<hrrrInput>`/WRF settings (winds from weather models instead of sensors), `<fires>` (qesFire).

## 6. Reading the terminal output

Here's the real output of the tutorial job with comments:

```
* No CUDA support - CPU Only Computations!     ← CPU-only build (correct for CPU nodes)
* OpenMP is available!                         ← built with OpenMP
Wind Solver:     ON  [Red/Black Solver (CPU)]  ← the parallel solver will run (not "Serial solver")
Output file basename:        buildings         ← from -o; the file will be buildings_windsOut.nc
[!! WARNING !!] Optix not supported ...        ← harmless: a GPU ray-tracing feature we don't use
[QES-WINDS] Consolidating building data...     ← buildings were read. If this line is missing, they weren't!
[QES-WINDS] Defining solid walls... [DONE]
[NetCDFOutput] create new file: buildings_windsOut.nc
[QES-WINDS] Applying Wind Profile...           ← first guess from the sensor(s)
[QES-WINDS] Applying wake behind building parameterization...   ← only when wakeFlag > 0
[Solver]  Running Red/Black CPU Solver ...
[Solver]  Residual after 500 itertations: 0.046600342    ← see below
          elapsed time: 3.10033 s              ← time spent in the solver
QES-Winds Exiting.
```

**The residual** is the biggest change any cell's correction value made in the last sweep. It's
a "how much is this still moving" number. The solver stops when it drops below `<tolerance>` or
when it reaches `<maxIterations>`. Here it hit the 500 limit with the residual still at 0.047, far from
1e-9, so **the answer isn't fully converged**. For real use, raise `maxIterations` (thousands) and
check the residual. For benchmarking we do the opposite on purpose: `tolerance 0` makes every
run do exactly `maxIterations` sweeps, so the timings compare equal amounts of work.

The other `elapsed time` lines time individual setup steps. The solver's time is the one right
after the `Residual` line.

## 7. What is inside the output file

A NetCDF file (`.nc`) is a container for named multi-dimensional arrays, the standard format in
weather and climate science. Look inside without loading everything:

```bash
ncdump -h output/buildings_windsOut.nc                 # header: dimensions, variables, units
python tools/plot_winds.py output/buildings_windsOut.nc --info   # summary + min/max values
```

| name | shape | meaning |
|---|---|---|
| `x`, `y`, `z` | 200 each | cell-center coordinates in m (0.5, 1.5, ... so z = 0.5 is the lowest cell) |
| `t` | 1 | time index (one per snapshot) |
| `u`, `v`, `w` | (t, z, y, x) | wind components in m/s: u = toward east, v = toward north, w = up |
| `icell` | (t, z, y, x) | what kind of cell it is (table below) |

Arrays are indexed `[t, z, y, x]`, so `u[0, 10, 50, 100]` is the east-wind at t = 0, z = 10.5 m, y = 50.5 m, x = 100.5 m.
The stored values are cell-center averages of the solver's face values.

**`icell` values** (from the source files that set them):

| value | meaning | set in |
|---|---|---|
| 0 | inside a building (solid; wind is 0 there) | building setup |
| 1 | open air | default |
| 2 | terrain / ground | `Wall.cpp`, `DTEHeightField.cpp` |
| 3 | upwind cavity (in front of a building) | `UpwindCavity.cpp` |
| 4 | near wake (cavity right behind a building) | `PolygonWake.cpp` |
| 5 | far wake | `PolygonWake.cpp` |
| 6 | street canyon | `StreetCanyon.cpp` |
| 7 / 8 | building / terrain cut-cell (partly solid) | `CutBuilding.cpp`, `DTEHeightField.cpp` |
| 9 | sidewall region | `Sidewall.cpp` |
| 10 | rooftop region | `Rooftop.cpp` |
| 12 | street intersection | `StreetIntersection.cpp` |

A quick sanity check: the tutorial file has 497,200 cells with `icell = 0`, which is exactly
60·60·80 + 60·60·50 + 20·20·40 + 20·20·33, the volumes of the four buildings. The parameterized run
also shows values 3, 4, 5, 6, 9, 10, i.e. the regions where each rule was applied.

## 8. Seeing the results

### A. Quick pictures with Python (works from your VS Code terminal)

```bash
cd ~/QES-project/bench
source .venv/bin/activate
python tools/plot_winds.py tutorial/output/buildings_windsOut.nc --height 10          # top view at 10 m
python tools/plot_winds.py tutorial/output/buildings_windsOut.nc --y 50 --zmax 120    # side view at y = 50 m
# two runs side by side (rules off vs rules on):
python tools/plot_winds.py tutorial/output/buildings_windsOut.nc \
    --compare tutorial/output/buildings_params_windsOut.nc --height 10 \
    --titles "rules off" "rules on" --out tutorial/output/compare_top.png
```

Each command writes a PNG next to the first input file, and you can click it in VS Code's file explorer to view it.
To compare your own runs, pass the files your runs actually produced: each is named `<basename>_windsOut.nc`,
where `<basename>` is what you gave `qesWinds -o`.
In the plots, **color = wind speed**, **white lines = streamlines** (the path air would follow in
that slice, with arrows showing direction), and **grey = building**.

**Top view at 10 m height, without and with the building rules:**

![top view comparison](tutorial/figures/compare_top_z10.png)

What to notice:
- Wind comes from the left (west). Far from buildings it's uniform, about 5 m/s.
- **Left panel (rules off):** air simply splits around each building and rejoins. There are slow
  (dark) zones in front of and behind the buildings, and slight speed-ups at the corners (lighter).
- **Right panel (rules on):** the wake rule creates **recirculation**: closed loops where air
  swirls backward behind and between buildings. The gap between the two big buildings (x ≈ 80–120 m)
  holds a pair of counter-rotating eddies. This is the "street canyon" effect, and it's what traps smoke
  or pollutants in real cities.

**Side view through the two big buildings (y = 50 m):**

![side view comparison](tutorial/figures/compare_side_y50.png)

What to notice:
- Wind speed grows with height (the log profile from the sensor) and speeds up as it squeezes over the rooftops.
- **Rules off:** the air dips into the gaps a little.
- **Rules on:** a big rotating eddy fills the canyon between the buildings, and a long, slow wake zone
  trails behind the 80 m tower and slopes down toward the shorter building.

A caveat for honest interpretation: both runs stopped at 500 iterations without converging (see §6),
so treat fine details as qualitative.

### B. `ncview`: quick interactive browsing (needs a graphical desktop)

`ncview` flips through slices of any variable with a click. It opens a window, so you need a
graphical session. The easiest route is CHPC's **Open OnDemand** web portal
(`https://ondemand.chpc.utah.edu`): Interactive Apps → a Granite desktop, then in its terminal run:

```bash
module load ncview
ncview ~/QES-project/bench/tutorial/output/buildings_params_windsOut.nc
```

Click `u`, `v`, `w` or `icell`. Use the arrows to move through heights (z).

### C. ParaView: real 3D (streamlines, iso-surfaces, the buildings as solids)

ParaView is the standard tool for 3D fields. In an Open OnDemand desktop:

```bash
module load paraview
paraview &
```

Then:
1. **File → Open** the `_windsOut.nc` file. Choose the **NetCDF CF reader**, tick `u`, `v`, `w`, `icell`, and click **Apply**.
2. Buildings: **Filters → Threshold** on `icell` between 0 and 0 → Apply. You now see the four blocks as solids.
3. Wind vectors: select the file again → **Filters → Calculator**, expression `u*iHat+v*jHat+w*kHat`, result name `wind` → Apply.
4. **Filters → Stream Tracer** on `wind` with a "Line" seed placed across the upwind side → Apply.
   Color by `wind` magnitude to see the air snake around and over the buildings.
5. **Filters → Slice** gives the same planes as the Python plots, but you can drag them interactively.

(The OnDemand menu names may differ slightly from these instructions. The ParaView steps are
standard for ParaView 5.x.)

## 9. Experiments to try next

Make a copy of `tutorial/buildings_params.xml`, change one thing, and run and plot it. For example:

| Change | What you should see |
|---|---|
| `<direction> 225 </direction>` (from the southwest) | wakes rotate 45°; the flow hits the corners |
| `<speed> 10 </speed>` | same pattern, twice the speed (the model is nearly linear in speed) |
| `<reciprocal> 0.05 </reciprocal>` (stable, night-time) | weaker winds near the ground, stronger shear |
| add a 5th `<rectangularBuilding>` | new wake; watch how it interacts with the others |
| `<maxIterations> 5000 </maxIterations>` | smaller final residual; compare plots to see what changed |
| `<cellSize> 2 2 2 </cellSize>` + `<domain> 100 100 100 </domain>` | same physical box, 8× fewer cells: faster but blockier |
| terrain: `data/InputFiles/GaussianHill.xml` (uses `data/GISFiles/GaussianHill_200x200.tiff`) | flow over a hill instead of buildings (64 M cells: use a job, ask for ~32 GB) |

For timing experiments, run the same XML with different `--cpus-per-task` / `OMP_NUM_THREADS`
and compare the solver `elapsed time`. `bench/jobs/baseline.sbatch` does this carefully: exclusive node, pinned threads, fixed iteration count.

## 10. The other programs

- **`qesPlume`** reads a winds file and releases thousands of particles (smoke, gas) that get
  carried by the wind and turbulence. It outputs concentrations. Examples: `testCases/*/QES-files/`.
  (Our build script only builds `qesWinds`. Run `make qesPlume` in `QES-Public/build-omp` to build it.)
- **`qesFire`** couples the wind model to a fire-spread model. The fire's position feeds back into
  the winds, and it re-solves the winds as the fire moves. Inputs: `data/InputFiles/fire*.xml`, `RxCADRE*.xml`,
  plus terrain and fuel maps in `data/FireFiles` and `data/GISFiles`. This is how QES would be used
  to predict fire behavior: fast, high-resolution winds over real terrain, updated as the fire burns.
- **`qes`** runs winds and plume together in one program.

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `[ERROR] cudaGetDeviceCount returned 100 -> no CUDA-capable device` | The binary was built with CUDA and the node has no GPU. Use `bench/build.sh` (CPU-only). |
| `Wind Solver: ON [Serial solver (CPU)]` | Built without OpenMP. Use `bench/build.sh`, which sets `-DENABLE_OPENMP=ON`. |
| No "Consolidating building data" line; `icell` is all 1; `Residual after 1 itertations: 0` | Buildings silently ignored: the XML uses the old `<buildings>` tag. Rename it to `<buildingsParams>`. Affected examples: `BuildingTest_4.xml`, `SLC_downtown.xml`, `Seoul_Gangnam_WRF.xml`. |
| `error while loading shared libraries: libnetcdf...` | Modules not loaded in this shell/job: `source .../CHPC/loadmodules_QES.sh; module unload cuda`. |
| Error opening a DEM/shapefile | Paths are relative to the XML's folder; check the file exists (`ls`). Some examples need data not in the repo (e.g., `scratch/Gangnam`). |
| No `_windsOut.nc` file appeared | You forgot `-o <name>`, or ran it in a different directory (look where the job did `cd`). |
| Job stuck in `PD` | `squeue -u $USER` shows the reason. `Resources`/`Priority` = waiting for a free node. |
| Job ended `TIMEOUT` or `OUT_OF_MEMORY` | Raise `--time` / `--mem`. Memory need is roughly 130 bytes × number of cells. |
| `ModuleNotFoundError: xarray` when plotting | Activate the environment: `source ~/QES-project/bench/.venv/bin/activate`. |

## 12. Glossary

- **Cell**: one small cube of the grid. **Domain**: the whole box.
- **u, v, w**: wind speed toward east, north, up (m/s).
- **DEM**: digital elevation model, a terrain height map (GeoTIFF file).
- **Parameterization**: an empirical rule that inserts known flow patterns (wakes etc.) instead of simulating them.
- **SOR / red-black**: the iterative method the solver uses. Red-black colors cells like a 3D checkerboard so all cells of one color can update in parallel.
- **Residual**: how much the solution still changed in the last iteration.
- **NetCDF**: file format for gridded scientific data (`.nc`).
- **Module**: CHPC mechanism to load software into your shell.
- **Slurm / job / partition / QOS**: the scheduler; a request to run something; a group of nodes; a rule set for limits and priority.
- **Login vs compute node**: the shared entry machine vs the machines that run jobs.
- **OpenMP**: CPU multithreading via `#pragma omp` lines in C++. **CUDA**: GPU programming.
