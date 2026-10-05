# Visualizing QES-Winds output

How to turn a `<name>_windsOut.nc` file into pictures, what the pictures show, and how far to trust them.
Every command here was run on Granite (2026-10-01), except the two interactive options marked "not tested".

## What you're looking at

`qesWinds -o <name>` writes `<name>_windsOut.nc`. It holds four 3D arrays, one value per grid cell:

| array | meaning |
|---|---|
| `u`, `v`, `w` | wind toward east, north and up, in m/s |
| `icell` | what the cell is: 0 = building, 1 = air, 2 = terrain, 3–12 = regions where a building rule was applied |

Every tool below does the same three things: read those arrays, pick a slice or a 3D view, and map
numbers to colors and lines. None of them changes or re-computes the wind.

## Before you start

Run these on a compute node, not the login node. Start an interactive session:

```bash
salloc -A cs6230 -p granite-guest -q granite-guest -N 1 -c 8 --mem=16G -t 00:30:00
cd ~/QES-project
```

The examples use the tutorial outputs in `bench/tutorial/output/`. If they're missing, recreate them with
`sbatch bench/tutorial/run_buildings.sbatch`.

## 1. Python: slice plots (the quickest)

```bash
source bench/.venv/bin/activate
F=bench/tutorial/output

srun python bench/tools/plot_winds.py $F/buildings_params_windsOut.nc --height 10            # top view at 10 m
srun python bench/tools/plot_winds.py $F/buildings_params_windsOut.nc --y 50 --zmax 120      # side view at y = 50 m
srun python bench/tools/plot_winds.py $F/buildings_windsOut.nc \
     --compare $F/buildings_params_windsOut.nc --height 10 \
     --titles "rules off" "rules on" --out compare.png                                     # two runs side by side
srun python bench/tools/plot_winds.py $F/buildings_params_windsOut.nc --info                 # numbers only, no picture
```

Color is wind speed, white lines are streamlines, grey is building.

![top view, building rules off and on](bench/tutorial/figures/compare_top_z10.png)

## 2. ParaView: 3D views

**As a script, no screen needed:**

```bash
module load paraview/5.7.0
srun xvfb-run -a -s "-screen 0 1600x1000x24" paraview-mesa pvbatch --backend llvmpipe -- \
    bench/tools/pv_render.py bench/tutorial/output/buildings_params_windsOut.nc my3d.png
```

`xvfb-run` (a virtual screen) and `paraview-mesa` (software drawing) are both required. Without them
ParaView crashes trying to open a window. The script draws solid cells (buildings, terrain) and
streamlines at 5, 25 and 50 m, colored by speed.

![3D view of the building case](bench/tutorial/figures/pv_buildings.png)

![3D view of the hill case](bench/tutorial/figures/pv_hill.png)

**Interactively, with the mouse (not tested):** open a desktop through CHPC's Open OnDemand portal, run
`module load paraview/5.7.0; paraview`, then:

1. File → Open the `.nc` file and choose "NetCDF Reader". Set Dimensions to `(z, y, x)`, untick
   "Spherical Coordinates", click Apply.
2. Solids: Filters → Threshold on `icell`, from 0 to 0 (buildings) or 2 to 2 (terrain).
3. Wind vector: Filters → Calculator, result name `wind`, expression `u*iHat+v*jHat+w*kHat`.
4. Streamlines: Filters → Stream Tracer on `wind`, seed type "Line", direction "Both".

These are the same steps `pv_render.py` performs, so the reader settings are known to work.

## 3. MATLAB: slice plot

```bash
module load matlab/R2026a
srun matlab -batch "addpath('bench/tools'); plot_slice('bench/tutorial/output/buildings_params_windsOut.nc', 10, 'slice.png')"
```

Arguments: file, height in meters, output image. In MATLAB the arrays are indexed `(x, y, z, t)`, the
reverse of Python's `[t, z, y, x]`.

![MATLAB slice](bench/tutorial/figures/matlab_buildings_z10.png)

## 4. ncview: click-through browsing (not tested)

Needs a graphical desktop (Open OnDemand): `module load ncview; ncview file.nc`, then click a variable
and step through heights.

## What doesn't work: `qesWinds -m`

`-m` is meant to write the terrain as a 3D mesh (`<name>_terrainOut.obj`). In QES v2.3.1 the file is
unusable: the points are right, but every triangle in it is the same triangle (a bug in `outputOBJ`,
`src/winds/DTEHeightField.cpp`). Draw terrain from `icell = 2` instead, as `pv_render.py` does.

## How accurate are the pictures?

**The colors are exact.** Each colored square in a slice plot is one grid cell showing the value stored in
the file. Nothing is smoothed or interpolated.

**The rest is approximate, in ways worth knowing:**

- **Slice position snaps to the nearest cell center.** Cell centers sit at 0.5, 1.5, 2.5 … m, so asking for
  10 m gives 10.5 m in Python and 9.5 m in MATLAB (10 is exactly halfway and they break the tie differently).
  The plot title shows the height actually used.
- **Streamlines in 2D slices ignore the third direction.** A top view traces lines from `u` and `v` only, as if
  air never moved up or down. Near buildings, where air rises and sinks, real paths leave the slice. Read
  them as "flow direction within this plane".
- **3D streamlines depend on where they start.** ParaView traces true 3D paths, but only from the seed
  lines you choose, and it interpolates between cell centers. Areas with no lines aren't calm; nothing
  was seeded there.
- **Solids in ParaView are half a cell too small**, because it draws from cell centers. Terrain appears
  as steps, and partly-solid "cut" cells (`icell` 7 or 8) aren't drawn as solid.
- **Each picture has its own color scale** unless you use `--compare`, which puts both panels on one scale.
  Two separate pictures can look different only because their scales differ.
- **Stored values are cell averages.** QES computes wind on cell faces and writes the average at each cell
  center, so the sharpest jumps are slightly softened in the file itself.

**A picture is only as good as the run behind it.** The tutorial runs stop at 500 iterations with the
solver still changing (residual 0.04, target 1e-9), and QES is a simplified wind model to begin with.
The pictures show faithfully what QES computed, not what the wind would really do.

## Can pictures compare an optimized run with the original?

**For catching gross mistakes, yes. For proving correctness, no.**

- A correct optimization changes the result by nothing at all, or by about one part in a million.
  Neither is visible: two correct runs produce pictures that look identical.
- So "the pictures match" doesn't show the optimization is right. A bug that shifts values by 0.1% would
  also look identical.
- Use the number-by-number check for that: `bench/tools/ncdiff_fields a.nc b.nc`, which
  `bench/jobs/check.sbatch` runs for you (see `RUN.md`). It reports `BITWISE IDENTICAL`, or how large the
  difference is.
- Pictures do help when something is badly wrong. A side-by-side view (`--compare`) shows at a glance if
  the field is garbage, mirrored, or missing a region, and where the problem is.
- `check.sbatch` deletes its two 1.2 GB output files when it finishes, so to look at a benchmark run you'd
  need to keep them. The benchmark case is also flat ground with no buildings, so its picture is plain.
  The building tutorial case is a better visual test.
