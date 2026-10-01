# Testing an optimization

The loop: **edit → build → submit → read the result.**

## 1. Edit

Change the solver in `QES-Public/src/winds/Solver_CPU_RB.cpp`.

## 2. Build

```bash
~/QES-project/bench/build.sh
```

It should end with `BUILD OK`. If it prints a compiler error, fix it and run it again.
Building on the login node is fine. **Running** is not, so use step 3.

## 3. Submit

```bash
sbatch ~/QES-project/bench/jobs/check.sbatch
```

This runs the original solver and your new build back to back on the same compute node:
the benchmark case, 200 iterations, 96 threads. It then compares their wind fields.
It takes about a minute once the job starts. `squeue -u $USER` shows whether it's still
waiting (`PD`) or running (`R`). When the job disappears from the list, it's done.

To use a different thread count: `sbatch --export=ALL,THREADS=32 ~/QES-project/bench/jobs/check.sbatch`

## 4. Read the result

```bash
cat ~/QES-project/bench/logs/qes-check-<jobid>.out
```

```
baseline  22.19 ms/iter   (200 iterations, residual 0.183208466)
new       18.40 ms/iter   (200 iterations, residual 0.183208466)
--- new vs baseline wind field ---
var               n      ndiff   maxULP  ...
u          74649600          0        0  ...
VERDICT: BITWISE IDENTICAL
```
(The `new` timing above is a made-up example.)

- **Speed:** lower `ms/iter` for `new` means your change is faster.
- **Correctness:**
  - `BITWISE IDENTICAL` means the answer didn't change at all. Reordering or parallelizing work
    (collapse, removing the red/black `if`, fusing loops) should always give this.
  - `DIFFERENT` means the numbers changed. That's expected only if you changed the arithmetic itself
    (e.g. multiplying by a precomputed `1/x` instead of dividing). Otherwise it's a bug.
    The `relL2` column shows how big the difference is.
  - Any line starting with `FATAL` means the run itself failed. The message says which log to read.

If it's faster and correct, commit it:

```bash
cd ~/QES-project && git commit -am "Describe the optimization"
```

## If the baseline binary is missing

`check.sbatch` compares against `bench/bin/qesWinds-baseline`, the original solver. It isn't in git.
To recreate it, build the unmodified code and copy the result:

```bash
cd ~/QES-project
git stash                        # set your changes aside (skip if you have none)
bench/build.sh
mkdir -p bench/bin && cp QES-Public/build-omp/qesWinds/qesWinds bench/bin/qesWinds-baseline
git stash pop                    # bring your changes back
```
