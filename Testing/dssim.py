#!/usr/bin/env python3
"""DSSIM (data SSIM) between reduced-precision QES runs and the original, one z level at a time.

DSSIM is the structural similarity index for floating-point fields of Baker, Pinard and Hammerling
(arXiv:2202.02616), as in NCAR's ldcpy (calc type "ssim_fp"): scale the two 2D slices together to
[0, 1], round to 256 values, then average SSIM over 11 x 11 Gaussian windows (sigma 1.5) with
C1 = C2 = 1e-8. 1 = same structure. The paper's cutoff for "no visible difference" is 0.99919.
ldcpy itself is not needed here, only numpy (and netCDF4 for .nc files).

  python3 dssim.py <folder> [<folder> ...]      every plume run that plume_alt_compare.sh or
                                                plume_compare_fitfloat.sh left there; runs of the same
                                                size and step count are pooled across the folders
  python3 dssim.py <original.nc> <other.nc> ... windsOut, fireOutput or plumeOut files

Reference for a folder: original, or orig-um / orig-umrm where the original did not fit on the GPU.
QES stores float32, so the reference is the original float32 code; there is no float64 run.

Building and terrain cells (icell 0 and 2) are left out. As in ldcpy, a window centred on a fluid
cell next to a building uses only its fluid cells, and windows that cross the domain edge are skipped.

The plume is random from run to run, so two runs of the original do not reach DSSIM 1 either. For a
folder the table therefore starts with original vs original: that is the number to compare with.
"""
import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CUTOFF = 0.99919                  # Baker et al.
HALF = 5                          # 11 x 11 window
C = 1e-8
KERNEL = np.exp(-0.5 * (np.arange(-HALF, HALF + 1) / 1.5) ** 2)
KERNEL /= KERNEL.sum()
PLUME_SHAPE = (69, 49, 20)        # z, y, x boxes in qesPlumeGPU's _c.f32 files
REFERENCES = ("original", "orig-um", "orig-umrm")
SOLID = (0, 2)                    # icell: 0 building, 2 terrain (cut cells hold air, so they stay)


def smooth(a):
    """Gaussian window average, only where the whole window is inside the slice."""
    n = 2 * HALF + 1
    rows = sum(k * a[i:a.shape[0] - n + 1 + i] for i, k in enumerate(KERNEL))
    return sum(k * rows[:, i:a.shape[1] - n + 1 + i] for i, k in enumerate(KERNEL))


def dssim(x, y, valid=None):
    """DSSIM of two 2D slices; NaN if no window fits. valid = cells to use (default: finite in both)."""
    ok = np.isfinite(x) & np.isfinite(y)
    if valid is not None:
        ok &= valid
    if min(x.shape) < 2 * HALF + 1 or not ok[HALF:-HALF, HALF:-HALF].any():
        return np.nan
    x, y = np.where(ok, x, 0.0).astype(np.float64), np.where(ok, y, 0.0).astype(np.float64)
    low = min(x[ok].min(), y[ok].min())
    size = max(x[ok].max(), y[ok].max()) - low
    if size == 0:
        return 1.0                # both slices are the same constant
    x = np.where(ok, np.round((x - low) / size * 255) / 255, 0.0)
    y = np.where(ok, np.round((y - low) / size * 255) / 255, 0.0)

    if ok.all():
        mean = smooth
    else:
        weight = smooth(ok.astype(np.float64))
        weight[weight == 0] = np.nan

        def mean(a):
            return smooth(a) / weight
    mx, my = mean(x), mean(y)
    vx, vy, cov = mean(x * x) - mx * mx, mean(y * y) - my * my, mean(x * y) - mx * my
    ssim = (2 * mx * my + C) / (mx * mx + my * my + C) * (2 * cov + C) / (vx + vy + C)
    return float(ssim[ok[HALF:-HALF, HALF:-HALF]].mean())


def compare_level(x, y, valid):
    """one row of numbers for a pair of 2D slices"""
    ok = np.isfinite(x) if valid is None else valid & np.isfinite(x)
    bad = int(np.count_nonzero(ok & ~np.isfinite(y)))      # NaN/Inf that only the other run has
    use = ok & np.isfinite(y)
    if not use.any():
        return dict(dssim=np.nan, low=np.nan, high=np.nan, max_diff=np.nan, bad=bad)
    diff = np.abs(x[use].astype(np.float64) - y[use])
    return dict(dssim=dssim(x, y, use), low=float(x[use].min()), high=float(x[use].max()),
                max_diff=float(diff.max()), bad=bad)


def summarize(rows):
    """mean and worst DSSIM of a list of level rows; None if no level could be scored"""
    scored = [r for r in rows if np.isfinite(r["dssim"])]
    if not scored:
        return None
    full = max(r["high"] for r in scored) - min(r["low"] for r in scored)
    # DSSIM rescales every level to its own range, so a level that is almost constant is judged on
    # its last digits. "main levels" are the ones that span at least 1% of the whole field's range.
    main = [r for r in scored if r["high"] - r["low"] >= 0.01 * full]
    worst = min(scored, key=lambda r: r["dssim"])
    return dict(mean=np.mean([r["dssim"] for r in scored]), worst=worst, levels=len(scored),
                below=sum(r["dssim"] < CUTOFF for r in scored), n_main=len(main),
                main_mean=np.mean([r["dssim"] for r in main]), main_worst=min(r["dssim"] for r in main),
                main_below=sum(r["dssim"] < CUTOFF for r in main),
                max_diff=max(r["max_diff"] for r in scored), bad=sum(r["bad"] for r in rows))


HEADER = "%9s %9s %-13s %10s %11s %11s %11s" % (
    "mean", "worst", " (at z)", "below cut", "main mean", "main worst", "main below")


def line(s):
    text = "%9.6f %9.6f %-13s %10s %11.6f %11.6f %11s" % (
        s["mean"], s["worst"]["dssim"], " (%g)" % s["worst"]["z"], "%d/%d" % (s["below"], s["levels"]),
        s["main_mean"], s["main_worst"], "%d/%d" % (s["main_below"], s["n_main"]))
    return text + ("   WARNING: %d NaN/Inf cells" % s["bad"] if s["bad"] else "")


# ---- a folder of plume runs ----

def read_plume(path):
    """concentration as (z, y, x), and the z of each level"""
    if path.endswith(".f32"):
        c = np.fromfile(path, dtype=np.float32)
        if c.size != np.prod(PLUME_SHAPE):
            sys.exit("%s: %d values, expected %d (%s boxes)" % (path, c.size, np.prod(PLUME_SHAPE), PLUME_SHAPE))
        return c.reshape(PLUME_SHAPE), 2.0 + 2.0 * np.arange(PLUME_SHAPE[0])
    with open_nc(path) as f:
        return np.asarray(f["c"][-1]), np.asarray(f["z_c"][:])


def steps_of(stem):
    """number of time steps of a run, from the log next to its output ("?" if there is no log)"""
    try:
        with open(stem + ".txt", errors="replace") as f:
            m = re.search(r"cells, (\d+) steps", f.read())
    except OSError:
        m = None
    return m[1] if m else "?"


def compare_folders(folders, only, writer):
    runs = defaultdict(lambda: defaultdict(dict))      # runs[size, steps][version]["t1"] = (c, z)
    empty = []
    for i, folder in enumerate(folders):
        for name in sorted(os.listdir(folder)):
            m = re.fullmatch(r"([^_]+)_(.+?)(?:_t(\d+))?(_c\.f32|_plumeOut\.nc)", name)
            if not m:
                continue
            path = os.path.join(folder, name)
            trial = "t" + (m[3] or "1") + (" of folder %d" % (i + 1) if len(folders) > 1 else "")
            trials = runs[m[1], steps_of(path[:-len(m[4])])][m[2]]
            if trial in trials:
                continue
            c, z = read_plume(path)
            if np.any(np.nan_to_num(c, posinf=0, neginf=0)):
                trials[trial] = (c, z)
            else:                                      # e.g. 300 steps: averaging starts at step 500
                empty.append(path)
    if not runs:
        sys.exit("no *_c.f32 or *_plumeOut.nc files in %s" % ", ".join(folders))
    for path in empty:
        print("ignored, no concentration in it (stopped before the averaging starts?): %s" % path)

    for (size, steps), versions in runs.items():
        versions = {v: trials for v, trials in versions.items() if trials}
        if not versions:
            continue
        print("\n=== %s, %s steps: concentration c ===" % (size, steps))
        ref = next((r for r in REFERENCES if r in versions), None)
        if ref is None:
            print("  skipped: no run of %s to compare with (found: %s)" % (" / ".join(REFERENCES), ", ".join(versions)))
            continue
        fields = {v: trials for v, trials in versions.items() if v == ref or not only or v in only}
        print("  reference: %s, %d run(s). Every run is compared with every reference run; rows average those pairs." % (ref, len(fields[ref])))
        print("  %-12s %5s %s" % ("version", "pairs", HEADER))
        noise = None
        for v in [ref] + [v for v in fields if v != ref]:
            pairs = [(a, b) for a in fields[ref] for b in fields[v] if v != ref or a < b]
            if not pairs:
                print("  %-12s %5d  only one run, so the run-to-run noise is unknown" % (v, 0))
                continue
            per_pair = []
            for a, b in pairs:
                (x, z), (y, _) = fields[ref][a], fields[v][b]
                rows = [dict(compare_level(x[k], y[k], None), z=float(z[k])) for k in range(len(z))]
                per_pair.append(rows)
                for k, r in enumerate(rows):
                    writer.writerow([size, "c", v, "%s %s vs %s" % (ref, a, b), "", k, r["z"], r["dssim"], r["low"], r["high"], r["max_diff"], r["bad"]])
            levels = [dict(dssim=np.mean([p[k]["dssim"] for p in per_pair]), z=per_pair[0][k]["z"],
                           low=min(p[k]["low"] for p in per_pair), high=max(p[k]["high"] for p in per_pair),
                           max_diff=max(p[k]["max_diff"] for p in per_pair), bad=sum(p[k]["bad"] for p in per_pair))
                      for k in range(len(per_pair[0]))]
            s = summarize(levels)
            if s is None:
                print("  %-12s %5d  no level could be scored (all NaN?)" % (v, len(pairs)))
                continue
            text = line(s)
            if v == ref:
                noise = s
                text += "   <- run-to-run noise"
            elif noise:
                text += "   main mean %+.6f vs noise" % (s["main_mean"] - noise["main_mean"])
            print("  %-12s %5d %s" % (v, len(pairs), text))


# ---- NetCDF files ----

def open_nc(path):
    try:
        from netCDF4 import Dataset
    except ImportError:
        sys.exit("reading %s needs netCDF4: python3 -m pip install netCDF4" % path)
    f = Dataset(path)
    f.set_auto_mask(False)
    return f


def pick_times(n, wanted):
    if wanted == "all":
        return list(range(n))
    if wanted == "last":
        return [n - 1]
    return sorted(set(np.linspace(0, n - 1, min(n, int(wanted))).round().astype(int).tolist()))


def compare_files(ref_path, others, names, wanted_times, writer):
    ref = open_nc(ref_path)
    if not names:
        names = [n for n in ("u", "v", "w", "mag", "c") if n in ref.variables]
    if not names:
        sys.exit("%s has none of u, v, w, mag, c: name the variables with --vars" % ref_path)
    print("reference: %s" % ref_path)
    threads = min(8, os.cpu_count() or 1)
    for path in others:
        other = open_nc(path)
        print("\n=== %s ===" % path)
        print("  %-8s %s %11s" % ("variable", HEADER, "max |diff|"))
        for name in names:
            if name not in ref.variables or name not in other.variables:
                print("  %-8s missing in one of the files" % name)
                continue
            a, b = ref[name], other[name]
            if a.shape != b.shape or a.ndim not in (3, 4):
                print("  %-8s skipped: shapes %s and %s (need the same t,z,y,x or t,y,x)" % (name, a.shape, b.shape))
                continue
            if a.shape[0] == 0:
                print("  %-8s skipped: no time steps in the file" % name)
                continue
            times = pick_times(a.shape[0], wanted_times)
            nz = a.shape[1] if a.ndim == 4 else 1
            zname = {"x_c": "z_c"}.get(a.dimensions[-1], "z")
            z = np.asarray(ref[zname][:]) if a.ndim == 4 and zname in ref.variables else np.arange(nz)
            has_mask = "icell" in ref.variables and ref["icell"].shape == a.shape

            def load(t, k):                    # netCDF4 is not thread safe: only the main thread reads
                at = (t, k) if a.ndim == 4 else (t,)
                valid = ~np.isin(np.rint(ref["icell"][at]), SOLID) if has_mask else None
                return np.asarray(a[at]), np.asarray(b[at]), valid

            rows, todo = [], [(t, k) for t in times for k in range(nz)]
            with ThreadPoolExecutor(threads) as pool:
                for i in range(0, len(todo), 4 * threads):         # a few levels in memory at a time
                    part = todo[i:i + 4 * threads]
                    jobs = [pool.submit(compare_level, *load(t, k)) for t, k in part]
                    for (t, k), job in zip(part, jobs):
                        r = dict(job.result(), z=float(z[k]))
                        rows.append(r)
                        writer.writerow([os.path.basename(path), name, "", os.path.basename(ref_path), t, k, r["z"], r["dssim"], r["low"], r["high"], r["max_diff"], r["bad"]])
            s = summarize(rows)
            if s is None:
                print("  %-8s no level could be scored (smaller than 11 x 11, or no fluid cells)" % name)
                continue
            note = "" if a.shape[0] == 1 else "   %d of %d time steps" % (len(times), a.shape[0])
            note += "" if has_mask else "   (no icell: nothing masked)"
            print("  %-8s %s %11.3g%s" % (name, line(s), s["max_diff"], note))
        other.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="folders of plume runs, or the original's .nc file and then the others")
    p.add_argument("--vars", help="variables for .nc files, e.g. u,v,w (default: those of u,v,w,mag,c that exist)")
    p.add_argument("--versions", help="folder: only these versions, e.g. ff-wt16,ff-wt24,bf16")
    p.add_argument("--times", default="10", help="time steps for .nc files: a count (evenly spaced, default 10), all, or last")
    p.add_argument("--csv", default="dssim_levels.csv", help="per-level results (default ./dssim_levels.csv)")
    a = p.parse_args()
    if not (a.times in ("all", "last") or a.times.isdigit() and int(a.times) > 0):
        p.error("--times must be a count, all or last")
    folders = [os.path.isdir(path) for path in a.paths]
    if any(folders) != all(folders) or not folders[0] and len(a.paths) < 2:
        p.error("give folders, or the original's .nc file and at least one other .nc file")

    with open(a.csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "variable", "version", "compared_with", "time", "level", "z", "dssim", "ref_min", "ref_max", "max_abs_diff", "nan_cells"])
        print("DSSIM per z level (1 = same structure). below cut = levels under %g." % CUTOFF)
        print("main = only levels that span at least 1% of the whole field's range; the others are nearly constant,")
        print("and DSSIM stretches each level to its own range, so there it mostly scores noise.")
        if folders[0]:
            compare_folders(a.paths, set(a.versions.split(",")) if a.versions else None, writer)
        else:
            compare_files(a.paths[0], a.paths[1:], a.vars.split(",") if a.vars else None, a.times, writer)
    print("\nevery level: %s" % a.csv)


if __name__ == "__main__":
    main()
