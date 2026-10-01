#!/usr/bin/env python3
"""Plot slices of a QES-Winds output file (<name>_windsOut.nc).

Examples (run after `source bench/.venv/bin/activate`):
  # horizontal slice 10 m above ground: wind speed + streamlines, buildings in grey
  python bench/tools/plot_winds.py out_windsOut.nc --height 10
  # vertical slice through y = 50 m (side view, shows flow over/behind buildings)
  python bench/tools/plot_winds.py out_windsOut.nc --y 50
  # side-by-side comparison of two runs at the same slice
  python bench/tools/plot_winds.py a_windsOut.nc --compare b_windsOut.nc --height 10
  # print a text summary of what is in the file
  python bench/tools/plot_winds.py out_windsOut.nc --info
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")  # no display needed on the cluster; write PNG files
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def load(path):
    ds = xr.open_dataset(path).isel(t=0)
    speed = np.sqrt(ds["u"] ** 2 + ds["v"] ** 2 + ds["w"] ** 2)
    solid = ds["icell"] == 0  # icell 0 = inside a building (solid)
    return ds, speed.where(~solid), solid


def draw(ax, ds, speed, solid, args, vmax):
    if args.y is not None:  # vertical x-z slice
        sel = dict(y=args.y, method="nearest")
        x, z = ds["x"].values, ds["z"].values
        sp, sd = speed.sel(**sel), solid.sel(**sel)
        u, w = ds["u"].sel(**sel).where(~sd), ds["w"].sel(**sel).where(~sd)
        zmax = args.zmax or z[-1]
        im = ax.pcolormesh(x, z, sp, cmap="viridis", vmin=0, vmax=vmax, shading="auto")
        ax.contourf(x, z, sd, levels=[0.5, 1.5], colors="0.45")
        ax.streamplot(x, z, u.fillna(0).values, w.fillna(0).values, color="white", linewidth=0.6, density=1.4, arrowsize=0.7)
        ax.set_ylim(0, zmax)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("height z (m)")
        where = f"side view at y = {float(ds['y'].sel(y=args.y, method='nearest')):.1f} m"
    else:  # horizontal x-y slice
        sel = dict(z=args.height, method="nearest")
        x, y = ds["x"].values, ds["y"].values
        sp, sd = speed.sel(**sel), solid.sel(**sel)
        u, v = ds["u"].sel(**sel).where(~sd), ds["v"].sel(**sel).where(~sd)
        im = ax.pcolormesh(x, y, sp, cmap="viridis", vmin=0, vmax=vmax, shading="auto")
        ax.contourf(x, y, sd, levels=[0.5, 1.5], colors="0.45")
        ax.streamplot(x, y, u.fillna(0).values, v.fillna(0).values, color="white", linewidth=0.6, density=1.6, arrowsize=0.7)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)  (east →)")
        ax.set_ylabel("y (m)  (north →)")
        where = f"top view at z = {float(ds['z'].sel(z=args.height, method='nearest')):.1f} m"
    return im, where


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--height", type=float, default=10.0, help="height of horizontal slice in m (default 10)")
    p.add_argument("--y", type=float, help="make a vertical x-z slice at this y (m) instead")
    p.add_argument("--zmax", type=float, help="top of the vertical slice plot (m)")
    p.add_argument("--compare", help="second file to plot side by side")
    p.add_argument("--titles", nargs=2, default=None, help="titles for the two panels")
    p.add_argument("--out", help="output PNG (default derived from file name)")
    p.add_argument("--info", action="store_true", help="print a summary and exit")
    args = p.parse_args()

    for f in [args.file] + ([args.compare] if args.compare else []):
        if not os.path.isfile(f):
            sys.exit(f"No such file: {f}\n(Output files are named <basename>_windsOut.nc, where <basename> is what you passed to qesWinds -o.)")

    if args.info:
        ds, speed, solid = load(args.file)
        print(ds)
        print(f"\ncells inside buildings: {int(solid.sum())} of {solid.size}")
        for v in ["u", "v", "w"]:
            print(f"{v}: min {float(ds[v].min()):.3f}  max {float(ds[v].max()):.3f} m/s")
        print(f"speed: max {float(speed.max()):.3f} m/s")
        return

    files = [args.file] + ([args.compare] if args.compare else [])
    data = [load(f) for f in files]
    vmax = max(float(d[1].max()) for d in data)
    fig, axes = plt.subplots(1, len(files), figsize=(6.2 * len(files), 5.2), squeeze=False, constrained_layout=True)
    for i, (ax, (ds, speed, solid)) in enumerate(zip(axes[0], data)):
        im, where = draw(ax, ds, speed, solid, args, vmax)
        title = args.titles[i] if args.titles else files[i].split("/")[-1]
        ax.set_title(f"{title}\n{where}", fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), label="wind speed (m/s)   grey = building")
    out = args.out or files[0].replace("_windsOut.nc", "") + ("_side.png" if args.y is not None else "_top.png")
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
