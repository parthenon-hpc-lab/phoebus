#!/usr/bin/env python

# © 2022. Triad National Security, LLC. All rights reserved.  This
# program was produced under U.S. Government contract
# 89233218CNA000001 for Los Alamos National Laboratory (LANL), which
# is operated by Triad National Security, LLC for the U.S.  Department
# of Energy/National Nuclear Security Administration. All rights in
# the program are reserved by Triad National Security, LLC, and the
# U.S. Department of Energy/National Nuclear Security
# Administration. The Government is granted for itself and others
# acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works,
# distribute copies to the public, perform publicly and display
# publicly, and to permit others to do so.

"""This is a python script for plotting 1d simulations that leverages the coords output so
it always gets the geometry correct and plots in x coordinates.
"""

from __future__ import print_function
from argparse import ArgumentParser
import numpy as np
import sys

import matplotlib.pyplot as plt

# Assumes phdf in global python path
try:
    from parthenon_tools.phdf import phdf
except ModuleNotFoundError:
    from phdf import phdf


def get_profile(data, varname, lidx=0):
    """Return (x, q) for a 1d dump as flat arrays sorted in x.

    Blocks are concatenated and sorted, so this works for any block layout,
    including AMR, where the number and order of blocks change between dumps.
    """
    q = data.Get(varname, False)
    if q is None:
        print(f"ERROR: variable {varname} not found in {data.file}!")
        sys.exit(1)

    # Parthenon returns (NB, k, j, i) for scalars and (NB, ncomp, k, j, i) for vectors.
    if q.ndim == 5:
        if not 0 <= lidx < q.shape[1]:
            print(
                f"ERROR: lidx={lidx} out of range for {varname} "
                f"({q.shape[1]} components)"
            )
            sys.exit(1)
        q = q[:, lidx]
    elif lidx != 0:
        print(f"ERROR: {varname} is a scalar; lidx must be 0")
        sys.exit(1)
    q = q[:, 0, 0, :]

    # Use phoebus' coordinate output if present (correct for any geometry), otherwise
    # the mesh cell centers.
    if "g.c.coord" in data.Variables:
        x = data.Get("g.c.coord", False)[:, 1, 0, 0, :]
    else:
        x = data.x

    x = np.asarray(x).ravel()
    q = np.asarray(q).ravel()
    order = np.argsort(x)
    return x[order], q[order]


def plot_dump(
    filename,
    varname,
    savename=None,
    x1bounds=None,
    lidx=0,
    filename0=None,
    log=True,
):

    if savename is not None:
        plt.switch_backend("Agg")

    x, q = get_profile(phdf(filename), varname, lidx)
    overlay_initial = filename0 is not None
    if overlay_initial:
        x0, q0 = get_profile(phdf(filename0), varname, lidx)

    if log:
        with np.errstate(divide="ignore"):
            q = np.log10(np.abs(q))
            if overlay_initial:
                q0 = np.log10(np.abs(q0))

    if x1bounds is None:
        x1bounds = [x.min(), x.max()]

    fig = plt.figure()
    p = fig.add_subplot(111)
    p.plot(x, q, color="r")
    if overlay_initial:
        p.plot(x0, q0, color="k", linestyle="--")

    plt.xlim(x1bounds[0], x1bounds[1])

    label = f"{varname}[{lidx}]" if lidx != 0 else varname
    plt.xlabel(r"$x$")
    plt.ylabel(rf"$\log_{{10}}|${label}$|$" if log else label)

    if savename is None:
        plt.show()
    else:
        plt.savefig(savename, dpi=300, bbox_inches="tight")

    plt.clf()
    plt.cla()
    plt.close()

    return


if __name__ == "__main__":
    parser = ArgumentParser(description="Plot a 1d simulation snapshot.")
    parser.add_argument(
        "--xbounds", type=float, nargs=2, default=None, help="min and max bounds for x"
    )
    parser.add_argument(
        "-s", "--saveprefix", type=str, default="", help="Prefix for file save names"
    )
    parser.add_argument(
        "--linear", action="store_true", help="Use linear, instead of log scale"
    )
    parser.add_argument("-l", "--lidx", type=int, default=0, help="Variable index")
    parser.add_argument("--pdf", action="store_true", help="Save as pdf instead of png")
    parser.add_argument("varname", type=str, help="Variable to plot")
    parser.add_argument(
        "files", type=str, nargs="+", help="Files to take a snapshot of"
    )
    parser.add_argument("--nplot", type=int, default=-1, help="Which file to plot")
    parser.add_argument(
        "--initial", action="store_true", help="Overlay initial condition"
    )
    args = parser.parse_args()

    log = not args.linear
    postfix = ".pdf" if args.pdf else ".png"
    savename = None
    if args.saveprefix != "":
        nplot = args.nplot % len(args.files)
        savename = args.saveprefix + str(nplot).rjust(5, "0") + postfix
    filename0 = None
    if args.initial:
        filename0 = args.files[0]
    plot_dump(
        args.files[args.nplot],
        args.varname,
        savename,
        x1bounds=args.xbounds,
        lidx=args.lidx,
        filename0=filename0,
        log=log,
    )

