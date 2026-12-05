"""Shared settings for the experiment scripts.

Every script writes raw numbers to results/data and figures to
results/figures. Pass --quick for a fast smoke run with small ensembles.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# --quick runs are smoke tests: keep them away from the published results
_OUT = os.path.join(ROOT, "results", "quick") if "--quick" in sys.argv else os.path.join(ROOT, "results")
DATA = os.path.join(_OUT, "data")
FIGS = os.path.join(_OUT, "figures")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

# Species colours: first three slots of a CVD-validated categorical palette
COLORS = {"rock": "#257de0", "paper": "#f47230", "scissors": "#00b894"}
SPC = [COLORS["rock"], COLORS["paper"], COLORS["scissors"]]
NAMES = ["rock", "paper", "scissors"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

# The headline asymmetric case of the paper: rock must hit head-on,
# paper can hit anywhere, scissors needs a half-plane.
ASYM_ANGLES = (math.pi / 6, math.pi, math.pi / 2)
SYM_ANGLES = (math.pi, math.pi, math.pi)
PACKING = 0.10


def parse(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--quick", action="store_true", help="small fast run")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    return ap.parse_args()


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2.0,
        "legend.frameon": False, "axes.titleweight": "bold",
        "axes.titlesize": 11, "font.family": "DejaVu Sans",
    })


def save_json(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(os.path.join(DATA, name), "w") as f:
        json.dump(obj, f, indent=1, default=conv)


def equal_counts(N):
    n0 = np.array([N // 3] * 3)
    n0[: N - n0.sum()] += 1
    return n0


def counts_at(x, N):
    """Integer counts closest to fractions x summing to N."""
    n = np.floor(np.asarray(x) * N).astype(int)
    r = N - n.sum()
    order = np.argsort(-(np.asarray(x) * N - n))
    n[order[:r]] += 1
    return n


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        print(f"  done in {time.time() - self.t:.1f}s", flush=True)
