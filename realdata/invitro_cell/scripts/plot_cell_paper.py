"""Paper-style figures for the first real-data application.

Two PDFs, matching the VHB figure style:

* realdata1_mechanism.pdf       -- fitted reaction f(u) vs the logistic drift;
* realdata1_density_evolution.pdf -- density profiles at t = 12, 24, 48 h for
  one held-out well, experiment vs SemiPDE vs the logistic benchmark.

Run from the repository root:
    python -I scripts/plot_cell_paper.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from semipde.model import ProfilingModel
from semipde.realdata import (STATE_SCALE, LogisticCell, cell_case, cell_split)

ROOT = os.environ.get("CELL_RUNS", "runs/realdata_cell")
OUT = os.environ.get("CELL_OUT", "pic")

PRIMARY = "#0072B2"      # SemiPDE, linear
SECOND = "#009E73"       # SemiPDE, porous
BENCH = "#E69F00"        # logistic benchmark
BLACK = "#111111"

K_PHYS = 1.7e-3          # nominal carrying capacity, cells / um^2
X_LO, X_HI = 0.2, 1.5    # mechanism window in 1e-3 cells / um^2


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.5, width=0.8, length=3)
    ax.grid(True, color="0.9", linewidth=0.6)


def load_ours(variant):
    spec, config = cell_case(variant=variant, ode_step=0.25,
                             init="gaussian_zero_out")
    model = ProfilingModel(spec, config, seed=0)
    model.load_state_dict(torch.load(
        os.path.join(ROOT, f"{variant}_ours_model.pt"),
        map_location="cpu", weights_only=True))
    model.eval()
    return spec, config, model


def logistic_params(variant):
    with open(os.path.join(ROOT, f"{variant}.json")) as f:
        d = json.load(f)["logistic"]["theta"]
    return float(d["D"]), float(d["lamda"])


def mechanism(model, config, values):
    nx = config.grid.shape[0]
    u = torch.as_tensor(values, dtype=torch.float64).view(-1, 1, 1)
    u = u.expand(-1, 1, nx).clone()
    z = torch.zeros(u.shape[0], dtype=torch.float64)
    with torch.no_grad():
        return model.mechanism(u, z)[:, 0, 0].numpy()


def plot_mechanism():
    fig, ax = plt.subplots(figsize=(4.0, 3.25), constrained_layout=True)
    x = np.linspace(X_LO, X_HI, 401)
    u_phys = x * 1e-3
    for variant, color, idx in (("linear", PRIMARY, "1"),
                                ("porous", SECOND, "2")):
        _, config, model = load_ours(variant)
        f_phys = mechanism(model, config, x) * 1e-3
        _, lam = logistic_params(variant)
        log_phys = lam * u_phys * (1.0 - u_phys / K_PHYS)
        ax.plot(x, f_phys * 1e5, color=color, lw=2.0,
                label=f"SemiPDE {idx}")
        ls = (0, (4, 3)) if idx == "1" else (3.5, (4, 3))
        ax.plot(x, log_phys * 1e5, color=color, lw=1.8, ls=ls,
                label=f"Benchmark {idx}")
    ax.set_xlim(X_LO, X_HI)
    ax.set_ylim(0.0, 3.0)
    ax.set_xlabel(r"density $u$ ($10^{-3}$ cells $\mu$m$^{-2}$)", fontsize=9)
    ax.set_ylabel(r"reaction $f(u)$ ($10^{-5}$ cells $\mu$m$^{-2}$ h$^{-1}$)",
                  fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=7.4, ncol=1)
    style(ax)
    fig.savefig(os.path.join(OUT, "realdata1_mechanism.pdf"))
    fig.savefig(os.path.join(OUT, "realdata1_mechanism.png"), dpi=220)
    plt.close(fig)


def predict_density(variant, curve_index=0):
    spec, config, model = load_ours(variant)
    split = cell_split()
    init = split.test.initial[curve_index:curve_index + 1]
    t = split.test.t
    z = split.test.z[curve_index:curve_index + 1]
    with torch.no_grad():
        ours = model(init, t, z)[0, :, 0].numpy() * 1e-3

    D, lam = logistic_params(variant)
    lspec = LogisticCell(spec.grid, variant=variant, scale=STATE_SCALE)
    lmodel = ProfilingModel(lspec, config, use_f=False, seed=0)
    with torch.no_grad():
        lmodel.theta["D"].fill_(D)
        lmodel.theta["lamda"].fill_(lam)
        logi = lmodel(init, t, z)[0, :, 0].numpy() * 1e-3

    data = split.test.states[curve_index, :, 0].numpy() * 1e-3
    x = spec.grid.mesh()[0] * 50.0
    return x, data, ours, logi


def plot_density():
    x, data, ours, logi = predict_density("linear")
    times = [12, 24, 48]
    idx = [1, 2, 4]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9),
                             sharey=True, constrained_layout=True)
    ymax = max(data.max(), ours.max(), logi.max()) * 1e3 * 1.08
    for ax, t, i in zip(axes, times, idx):
        ax.plot(x, data[i] * 1e3, "o", color=BLACK, ms=4.0, mec="white",
                mew=0.5, label="Experiment", zorder=3)
        if i > 0:
            ax.plot(x, ours[i] * 1e3, color=PRIMARY, lw=2.0,
                    label="SemiPDE 1")
            ax.plot(x, logi[i] * 1e3, color=BENCH, lw=1.8, ls="--",
                    label="Benchmark 1")
        ax.set_title(f"$t = {t}$ h", fontsize=9.5)
        ax.set_xlim(0, 1900)
        ax.set_ylim(0, ymax)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=9)
        style(ax)
    axes[0].set_ylabel(r"density $u$ ($10^{-3}$ cells $\mu$m$^{-2}$)",
                       fontsize=9)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper center", ncol=3,
                   frameon=False, fontsize=7.0, handlelength=1.5,
                   columnspacing=1.1)
    fig.savefig(os.path.join(OUT, "realdata1_density_evolution.pdf"))
    fig.savefig(os.path.join(OUT, "realdata1_density_evolution.png"), dpi=220)
    plt.close(fig)


def plot_combined():
    """One paper figure: (a) mechanism, (b) density at t=12,24,48 h."""
    fig, axes = plt.subplots(
        1, 4, figsize=(9.6, 2.9), sharey=False, constrained_layout=True,
        gridspec_kw={"width_ratios": [1.15, 1.0, 1.0, 1.0]})

    # (a) reaction mechanism
    ax = axes[0]
    x = np.linspace(X_LO, X_HI, 401)
    u_phys = x * 1e-3
    for variant, color, idx in (("linear", PRIMARY, "1"),
                                ("porous", SECOND, "2")):
        _, config, model = load_ours(variant)
        f_phys = mechanism(model, config, x) * 1e-3
        _, lam = logistic_params(variant)
        log_phys = lam * u_phys * (1.0 - u_phys / K_PHYS)
        ax.plot(x, f_phys * 1e5, color=color, lw=2.0,
                label=f"SemiPDE {idx}")
        ls = (0, (4, 3)) if idx == "1" else (3.5, (4, 3))
        ax.plot(x, log_phys * 1e5, color=color, lw=1.8, ls=ls,
                label=f"Benchmark {idx}")
    ax.set_xlim(X_LO, X_HI)
    ax.set_ylim(0.0, 3.0)
    ax.set_title("(a) Reaction mechanism", fontsize=9.5)
    ax.set_xlabel(r"density $u$ ($10^{-3}$ cells $\mu$m$^{-2}$)", fontsize=9)
    ax.set_ylabel(r"$f(u)$ ($10^{-5}$ cells $\mu$m$^{-2}$ h$^{-1}$)",
                  fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=6.8)
    style(ax)

    # (b) density evolution
    x, data, ours, logi = predict_density("linear")
    times = [12, 24, 48]
    idx = [1, 2, 4]
    ymax = max(data.max(), ours.max(), logi.max()) * 1e3 * 1.08
    for ax, t, i in zip(axes[1:], times, idx):
        ax.plot(x, data[i] * 1e3, "o", color=BLACK, ms=3.6, mec="white",
                mew=0.5, label="Experiment", zorder=3)
        if i > 0:
            ax.plot(x, ours[i] * 1e3, color=PRIMARY, lw=2.0,
                    label="SemiPDE 1")
            ax.plot(x, logi[i] * 1e3, color=BENCH, lw=1.8, ls="--",
                    label="Benchmark 1")
        ax.set_title(f"$t = {t}$ h", fontsize=9.5)
        ax.set_xlim(0, 1900)
        ax.set_ylim(0, ymax)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=9)
        style(ax)
        if ax is not axes[1]:
            ax.tick_params(labelleft=False)
    axes[1].text(-0.18, 1.16, "(b)", transform=axes[1].transAxes,
                 fontsize=9.5, va="top")
    axes[1].set_ylabel(r"density $u$ ($10^{-3}$ cells $\mu$m$^{-2}$)",
                       fontsize=9)
    handles, labels = axes[2].get_legend_handles_labels()
    axes[2].legend(handles, labels, loc="upper left", frameon=False,
                   fontsize=6.8)

    fig.savefig(os.path.join(OUT, "realdata1_paper.pdf"))
    fig.savefig(os.path.join(OUT, "realdata1_paper.png"), dpi=220)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    plot_mechanism()
    plot_density()
    plot_combined()
    print("wrote", os.path.join(OUT, "realdata1_mechanism.pdf"))
    print("wrote", os.path.join(OUT, "realdata1_density_evolution.pdf"))
    print("wrote", os.path.join(OUT, "realdata1_paper.pdf"))


if __name__ == "__main__":
    main()
