import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jax import numpy as jnp

from experiment import HERE, Evaluation, setup

# Figures from the result files of experiment.py (pdf and png in plots/).
# usage: python plots.py tau results.jsonl name            error at T over the time step, one line per eps
#        python plots.py lines results.jsonl name key      error over t, one line per value of config[key]
#        python plots.py scaling results.jsonl name key    error at T and runtime over config[key]
#        python plots.py solution results.jsonl name [line]             p over time, for the median test parameter
#        python plots.py parameters results.jsonl name [line] [frame]   p at one time, for three test parameters
#        python plots.py sections results.jsonl name [line] [frame]     p at one point as a function of every a_j
#        python plots.py family results.jsonl name [line] [last frame]  p over time for a = -1, 0, 1 (m = 1)
#        python plots.py weight results.jsonl name                      error and trace over the boundary weight beta
#        python plots.py adaptive results.jsonl name full.jsonl [t]     evolved parameters and defect over t, error over
#                                                                       runtime, compared with the runs in full.jsonl
#        python plots.py size name runs.jsonl [...]                     error and evolved parameters over t for the
#                                                                       runs of several files, one color per network
#        python plots.py pool name runs.jsonl [...]                     error and defect over t: networks of different
#                                                                       size with the same limit for the evolved ones
#        python plots.py corner corner.jsonl name corner_extension.json boundary defects at a corner, see corner.py
#        python plots.py corner_defects name                               the errors caused by these defects
#        python plots.py corner_network runs.jsonl name [width] [angle]    solution and errors of corner_network.py
#        python plots.py corner_error name runs.jsonl [...]                errors of these runs over t
#        python plots.py corner_split runs.jsonl name [width] [angle]      errors of p and v at the final time
#        python plots.py corner_runs runs.jsonl                            solution and errors of every run (corner_runs/)
#        python plots.py corner_plateau runs.jsonl name                    what limits the H1(Gamma) error at the corner
#        python plots.py corner_convergence runs.jsonl name [more.jsonl]   error over the time step and over eps
#        python plots.py corner_convergence runs.jsonl name [more.jsonl] t=0.6   the same at t = 0.6
#        python plots.py corner_convergence runs.jsonl name [more.jsonl] main=full   lines: full Gauss-Newton (or main=gn5, gn10)
#        python plots.py semilinear_gn5 runs.jsonl name                    the same for the semilinear equation (semilinear_corner.py)
#        python plots.py parametrizations runs.jsonl name                  L2(Gamma) against H1(Gamma) for all parametrizations in this file
#        python plots.py norms_convergence runs.jsonl name                 error over the time step for the best of them
#        python plots.py defects runs.jsonl name [more.jsonl]              errors over the accumulated defects of all runs, both norms
#        python plots.py corner_errors runs.jsonl name [net] [N]           p over time and the errors with L2(Gamma) and H1(Gamma) of one parametrization
#        python plots.py centers runs.jsonl name                           learned centre of the coordinates over t, random start
#        python plots.py traces traces.jsonl name                          error from the boundary values over norms of int p dt on Gamma
#        python plots.py accumulated_trace runs.jsonl name [more.jsonl]    int p dt along both walls

FOLDER = os.path.join(HERE, "plots")
INK, MUTED = "#191919", "#666666"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]


def style():
    plt.rcParams.update({"text.usetex": shutil.which("latex") is not None, "font.family": "serif", "font.size": 13, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"})


def sequential(n):
    # light to dark blue for ordered quantities
    return [plt.cm.Blues(v) for v in (np.linspace(0.4, 1.0, n) if n > 1 else [0.8])]


def save(fig, name):
    os.makedirs(FOLDER, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FOLDER, f"{name}.{ext}"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(os.path.join(FOLDER, name + ".png"))


def load(file):
    return [json.loads(line) for line in open(file)]


def power(eps):
    k = int(round(np.log10(eps)))
    f = eps / 10.0 ** k
    return rf"10^{{{k}}}" if abs(f - 1) < 1e-6 else rf"{f:g}\cdot 10^{{{k}}}"


def grid(ax):
    ax.grid(True, which="major", color="0.9", lw=0.7)
    ax.set_axisbelow(True)


def tau_plot(file, name):
    runs = load(file)
    groups = sorted({(r["config"].get("alpha", 1), r["config"]["eps"]) for r in runs}, reverse=True)
    both = len({alpha for alpha, _ in groups}) > 1
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for alpha, eps in groups:
        # the same shade and marker for an eps in all figures: 1e-1 (light) ... 1e-5 (dark); alpha = 0 in orange
        i = int(np.clip(round(-np.log10(eps)) - 1, 0, 4))
        color = sequential(5)[i] if alpha == 1 else SLOTS[1]
        pts = sorted((r["t"][-1] / r["config"]["N"], r["error"][-1]) for r in runs
                     if (r["config"].get("alpha", 1), r["config"]["eps"]) == (alpha, eps))
        pts = np.array([p for p in pts if np.isfinite(p[1])])
        label = rf"$\varepsilon = {power(eps)}$" + (rf", $\alpha = {alpha:g}$" if both else "")
        ax.loglog(pts[:, 0], pts[:, 1], marker=MARKERS[i], ms=7, lw=2, color=color, label=label)
    # the implicit midpoint rule without parametrization (spectral elements in space), for 8 of the test parameters
    c, domain, speed, psi0, p0, _, _ = setup(runs[0]["config"])
    ev, Ns = Evaluation(domain, speed, psi0, p0, runs[0]["t"], c["K"]), sorted({r["config"]["N"] for r in runs})
    exact, errors = ev.u[-1, :8], []
    for N in Ns:
        u = ev.reference.solve_midpoint(ev.a[:, :8], c["T"], N, c["frames"])[-1]
        errors.append(np.sqrt(np.mean(ev.reference.norms(u - exact) ** 2) / np.mean(ev.reference.norms(exact) ** 2)))
    taus = c["T"] / np.array(Ns)
    ax.loglog(taus, errors, "--", lw=1.4, color=INK, label="midpoint rule without network")
    ax.loglog(taus, 0.5 * errors[-1] * (taus / taus[-1]) ** 2, ":", lw=1.2, color=MUTED, label=r"$\mathcal{O}(h^2)$")
    ax.set_xticks(taus, [f"$T/{N}$" for N in Ns])
    ax.minorticks_off()
    ax.set_xlabel(r"step size $h$")
    ax.set_ylabel(r"relative $L^2(\Omega\times\mathcal{A})$ error at $T$")
    grid(ax)
    ax.legend(fontsize=11, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, name)


def lines_plot(file, name, key):
    runs = load(file)
    values = list(dict.fromkeys(str(r["config"].get(key)) for r in runs))
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    numeric = all(isinstance(r["config"].get(key), (int, float)) for r in runs)
    colors = sequential(len(values)) if numeric else SLOTS
    for i, v in enumerate(values):
        r = [r for r in runs if str(r["config"].get(key)) == v][-1]
        ax.semilogy(r["t"], r["error"], marker=MARKERS[i], ms=7, lw=2, color=colors[i],
                    label=f"{key} = {v}".replace("_", r"\_"))
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"relative $L^2(\Omega\times\mathcal{A})$ error")
    grid(ax)
    ax.legend(fontsize=11)
    save(fig, name)


def scaling_plot(file, name, key):
    labels = {"m": "number of coefficient parameters $m$", "width": "network width", "n_params": "network parameters $n$"}
    runs = [r for r in load(file) if np.isfinite(r["error"][-1])]
    value = lambda r: r.get(key, r["config"].get(key))
    runs = sorted(runs, key=value)
    x = [value(r) for r in runs]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].semilogy(x, [r["error"][-1] for r in runs], "o-", color=SLOTS[0], lw=2, ms=8, label="root mean square over $a$")
    axes[0].semilogy(x, [r["error_max"][-1] for r in runs], "s--", color=SLOTS[1], lw=2, ms=7, label="worst test $a$")
    axes[0].set_ylabel(r"relative $L^2(\Omega)$ error at $T$")
    axes[0].legend(fontsize=11)
    axes[1].plot(x, [r["runtime"] / 60 for r in runs], "o-", color=SLOTS[0], lw=2, ms=8)
    axes[1].set_ylabel("time integration [min]")
    axes[1].set_ylim(0)
    for ax in axes:
        ax.set_xlabel(labels.get(key, key))
        grid(ax)
    fig.tight_layout()
    save(fig, name)


def solution_plot(file, name, index=-1):
    # rows: test parameter with the median error; p of the reference, the network and the difference over the frames
    r = load(file)[index]
    c, domain, speed, psi0, p0, network, _ = setup(r["config"])
    frames = np.load(r["frames_file"])
    ev = Evaluation(domain, speed, psi0, p0, r["t"], c["K"])
    e = np.array([np.mean([ev.reference.norms(ev.network_values(network, frames[f], ev.a[:, k]) - ev.u[f, k])
                           for f in (len(frames) - 1,)]) for k in range(ev.a.shape[1])])
    k = int(np.argsort(e)[len(e) // 2])
    X, Y = ev.reference.x.reshape(2, *ev.reference.shape)
    outline = domain.outline()
    shown = list(range(len(frames)))
    fig, axes = plt.subplots(3, len(shown) + 1, figsize=(2.9 * (len(shown) + 1), 8.2), constrained_layout=True)
    speed_values = np.asarray(speed(jnp.array(ev.reference.x), jnp.repeat(jnp.array(ev.a[:, k:k + 1]), X.size, axis=1)))
    for row, label in enumerate(["reference", "network", "difference"]):
        fields = []
        for f in shown:
            un = ev.network_values(network, frames[f], ev.a[:, k])[:, 0]
            ur = ev.u[f, k, :, 0]
            fields.append({"reference": ur, "network": un, "difference": un - ur}[label])
        vmax = max(np.abs(v).max() for v in fields) if label == "difference" else np.abs(ev.u[:, k, :, 0]).max() * 0.7
        for j, (f, v) in enumerate(zip(shown, fields)):
            ax = axes[row, j + 1]
            im = ax.pcolormesh(X, Y, v.reshape(X.shape), cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="gouraud",
                               rasterized=True)
            ax.plot(*outline, color=MUTED, lw=1)
            if row == 0:
                ax.set_title(f"$t = {r['t'][f]:g}$")
        fig.colorbar(im, ax=axes[row, 1:], shrink=0.85, pad=0.01)
        axes[row, 1].set_ylabel({"reference": "$p$, reference", "network": r"$p$, network $\Phi(\theta)$",
                                 "difference": "difference"}[label])
    im = axes[0, 0].pcolormesh(X, Y, speed_values.reshape(X.shape), cmap="Blues", shading="gouraud", rasterized=True)
    axes[0, 0].plot(*outline, color=MUTED, lw=1)
    axes[0, 0].set_title("$c(x; a)$")
    fig.colorbar(im, ax=axes[0, 0], location="bottom", shrink=0.8)
    for ax in axes.ravel():
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[1:, 0]:
        ax.axis("off")
    axes[1, 0].text(0.0, 0.9, f"$m = {c['m']}$, $n = {network.n_params}$\n$N = {c['N']}$, "
                    rf"$\varepsilon = {power(c['eps'])}$" "\nrel. error over all $a$:\n"
                    + "\n".join(f"$t={t:g}$: {100 * v:.2f}" + r"\,\%" for t, v in zip(r["t"], r["error"])),
                    va="top", transform=axes[1, 0].transAxes, fontsize=12)
    save(fig, name)


def _load_run(file, index):
    r = load(file)[index]
    c, domain, speed, psi0, p0, network, _ = setup(r["config"])
    return r, c, domain, speed, network, np.load(r["frames_file"]), Evaluation(domain, speed, psi0, p0, r["t"], c["K"])


def _clean(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def parameters_plot(file, name, index=-1, frame=-1, rows=3):
    # the same network evaluated at several test parameters a (quartiles of the error over the test set): wave speed,
    # p of the reference and of the network, and the difference, at one time
    r, c, domain, speed, network, frames, ev = _load_run(file, index)
    X, Y = ev.reference.x.reshape(2, *ev.reference.shape)
    u = ev.u[frame]
    un = np.stack([ev.network_values(network, frames[frame], ev.a[:, k]) for k in range(u.shape[0])])
    errors = ev.reference.norms(un - u) / ev.reference.norms(u)
    order = np.argsort(errors)
    chosen = [int(order[i]) for i in np.linspace(0, len(order) - 1, rows).round().astype(int)]
    N = X.size
    speeds = [np.asarray(speed(jnp.array(ev.reference.x), jnp.repeat(jnp.array(ev.a[:, k:k + 1]), N, axis=1)))
              for k in chosen]
    spread = max(np.abs(v - 1).max() for v in speeds)
    vmax, dmax = np.abs(u[chosen, :, 0]).max() * 0.8, max(np.abs(un[k, :, 0] - u[k, :, 0]).max() for k in chosen)
    fig, axes = plt.subplots(rows, 4, figsize=(12, 2.9 * rows), constrained_layout=True)
    for i, (k, cv) in enumerate(zip(chosen, speeds)):
        panels = [(cv, "PuOr_r", 1 - spread, 1 + spread), (u[k, :, 0], "RdBu_r", -vmax, vmax),
                  (un[k, :, 0], "RdBu_r", -vmax, vmax), (un[k, :, 0] - u[k, :, 0], "RdBu_r", -dmax, dmax)]
        for j, (v, cmap, lo, hi) in enumerate(panels):
            ax = axes[i, j]
            im = ax.pcolormesh(X, Y, v.reshape(X.shape), cmap=cmap, vmin=lo, vmax=hi, shading="gouraud", rasterized=True)
            ax.plot(*domain.outline(), color=MUTED, lw=1)
            _clean(ax)
            if i == 0:
                ax.set_title(["$c(x; a)$", "$p$, reference", r"$p$, network $\Phi(\theta)[x, a]$", "difference"][j])
            if i == rows - 1:
                fig.colorbar(im, ax=axes[:, j], location="bottom", shrink=0.8, pad=0.02)
        axes[i, 0].set_ylabel(["smallest", "median", "largest"][i] + f" error: {100 * errors[k]:.1f}" + r"\,\%" if rows == 3
                              else f"{100 * errors[k]:.1f}" + r"\,\%", fontsize=12)
    save(fig, name)


def sections_plot(file, name, index=-1, frame=-1):
    # p at a fixed point and time as a function of one a_j (the others are 0): network (lines), reference (markers)
    r, c, domain, speed, network, frames, ev = _load_run(file, index)
    t, m, grid_a, marks = r["t"][frame], c["m"], np.linspace(-1, 1, 81), np.linspace(-1, 1, 11)
    sweep = lambda j, v: np.eye(m)[:, j:j + 1] * v[None]
    refs = [ev.reference.solve(sweep(j, marks), [t])[0, :, :, 0] for j in range(m)]
    spread = np.sqrt(sum(np.var(v, axis=0) for v in refs))
    i = int(np.argmax(spread))  # the point with the strongest dependence on a
    x = ev.reference.x[:, i]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for j in range(m):
        z = jnp.array(np.concatenate([np.repeat(x[:, None], len(grid_a), axis=1), sweep(j, grid_a)]))
        ax.plot(grid_a, np.asarray(network.values(frames[frame], z)[0])[:, 0], lw=2, color=SLOTS[j])
        ax.plot(marks, refs[j][:, i], ls="", marker=MARKERS[j], ms=8, color=SLOTS[j], mec="white", mew=0.8)
        ax.plot([], [], "-", marker=MARKERS[j], ms=8, mec="white", color=SLOTS[j], label=f"$a_{{{j + 1}}}$")
    ax.set_xlabel("$a_j$ (the other parameters are $0$)")
    ax.set_ylabel(f"$p(x, t; a)$ at $x = ({x[0]:.2f}, {x[1]:.2f})$, $t = {t:g}$")
    ax.set_title("lines: network, markers: reference", fontsize=12, color=MUTED)
    grid(ax)
    ax.legend(fontsize=12)
    save(fig, name)


def family_plot(file, name, index=-1, last=None):
    # m = 1: wave speed and p of the one network for a = -1, 0, 1 over the frames (up to the frame `last`), with the
    # relative error in every panel
    r, c, domain, speed, network, frames, ev = _load_run(file, index)
    frames = frames if last is None else frames[:last + 1]
    X, Y = ev.reference.x.reshape(2, *ev.reference.shape)
    values = np.array([[-1.0, 0.0, 1.0]])
    reference = ev.reference.solve(values, r["t"][:len(frames)])
    shown = range(1, len(frames))
    fig, axes = plt.subplots(3, len(shown) + 1, figsize=(2.5 * (len(shown) + 1), 7.0), constrained_layout=True)
    vmax = 0.8 * np.abs(reference[1:, :, :, 0]).max()
    for i, a in enumerate(values[0]):
        cv = np.asarray(speed(jnp.array(ev.reference.x), jnp.full((1, X.size), a)))
        im_c = axes[i, 0].pcolormesh(X, Y, cv.reshape(X.shape), cmap="PuOr_r", vmin=1 - c["a_max"], vmax=1 + c["a_max"],
                                     shading="gouraud", rasterized=True)
        axes[i, 0].set_ylabel(f"$a = {a:g}$")
        for j, f in enumerate(shown):
            un, ur = ev.network_values(network, frames[f], values[:, i]), reference[f, i]
            im = axes[i, j + 1].pcolormesh(X, Y, un[:, 0].reshape(X.shape), cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                                           shading="gouraud", rasterized=True)
            error = ev.reference.norms((un - ur)[None])[0] / ev.reference.norms(ur[None])[0]
            axes[i, j + 1].text(0.5, 0.06, f"{100 * error:.1f}" + r"\,\%", ha="center", fontsize=12, color=MUTED,
                                transform=axes[i, j + 1].transAxes)
            if i == 0:
                axes[i, j + 1].set_title(f"$t = {r['t'][f]:g}$")
    axes[0, 0].set_title("$c(x; a)$")
    fig.colorbar(im_c, ax=axes[:, 0], location="bottom", shrink=0.8, pad=0.02)
    fig.colorbar(im, ax=axes[:, 1:], location="bottom", shrink=0.3, pad=0.02, label=r"$p$, network $\Phi(\theta)[x, a]$")
    for ax in axes.ravel():
        ax.plot(*domain.outline(), color=MUTED, lw=1)
        _clean(ax)
    save(fig, name)


def adaptive_plot(file, name, full, t_end=1.5):
    runs, full = load(file), load(full)
    constant = sorted([r for r in runs if r["config"]["tol_power"] == 0], key=lambda r: -r["config"]["defect_tol"])
    growing = [r for r in runs if r["config"]["tol_power"] > 0]
    n = runs[0]["n_params"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1))
    entries = [(r, c, m, rf"tolerance ${r['config']['defect_tol']:g}$") for r, c, m in
               zip(constant, sequential(len(constant)), MARKERS[1:])]
    entries += [(r, SLOTS[1], MARKERS[0], rf"tolerance ${r['config']['defect_tol']:g}\,(s/n)^2$") for r in growing]
    for r, color, marker, label in entries:
        t = (np.arange(r["config"]["N"]) + 1) * r["config"]["T"] / r["config"]["N"]
        axes[0].step(t, r["steps"]["evolved"], color=color, lw=2, where="mid", label=label)
        axes[1].semilogy(t, r["steps"]["check"], color=color, lw=2, label=label)
        axes[2].plot(r["runtime"], 100 * r["error"][r["t"].index(t_end)], marker, color=color, ms=9, label=label)
    for r in full:  # these runs go on to a later time: runtime up to t_end from the mean time per step
        j = r["t"].index(t_end)
        time_end = r.get("runtime_awake", r["runtime"]) * t_end / r["config"]["T"]
        axes[2].plot(time_end, 100 * r["error"][j], "X", color=MUTED, ms=9)
        axes[2].annotate(f"all {r['n_params']} evolve", (time_end, 100 * r["error"][j]), xytext=(-4, -17),
                         textcoords="offset points", ha="center", color=INK, fontsize=11)
    axes[0].axhline(n, color=MUTED, lw=1, ls=":")
    axes[0].set(xlabel="$t$", ylabel=f"evolved parameters $s$ (of $n = {n}$)", ylim=(0, 1.06 * n))
    axes[1].set(xlabel="$t$", ylabel="defect of the step (independent nodes)")
    axes[2].set(xlabel=f"runtime up to $t = {t_end:g}$ [s]", ylabel=rf"relative error at $t = {t_end:g}$ [\%]", xlim=(0, None), ylim=(0, None))
    axes[2].set_xlim(0, 1.12 * axes[2].get_xlim()[1])
    for ax in axes:
        grid(ax)
    axes[0].legend(fontsize=11, loc="lower right")
    fig.tight_layout(w_pad=2.5)
    save(fig, name)


def size_plot(name, files):
    runs = [r for file in files for r in load(file) if r["config"].get("tol_power", 2) > 0]  # no constant tolerances
    sizes = sorted({r["n_params"] for r in runs})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for r in sorted(runs, key=lambda r: r["n_params"]):
        frozen = r["config"].get("defect_tol") is not None
        color, n, N, T = SLOTS[sizes.index(r["n_params"])], r["n_params"], r["config"]["N"], r["config"]["T"]
        label = f"{n}, " + ("partly frozen" if frozen else "all evolve")
        style = dict(color=color, lw=2, ls="-" if frozen else "--", marker="o" if frozen else "s", ms=6)
        axes[0].plot(r["t"][1:], 100 * np.array(r["error_projection"][1:]), label=label, **style)
        if frozen:
            axes[1].step((np.arange(N) + 1) * T / N, r["steps"]["evolved"], color=color, lw=2, where="mid", label=label)
        else:
            axes[1].plot([0, T], [n, n], color=color, lw=2, ls="--", label=label)
    axes[0].set(xlabel="$t$", ylabel=r"network part of the error [\%]", ylim=(0, None))
    axes[1].set(xlabel="$t$", ylabel="evolved parameters", ylim=(0, None))
    for ax in axes:
        grid(ax)
    axes[0].legend(title="parameters", fontsize=11, loc="upper left")
    fig.tight_layout(w_pad=2.5)
    save(fig, name)


def pool_plot(name, files):
    runs = [r for file in files for r in load(file)]
    runs.sort(key=lambda r: (r["config"].get("max_evolved") or 10 ** 9, r["n_params"]))
    limit = min(r["config"].get("max_evolved") or 10 ** 9 for r in runs)
    limited = [r for r in runs if r["config"].get("max_evolved") == limit]
    colors = dict(zip([r["n_params"] for r in limited], sequential(len(limited))))
    others = iter([(SLOTS[1], "s"), (SLOTS[2], "D"), (SLOTS[3], "^")])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for r in runs:
        n, s, N, T = r["n_params"], r["config"].get("max_evolved"), r["config"]["N"], r["config"]["T"]
        color, marker = (colors[n], "o") if s == limit else next(others)
        style = dict(color=color, lw=2, ls="-" if s == limit else "--", label=f"{n}, " + (f"at most {s} evolve" if s else "all evolve"))
        axes[0].semilogy(r["t"][1:], 100 * np.array(r["error_projection"][1:]), marker=marker, ms=6, **style)
        if "steps" in r:
            axes[1].semilogy((np.arange(N) + 1) * T / N, r["steps"]["check"], **style)
    axes[0].set(xlabel="$t$", ylabel=r"network part of the error [\%]")
    axes[1].set(xlabel="$t$", ylabel="defect of the step (independent nodes)")
    for ax in axes:
        grid(ax)
    axes[0].legend(title="parameters", fontsize=11, loc="upper left")
    axes[0].set_ylim(top=300)
    fig.tight_layout(w_pad=2.5)
    save(fig, name)


def corner_plot(file, name, extension):
    # boundary defects at a corner (corner.py): error divided by the defect in three norms, and the L2(Gamma) bound of H
    runs, ext = load(file), json.load(open(extension))
    labels = [r"$L^2(\Gamma)$", r"$H^{1/2}(\Gamma)$", r"$H^1(\Gamma)$"]
    angles = {90: ":", 270: "-", 360: "--"}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for ax, kind, direction in ((axes[0], "resting", "-"), (axes[1], "travelling", "bisector")):
        for angle, ls in angles.items():
            rs = sorted([r for r in runs if r["kind"] == kind and r["direction"] == direction
                         and round(np.degrees(r["omega"])) == angle], key=lambda r: r["width"])
            w = np.array([r["width"] for r in rs])
            for k in range(3):
                ax.loglog(w, [r["error"] / r["defect"][k] for r in rs], ls=ls, color=SLOTS[k], lw=2, marker=MARKERS[k], ms=6)
            if kind == "travelling":
                ax.loglog(w, [r["error"] / (r["g_L2"] + r["half"]) for r in rs], ls=ls, color=INK, lw=2, marker="v", ms=6)
        ax.set_xlabel("width of the defect" if kind == "resting" else "width of the pulse")
        grid(ax)
    axes[0].set_ylabel(r"error $/ \int_0^T \|\partial_t g\|\,dt$")
    axes[0].set_title("defect resting in the corner", fontsize=13)
    axes[0].set_ylim(0.007, 9)
    axes[1].set_title("pulse running into the corner", fontsize=13)
    lines = [plt.Line2D([], [], color=SLOTS[k], marker=MARKERS[k], lw=2) for k in range(3)]
    lines += [plt.Line2D([], [], color=MUTED, ls=ls, lw=2) for ls in angles.values()]
    axes[0].legend(lines, labels + [rf"${a}^\circ$" for a in angles], fontsize=11, ncol=2, loc="lower right")
    axes[1].legend([plt.Line2D([], [], color=INK, marker="v", lw=2)],
                   [r"error $/ (\|g\|_{L^2(L^2(\Gamma))} + |\int g|_{H^{1/2}(\Gamma)})$"], fontsize=11, loc="lower right")
    for (angle, v), color in zip(ext["norm"].items(), sequential(len(ext["norm"]))):
        axes[2].semilogx(ext["smallest"], v, color=color, lw=2, marker="o", ms=5)
        axes[2].annotate(rf"${angle}^\circ$", (ext["smallest"][-1], v[-1]), xytext=(6, -3), textcoords="offset points", fontsize=11)
    axes[2].set_xlim(0.2, 1.5e-7)
    axes[2].set_ylim(0, 1.55)
    axes[2].set(xlabel="smallest element at the corner", ylabel=r"$\max\ \|H\varphi\|_{L^2(\Omega)} / \|\varphi\|_{L^2(\Gamma)}$")
    axes[2].set_title(r"harmonic extension from $L^2(\Gamma)$", fontsize=13)
    grid(axes[2])
    fig.tight_layout(w_pad=2.2)
    save(fig, name)


def _field(ax, domain, v, vmax, cmap="RdBu_r"):
    # nodal values on a Sector, with the outline of the domain
    X, Y = domain.x.reshape(2, *domain.shape)
    im = ax.pcolormesh(X, Y, v.reshape(domain.shape), cmap=cmap, vmin=-vmax if cmap == "RdBu_r" else 0, vmax=vmax,
                       shading="gouraud", rasterized=True)
    f = np.linspace(0, domain.omega, 200)
    ax.plot(np.concatenate([[0], domain.R * np.cos(f), [0]]), np.concatenate([[0], domain.R * np.sin(f), [0]]), color=MUTED, lw=1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def corner_defects_plot(name, angle=270):
    # the error e = (p, v) that wrong boundary values alone cause: a travelling pulse, and a defect resting in the corner
    from corner import Sector, radial_mesh, resting, travelling
    omega, sigma, widths = np.radians(angle), 0.1, (0.2, 0.1, 0.05, 0.025)
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 7.4), constrained_layout=True)
    G, g, _, T = travelling(omega, sigma, "bisector")
    size, D = 0.2, T - 1.0
    domain = Sector(omega, radial_mesh(1.5, size / 30, size), int(np.ceil(omega * 1.5 / size)))
    shown, steps = np.array([0.0, 0.3, 0.6, 0.9]), 800
    states = {t: p.copy() for t, _, p in domain.solve(G, g, T, steps, 1)}
    times = np.array(list(states))
    for ax, s in zip(axes[0], shown):
        t = times[np.argmin(np.abs(times - D - s))]
        im = _field(ax, domain, states[t] * sigma, 0.6)
        ax.set_title(rf"$t = t_0 {'+ %g' % s if s else ''}$")
    fig.colorbar(im, ax=axes[0], shrink=0.85, pad=0.01, label=rf"$p$ of the error, pulse of width ${sigma}$")
    for ax, rho in zip(axes[1], widths):
        G, g, dg, T = resting(rho)
        domain = Sector(omega, radial_mesh(1.5, rho / 8, 0.25), 16)
        for _, psi, p in domain.solve(G, g, T, 200, 200):
            u = domain.fields(psi, p)
        l2, half, _ = domain.boundary_norms(dg(domain.x, 0))
        error = np.sqrt(np.sum(u ** 2, axis=1) @ domain.mass)
        im = _field(ax, domain, np.hypot(u[:, 1], u[:, 2]), 3.0, "Blues")
        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(-0.6, 0.6)
        ax.set_title(rf"width ${rho:g}$: error ${error:.2f}$," "\n" rf"$L^2$ defect ${l2:.2f}$, $H^{{1/2}}$ defect ${np.hypot(l2, half):.2f}$",
                     fontsize=12)
    fig.colorbar(im, ax=axes[1], shrink=0.85, pad=0.01, extend="max", label=r"$|v|$ of the error at $t = 1$, resting defect")
    save(fig, name)


def corner_network_plot(file, name, width=24, angle=270):
    # pulse running into a corner: exact p, and the errors of the networks with the L2 and the H1 norm on Gamma
    from corner_network import DEFAULTS, reference
    from network import Network
    runs = {r["config"]["alpha"]: r for r in load(file) if r["config"]["width"] == width and r["config"]["omega"] == angle}
    c = {**DEFAULTS, **runs[0]["config"]}
    domain, (exact,) = reference(c, (16 * c["N"],))
    network, x = Network(0, c["width"], c["depth"], "sin"), jnp.array(domain.x)
    values = {a: [np.asarray(network.values(q, x)[0]) for q in np.load(r["frames_file"])[1:]] for a, r in runs.items()}
    shown = [1, 2, 3, 5]
    vmax = 0.5 * max(np.abs(exact[f][:, 0]).max() for f in shown)
    emax = 0.5 * max(np.abs(values[a][f][:, 0] - exact[f][:, 0]).max() for a in runs for f in shown)
    fig, axes = plt.subplots(5, 4, figsize=(12.5, 15.5), constrained_layout=True)
    rows = [("exact $p$", lambda f: exact[f][:, 0], vmax)]
    for a, norm in ((0, r"$L^2(\Gamma)$"), (1, r"$H^1(\Gamma)$")):
        rows += [(f"network, {norm}", lambda f, a=a: values[a][f][:, 0], vmax),
                 (f"error, {norm}", lambda f, a=a: values[a][f][:, 0] - exact[f][:, 0], emax)]
    for k, (label, field, limit) in enumerate(rows):
        for ax, f in zip(axes[k], shown):
            im = _field(ax, domain, field(f), limit)
            if k == 0:
                ax.set_title(rf"$t = {runs[0]['t'][f]:.1f}$")
            if label.startswith("error"):
                ax.set_title(rf"${100 * runs[0 if 'L^2' in label else 1]['error'][f]:.1f}\,\%$", fontsize=12)
        axes[k, 0].set_ylabel(label)
        fig.colorbar(im, ax=axes[k], shrink=0.85, pad=0.01, extend="both")
    save(fig, name)


def corner_split_plot(file, name, width=24, angle=270):
    # |v| of the error at the final time, and the size of the errors of p and v, for the L2 and the H1 norm on Gamma
    from corner_network import DEFAULTS, reference
    from network import Network
    runs = {r["config"]["alpha"]: r for r in load(file) if r["config"]["width"] == width and r["config"]["omega"] == angle}
    c = {**DEFAULTS, **runs[0]["config"]}
    domain, (exact,) = reference(c, (16 * c["N"],))
    network, x = Network(0, c["width"], c["depth"], "sin"), jnp.array(domain.x)
    size = lambda u: np.sqrt(np.sum(u ** 2, axis=1) @ domain.mass)
    total = size(exact[0])
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    for a, r in sorted(runs.items()):
        e = np.asarray(network.values(np.load(r["frames_file"])[-1], x)[0]) - exact[-1]
        norm = [r"$L^2(\Gamma)$", r"$H^1(\Gamma)$"][a]
        _field(axes[2 * a], domain, np.abs(e[:, 0]), 0.1, "Blues").axes.set_title(rf"{norm}: $|p|$, ${100 * size(e[:, :1]) / total:.1f}\,\%$")
        im = _field(axes[2 * a + 1], domain, np.hypot(e[:, 1], e[:, 2]), 0.1, "Blues")
        axes[2 * a + 1].set_title(rf"{norm}: $|v|$, ${100 * size(e[:, 1:]) / total:.1f}\,\%$")
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01, extend="max", label=rf"error at $t = {c['T']:g}$")
    save(fig, name)


def corner_error_plot(name, files, angle=270):
    # error over t for the L2 and the H1 norm on Gamma, with uniform nodes and with nodes concentrated at the corner
    runs = [r for file in files for r in load(file) if r["config"]["omega"] == angle]
    widths = sorted({r["config"]["width"] for r in runs})
    fig, axes = plt.subplots(len(widths), 2, figsize=(11, 4.2 * len(widths)), squeeze=False, sharex=True)
    for row, width in zip(axes, widths):
        for r in [r for r in runs if r["config"]["width"] == width]:
            alpha, graded = r["config"]["alpha"], r["config"].get("graded", False)
            style = dict(color=SLOTS[alpha], lw=2, ls="-" if graded else ":", marker=MARKERS[alpha], ms=6,
                         label=[r"$L^2(\Gamma)$", r"$H^1(\Gamma)$"][alpha] + (", corner nodes" if graded else ", uniform nodes"))
            row[0].plot(r["t"], 100 * np.array(r["error"]), **style)
            row[1].plot(r["t"], 100 * np.array(r["from_boundary"]), **style)
        n = [r["n_params"] for r in runs if r["config"]["width"] == width][0]
        row[0].set_ylabel(rf"relative error [\%], {n} parameters")
        row[1].set_ylabel(r"error from the boundary values alone [\%]")
        top = 1.08 * max(100 * max(r["error"]) for r in runs if r["config"]["width"] == width)
        for ax in row:
            grid(ax)
            ax.axvline(0.6, color=MUTED, lw=1)
            ax.set_ylim(0, top)
    axes[0, 1].legend(fontsize=11, loc="upper left", frameon=True, framealpha=1, edgecolor="none")
    axes[0, 0].annotate("pulse at the corner", (0.6, 0), xytext=(5, 5), textcoords="offset points", fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("$t$")
    fig.tight_layout(w_pad=2.5)
    save(fig, name)


def corner_runs_plot(file):
    # for every run of corner_network.py without a figure yet: p of the network, and the errors of p and of |v|
    from corner_network import DEFAULTS, reference
    from network import Network
    os.makedirs(os.path.join(FOLDER, "corner_runs"), exist_ok=True)
    for r in load(file):
        c = {**DEFAULTS, **r["config"]}
        norm, n = ("H1" if c["alpha"] else "L2"), r["n_params"]
        full = c["refresh"] == c["gauss_steps"]  # Jacobian renewed after every update
        name = f"corner_runs/n{n}_{norm}_N{c['N']}_eps{c['eps']:g}" + (f"_GN{c['gauss_steps']}" if full else "")
        if os.path.exists(os.path.join(FOLDER, name + ".png")) or not np.isfinite(r["error"][-1]):
            continue
        domain, (exact,) = reference(c, (3840,))
        network, x = Network(0, c["width"], c["depth"], "sin"), jnp.array(domain.x)
        values = [np.asarray(network.values(q, x)[0]) for q in np.load(r["frames_file"])[1:]]
        shown = [1, 2, 3, 5]
        fig, axes = plt.subplots(3, 4, figsize=(12.5, 9.6), constrained_layout=True)
        rows = [("$p$, network", [values[f][:, 0] for f in shown], 0.23, "RdBu_r"),
                ("error of $p$", [values[f][:, 0] - exact[f][:, 0] for f in shown], 0.05, "RdBu_r"),
                ("error of $v$", [np.hypot(*(values[f] - exact[f])[:, 1:].T) for f in shown], 0.05, "Blues")]
        for k, (label, fields, limit, cmap) in enumerate(rows):
            for ax, f, v in zip(axes[k], shown, fields):
                im = _field(ax, domain, v, limit, cmap)
                if k == 0:
                    ax.set_title(rf"$t = {r['t'][f]:.1f}$, error ${100 * r['error'][f]:.1f}\,\%$", fontsize=12)
            axes[k, 0].set_ylabel(label)
            fig.colorbar(im, ax=axes[k], shrink=0.85, pad=0.01, extend="max" if cmap == "Blues" else "both")
        fig.suptitle(rf"${norm[0]}^{norm[1]}(\Gamma)$, {n} parameters, $N = {c['N']}$, $\varepsilon = {power(c['eps'])}$"
                     + (f", at most {c['gauss_steps']} Gauss-Newton iterations" if full else ""), fontsize=14)
        save(fig, name)


def corner_convergence_plot(files, name, at=None, main="usual"):
    # pulse running into a 270 degree corner, L2 (left) and H1 norm on Gamma (right): error at the time "at" (default:
    # the latest time that any run reaches) over the time step (top, one line per eps) and over eps (bottom, one line per
    # number of steps N of the study, N = 1.2 / tau). Runs of corner_plateau.py with 3363 parameters and the usual nodes
    # enter if they reach that time. main: the solver of the lines, "usual" (Jacobian frozen at theta_n), "full" (full
    # Gauss-Newton: renewed Jacobian, up to 40 iterations and 40 rejections) or "gn5" (renewed Jacobian, up to 5
    # iterations and 20 rejections). main = "usual": runs with the full solver are stars; otherwise runs with the usual
    # solver are thin dotted lines
    from corner_convergence import BIG, FULL, GN5, GN10
    from corner_network import DEFAULTS
    free = ("alpha", "N", "T", "frames", "eps", "refresh", "gauss_steps", "max_rejections", "max_refresh")
    STAR = SLOTS[6]  # as the run eps = 1e-5 with full Gauss-Newton in corner_plateau
    solvers = {tuple(DEFAULTS[k] for k in FULL): "usual", tuple(FULL[k] for k in FULL): "full",
               tuple(GN5[k] for k in FULL): "gn5", tuple(GN10[k] for k in FULL): "gn10"}
    other = {"usual": "full", "gn10": "gn5"}.get(main, "usual")
    runs = []
    for file in files:
        for r in load(file) if os.path.exists(file) else []:
            c = dict(DEFAULTS, **r["config"])
            solver = tuple(c[k] for k in FULL)
            if solvers.get(solver) in (main, other) and all(c[k] == v for k, v in dict(DEFAULTS, **BIG).items() if k not in free):
                runs.append((c, r, solvers[solver]))
    at = max(r["t"][-1] for _, r, _ in runs) if at is None else at
    index = lambda r: next((i for i, t in enumerate(r["t"]) if abs(t - at) < 1e-9), None)
    runs = [(c, r, solver, index(r)) for c, r, solver in runs if index(r) is not None]
    T = 1.2  # of the study; N = T / tau
    tau = lambda N: round(T / N, 12)
    error = {(c["alpha"], round(c["T"] / c["N"], 12), c["eps"], solver): 100 * r["error"][i] for c, r, solver, i in runs}
    time_only = sorted({round(c["T"] / c["N"], 12): 100 * r["error_time"][i] for c, r, _, i in runs if "error_time" in r}.items())
    all_eps, all_steps = [1e-2, 1e-3, 1e-4, 1e-5], [30, 60, 120, 240, 480]
    eps_style = dict(zip(all_eps, zip(sequential(5)[1:], ("^", "D", "o", "s"))))
    step_style = dict(zip(all_steps, zip(sequential(6)[1:], ("^", "D", "o", "s", "v"))))
    present = [e for e in all_eps if any(k[2] == e and (k[3] == main or main == "usual") for k in error)]
    shown = [v for k, v in error.items() if np.isfinite(v) and k[2] in present]
    low = min(0.8, 0.6 * min(shown))
    thin = dict(lw=1.3, ls=":", ms=4, alpha=0.9)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.4), sharey=True)
    for a, norm in enumerate([r"$L^2(\Gamma)$", r"$H^1(\Gamma)$"]):
        top, bottom = axes[:, a]
        top.loglog(*zip(*time_only), color=MUTED, lw=1.5, ls="--", label="time step alone")
        stars = set()
        for eps in present:
            color, marker = eps_style[eps]
            line = lambda solver: [(T / N, error[a, tau(N), eps, solver]) for N in all_steps if (a, tau(N), eps, solver) in error]
            if line(main):
                top.loglog(*zip(*line(main)), color=color, marker=marker, ms=7, lw=2, label=rf"$\varepsilon = {power(eps)}$")
            if main != "usual" and line(other):
                top.loglog(*zip(*line(other)), color=color, marker=marker, **thin)
            elif main == "usual":
                for x, v in line(other):
                    top.loglog(x, v, color=STAR, marker="*", ms=17, ls="", mec="white", mew=0.8, zorder=5)
                    top.annotate(rf"$\varepsilon = {power(eps)}$", (x, v), xytext=(9, 0), textcoords="offset points",
                                 va="center", fontsize=10.5, color=INK)
                    stars.add(round(T / x))
        for N in all_steps:
            color, marker = step_style[N]
            line = lambda solver: [(eps, error[a, tau(N), eps, solver]) for eps in present if (a, tau(N), eps, solver) in error]
            if line(main):
                bottom.loglog(*zip(*line(main)), color=color, marker=marker, ms=7, lw=2, label=rf"$N = {N}$")
            if main != "usual" and line(other):
                bottom.loglog(*zip(*line(other)), color=color, marker=marker, **thin)
            elif main == "usual" and line(other):
                bottom.loglog(*zip(*line(other)), color=STAR, marker="*", ms=17, lw=2, ls=":", mec="white", mew=0.8,
                              label=rf"$N = {N}$, full Gauss-Newton", zorder=5)
        if stars:
            top.plot([], [], color=STAR, marker="*", ms=17, ls="", label="full Gauss-Newton" +
                     (f", $N = {stars.pop()}$" if len(stars) == 1 else ""))
        if main != "usual" and any(k[0] == a and k[3] == other for k in error):
            for ax in (top, bottom):
                ax.plot([], [], color=MUTED, **thin, label="at most 5 iterations" if other == "gn5" else "usual solver")
        top.set(title=norm, xlabel=r"time step $\tau$", xlim=(0.0021, 0.048), ylim=(low, 110))
        top.set_xticks([T / N for N in all_steps[::-1]], [f"{T / N:g}" for N in all_steps[::-1]])
        top.set_xticks([], minor=True)
        bottom.set(xlabel=r"$\varepsilon$", xlim=(0.6 * present[-1], (1.7 if main == "usual" else 12) * present[0]), xticks=present)
        bottom.set_xticks([], minor=True)
        for ax in (top, bottom):
            ax.legend(fontsize=11, loc="lower right")
            grid(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel(rf"relative error at $t = {at:g}$ [\%]")
    if main != "usual":
        limits = {"full": FULL, "gn5": GN5, "gn10": GN10}[main]
        fig.suptitle("Gauss-Newton, Jacobian renewed after every update, at most "
                     f"{limits['gauss_steps']} iterations and {limits['max_rejections']} rejections per step", fontsize=13)
    if main == "gn10":  # runs that blew up (no finite error) or left the axes: crosses at the upper edge
        for (a, step, eps, solver), v in error.items():
            if solver == main and not v < 110:
                axes[0, a].plot(step, 95, marker="x", ms=9, mew=2.2, color=eps_style[eps][0], ls="", clip_on=False, zorder=6)
        if any(k[3] == main and not v < 110 for k, v in error.items()):
            fig.text(0.5, 0.005, r"crosses at the upper edge: the run blew up or its error is above 110 \%", ha="center", fontsize=11, color=MUTED)
    fig.tight_layout(w_pad=2, h_pad=2)
    save(fig, name)


def candidate_convergence_plot(file, name, title, other="sine network, 3363 parameters", mark_failed=False):
    # corner_convergence_gn5 for another parametrization (effort.py convergence): lines = file, dotted = 3363 parameters, solver gn5.
    # Also for the semilinear equation (semilinear_corner.py), dotted = linear equation; mark_failed: crosses for runs that blew up
    T, eps_all, steps = 1.2, [1e-4, 1e-5], [30, 60, 120, 240, 480]
    def table(path):
        return {(r["config"]["alpha"], r["config"]["N"], r["config"]["eps"]): r for r in (load(path) if os.path.exists(path) else [])}
    runs, old = table(file), table(os.path.join(os.path.dirname(file), "corner_convergence_gn5.jsonl"))
    error = lambda d, a, N, e: 100 * d[a, N, e]["error"][-1]
    thin = dict(lw=1.3, ls=":", ms=4, alpha=0.9)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.4), sharey=True)
    alone = {N: 100 * r["error_time"][-1] for d in ((runs,) if mark_failed else (old, runs)) for (_, N, _), r in d.items()}
    for a, norm in enumerate([r"$L^2(\Gamma)$", r"$H^1(\Gamma)$"]):
        top, bottom = axes[:, a]
        top.loglog([T / N for N in steps if N in alone], [alone[N] for N in steps if N in alone], color=MUTED, lw=1.5, ls="--", label="time step alone")
        for ax, outer, inner, x, colors, marks in ((top, eps_all, steps, lambda N, e: T / N, sequential(5)[3:], "os"),
                                                   (bottom, steps, eps_all, lambda N, e: e, sequential(6)[1:], "^Dosv")):
            for o, color, mark in zip(outer, colors, marks):
                pair = (lambda i, o=o: (i, o)) if ax is top else (lambda i, o=o: (o, i))
                for d, style in ((runs, dict(lw=2, ms=7)), (old, thin)):
                    points = [(x(*pair(i)), error(d, a, *pair(i))) for i in inner if (a, *pair(i)) in d and np.isfinite(error(d, a, *pair(i)))]
                    if points:
                        label = (rf"$\varepsilon = {power(o)}$" if ax is top else rf"$N = {o}$") if d is runs else None
                        ax.loglog(*zip(*points), color=color, marker=mark, label=label, **style)
            ax.plot([], [], color=MUTED, **thin, label=other)
            ax.set_xticks([], minor=True)
            ax.legend(fontsize=11, loc="lower right")
            grid(ax)
        top.set(title=norm, xlabel=r"time step $\tau$", xlim=(0.0021, 0.048), ylim=(0.8, 110))
        top.set_xticks([T / N for N in steps[::-1]], [f"{T / N:g}" for N in steps[::-1]])
        bottom.set(xlabel=r"$\varepsilon$", xlim=(0.6e-5, 1.5e-2), xticks=eps_all)
        failed = [k for k in runs if k[0] == a and not error(runs, *k) < 110] if mark_failed else []
        for _, N, e in failed:
            top.plot(T / N, 95, "x", ms=9, mew=2.2, color=sequential(5)[3:][eps_all.index(e)], zorder=6)
        if failed:
            top.plot([], [], "x", ms=9, mew=2.2, color=MUTED, label=r"blew up or above 110 \%")
            top.legend(fontsize=11, loc="lower right")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"relative error at $t = 1.2$ [\%]")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(w_pad=2, h_pad=2)
    save(fig, name)


def parametrization_name(c):
    # name of a parametrization of semilinear_corner.py, and True if its start uses the position of the corner
    o, first = dict(c.get("net", {})), []
    corner = o.get("centers", "corner") == "corner"
    knows = corner and bool(o.get("polar") or o.get("warp") == "lens" or o.get("enrich") or o.get("first") == "basis")
    if c["kind"] == "pretrained":
        return "pretrained, " + ("low-rank and output weights evolve" if o.get("evolve", "output") == "output" else "low-rank weights evolve"), True
    if o.get("potential"):
        first.append(r"$v = -\nabla \psi$")
    first += [{"grid": "Fourier features", "quadratic": "curved wave fronts", "distance": "circular waves", "gabor": "localized waves",
               "basis": "local basis functions"}.get(o.get("first"), "")]
    if o.get("polar"):
        first.append("log-polar inputs" + (f", {o['polar']} centers" if o["polar"] > 1 and not o.get("lengths") else "") + (rf", $d \geq {o['floor']}$" if o.get("floor") else "") + (f", {len(o['lengths'])} lengths" if o.get("lengths") else ""))
    first += [{"lens": "learned lenses", "net": "learned coordinates"}.get(o.get("warp"), ""),
              {"gauss": "Gaussians added", "power": "learned powers added", "levels": "refinement levels added"}.get(o.get("enrich"), "")]
    first += [t for k, t in (("derivatives", "derivatives in the output"), ("ahead", "start fitted to later waves"), ("gated", "gated"),
                             ("residual", "residual"), ("separate", "separate networks for $p$, $v$")) if o.get(k)]
    if o.get("parallel", 1) > 1:
        first.append(f"sum of {o['parallel']} networks")
    if o.get("first_activation"):
        first.append("sine, then tanh")
    if not o:
        first.append({4: "plain sine network", 2: "two wide layers", 1: "one wide layer"}[c.get("depth", 4)])
    if o.get("centers") == "random":
        first.append("random start" if o.get("first") != "basis" else "uniform")
    return ", ".join(t for t in first if t), knows


def parametrizations_plot(file, name, N=120, eps=1e-4, order=3):
    # semilinear equation: error at T without the time step part for all parametrizations with about 1900 parameters, L2(Gamma) and H1(Gamma);
    # order: that of the Gauss-Newton updates (integrator.py), 1 was only used for the first few runs; order 3: at most 8 iterations, 3 Jacobians
    groups = {}
    for r in load(file):
        c = r["config"]
        if c["N"] == N and c["eps"] == eps and c["kind"] == "flexible" and r["n_params"] < 2500 and c.get("order", 1) == order and (order == 1 or c.get("refresh", 5) == 3) and not c.get("scaled"):
            e = 100 * r["error_projection"][-1]
            groups.setdefault(parametrization_name(c), {0: [], 1: []})[c["alpha"]].append(e if np.isfinite(e) else np.inf)
    plain = groups.pop(("plain sine network", False), None)
    key = lambda g: np.median(g[1][0] or g[1][1])
    rows = ([(("plain sine network", False), plain)] if plain else []) + sorted(groups.items(), key=key)
    top, height = 100, 1.7 + 0.42 * len(rows)
    fig = plt.figure(figsize=(9.6, height))
    ax = fig.gca()
    fig.subplots_adjust(bottom=1.2 / height, top=1 - 0.5 / height)
    place = lambda e: min(e, top)
    for y, (_, g) in enumerate(rows):
        both = [place(np.median(g[a])) for a in (0, 1) if g[a]]
        ax.plot(both, [y] * len(both), color="0.8", lw=2, zorder=1)
        for a, mark in ((0, "o"), (1, "s")):
            for e in g[a] if len(g[a]) > 1 else []:
                ax.plot(place(e), y, mark, ms=5, color=SLOTS[a], alpha=0.45, mew=0, zorder=2)
            if g[a]:
                e = np.median(g[a])
                ax.plot(place(e), y, mark if e < top else ">", ms=9, color=SLOTS[a], mec="white", mew=1, zorder=3, clip_on=False)
    if plain:
        for a in (0, 1):
            if plain[a]:
                ax.axvline(np.median(plain[a]), color=SLOTS[a], lw=1, ls=":", zorder=0)
    ax.plot([], [], "o", ms=9, color=SLOTS[0], label=r"$L^2(\Gamma)$")
    ax.plot([], [], "s", ms=9, color=SLOTS[1], label=r"$H^1(\Gamma)$")
    ax.plot([], [], ">", ms=9, color=MUTED, label=r"above 100 \%")
    ax.set_xscale("log")
    ax.set(xlim=(0.9 * min([1.0] + [e for _, g in rows for a in (0, 1) for e in g[a]]), top), ylim=(len(rows) - 0.5, -0.7),
           xlabel=r"error at $t = 1.2$ without the time step part [\%]")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xticks([], minor=True)
    ax.set_yticks(range(len(rows)), [n + (r" $\ast$" if k else "") for (n, k), _ in rows], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", color="0.9", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=12)
    fig.text(0.02, 0.5 / height, rf"Semilinear equation, about 1900 parameters, $\tau = {1.2 / N:g}$, $\varepsilon = {power(eps)}$. Large marks: median, small marks: single seeds. "
             "\n" r"Dotted lines: plain sine network. $\ast$: the start uses the position of the corner.", fontsize=11, color=MUTED, va="top")
    save(fig, name)


def norms_convergence_plot(file, name, main="semilinear_corner_gn5.jsonl", refresh=3, eps=1e-4):
    # semilinear equation: error at T over the time step, one panel per parametrization, colors = norm of the boundary term. First panel: the study with
    # 3363 parameters and the old solver (file main); the others: updates of order 3, `refresh` Jacobians per step
    T, steps, runs = 1.2, [30, 60, 120, 240, 480], load(file)
    def select(net, large=False):
        return [r for r in runs if r["config"]["kind"] in ("flexible", "mlp") and r["config"].get("net", {}) == net and r["config"].get("depth", 4) == 4
                and (r["n_params"] > 2500) == large and r["config"].get("order", 1) == 3 and r["config"].get("refresh", 5) == refresh]
    polar, three = {"polar": 1, "floor": 0.01}, {"polar": 3, "floor": 0.002, "lengths": [0.1, 0.02, 0.004]}
    panels = [("sine network, solver of the linear study", load(os.path.join(os.path.dirname(file), main))), ("sine network, improved solver", select({}, True)),
              ("log-polar, random start", select({**polar, "centers": "random"}, True)), ("sine network", select({})),
              ("log-polar, random start", select({**polar, "centers": "random"})), ("log-polar, start at the corner", select(polar)),
              ("log-polar, three lengths, at the corner", select(three)), ("learned lenses, start at the corner", select({"warp": "lens", "K": 3}))]
    panels = [(t, [r for r in c if r["config"]["eps"] == eps]) for t, c in panels]
    panels = [(t, c) for t, c in panels if c]
    columns = min(len(panels), 4)
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.9 * columns, 0.7 + 4.2 * rows), sharex=True, sharey=True, squeeze=False)
    alone = {r["config"]["N"]: 100 * r["error_time"][-1] for _, c in panels for r in c}
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for i, (ax, (title, c)) in enumerate(zip(axes.flat, panels)):
        ax.loglog([T / N for N in steps if N in alone], [alone[N] for N in steps if N in alone], color=MUTED, lw=1.5, ls="--")
        for a, mark in ((0, "o"), (1, "s")):
            for key, look in (("error", dict(lw=2, ms=8)), ("error_projection", dict(lw=1.3, ms=4, ls=":"))):
                values = {N: [100 * r[key][-1] for r in c if (r["config"]["alpha"], r["config"]["N"]) == (a, N)] for N in steps}
                values = {N: [v if np.isfinite(v) else np.inf for v in w] for N, w in values.items() if w}
                line = [(T / N, np.median(w)) for N, w in values.items() if np.median(w) < 110]
                if line:
                    ax.loglog(*zip(*line), color=SLOTS[a], marker=mark, mec="white", mew=0.8, zorder=3, **look)
                if key == "error":
                    for N, w in values.items():
                        for v in w if len(w) > 1 else []:
                            ax.plot(T / N, min(v, 100), mark, ms=4, color=SLOTS[a], alpha=0.5, mew=0, zorder=2)
                        if not np.median(w) < 110:
                            ax.plot(T / N, 100, "x", ms=9, mew=2.2, color=SLOTS[a], zorder=4)
        ax.set(xlim=(0.0021, 0.048), ylim=(0.8, 120))
        ax.set_xticks([T / N for N in steps[::-1]], [f"{T / N:g}" for N in steps[::-1]])
        ax.set_xticks([], minor=True)
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
        ax.set_yticks([], minor=True)
        grid(ax)
        ax.set_title(title, fontsize=12, pad=21)
        ax.text(0.5, 1.02, f"{c[0]['n_params']} parameters", transform=ax.transAxes, ha="center", va="bottom", fontsize=11, color=MUTED)
        if i + columns >= len(panels):
            ax.set_xlabel(r"time step $\tau$")
            ax.tick_params(labelbottom=True)
        if i % columns == 0:
            ax.set_ylabel(r"relative error at $t = 1.2$ [\%]")
    handles = [plt.Line2D([], [], color=SLOTS[0], marker="o", lw=2, ms=8, mec="white", label=r"$L^2(\Gamma)$"),
               plt.Line2D([], [], color=SLOTS[1], marker="s", lw=2, ms=8, mec="white", label=r"$H^1(\Gamma)$"),
               plt.Line2D([], [], color=MUTED, lw=1.3, ls=":", marker="o", ms=4, label="without the time step part"),
               plt.Line2D([], [], color=MUTED, lw=1.5, ls="--", label="time step alone"),
               plt.Line2D([], [], color=MUTED, ls="", marker="x", ms=9, mew=2.2, label=r"above 110 \% or blew up")]
    fig.tight_layout(w_pad=1.5, h_pad=1.5, rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=12, bbox_to_anchor=(0.5, 1.0))
    save(fig, name)


def defects_plot(files, name):
    # semilinear equation, all runs of semilinear_corner.py: errors at T over the accumulated defects sum_n tau |defect_n| in the norm of the run.
    # Left: boundary defect (nodes of the steps) and the error that the boundary values cause. Right: defect in Omega and on Gamma on other nodes, plus
    # the initial error, and the error without the time step part
    from semilinear import DEFAULTS, extrapolated
    ref, exact = extrapolated({**DEFAULTS, "m": 0, "compact": True, "sigma": 0.1, "fine": 1.0}, np.zeros((0, 1)))
    size = ref.norm(exact[0])
    points = []
    for r in [r for f in files for r in load(f)]:
        k, tau = r["steps"], r["t"][-1] / r["config"]["N"]
        d = [tau * np.sum(np.array(k[q], dtype=float)) for q in ("boundary", "check")]
        points.append([r["config"]["alpha"], d[0] / size[-1], r["from_boundary"][-1], d[1] / size[-1] + r["fit_error"] * size[0] / size[-1], r["error_projection"][-1]])
    points = np.array([q for q in points if np.all(np.isfinite(q))], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    for ax, i, title in ((axes[0], 1, "boundary values only"), (axes[1], 3, "whole defect")):
        x, y = 100 * points[:, i], 100 * points[:, i + 1]
        lo, hi, bottom, top = 0.6 * x.min(), 1.6 * x.max(), 0.5 * y.min(), 1.6 * y.max()
        for q in (1, 0.1, 0.01):  # labels where the lines leave the axes
            ax.plot([lo, hi], [q * lo, q * hi], color="0.75", lw=1, zorder=1)
            right = q * hi < top
            ax.annotate(rf"$\times {q:g}$", (hi, q * hi) if right else (top / q, top), xytext=(4, 0) if right else (0, 3), textcoords="offset points", fontsize=11,
                        color=MUTED, ha="left" if right else "center", va="center" if right else "bottom", annotation_clip=False)
        for a, mark, label in ((0, "o", r"$L^2(\Gamma)$"), (1, "s", r"$H^1(\Gamma)$")):
            on = points[:, 0] == a
            ratio = y[on] / x[on]
            ax.plot(x[on], y[on], mark, ms=8, color=SLOTS[a], mec="white", mew=1, zorder=3, label=f"{label}: {ratio.min():.2g} to {ratio.max():.2g}")
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(bottom, top))
        ax.set_title(title, fontsize=12, color=MUTED, pad=20)
        ax.legend(title="error / defect", loc="lower right", fontsize=11, title_fontsize=11, frameon=True, framealpha=1, edgecolor="none")
        grid(ax)
    axes[0].set(xlabel=r"accumulated boundary defect [\% of the solution]", ylabel="error caused by the\nboundary values at $T$ [\\%]")
    axes[1].set(xlabel=r"accumulated defect [\% of the solution]", ylabel="error at $T$ without\nthe time step part [\\%]")
    fig.tight_layout(w_pad=3)
    save(fig, name)


def corner_errors_plot(file, name, net="{}", N=240, eps=1e-4, zoom=0.1):
    # semilinear equation (semilinear_corner.py), one parametrization with both norms: p over time, below the pointwise error of (p, v)
    # against the midpoint solution with the same time step, i.e. without the time step part
    from semilinear import DEFAULTS, extrapolated, initial_pulse, reference
    from semilinear_corner import DEFAULTS as RUN, build
    problem = {**DEFAULTS, "m": 0, "compact": True, "sigma": 0.1, "fine": 1.0}
    runs = [r for r in load(file) if (r["config"]["N"], r["config"]["eps"]) == (N, eps) and r["config"].get("net", {}) == json.loads(net)
            and r["config"].get("seed", 0) == 0 and np.all(np.isfinite(r["error"]))]
    runs = {r["config"]["alpha"]: r for r in runs}  # alpha = 0: L2(Gamma), 1: H1(Gamma); the last run of each norm
    (ref, exact), midpoint = extrapolated(problem, np.zeros((0, 1))), reference(problem, N, np.zeros((0, 1)))[1][0]
    d, exact, t = ref.domain, exact[0], runs[0]["t"]
    now, errors = ref.norm(exact), {}
    for a, r in sorted(runs.items()):
        network, states = build({**RUN, **r["config"]}, *initial_pulse(problem))[0], np.load(r["frames_file"])
        u = np.array([np.asarray(network.values(q, jnp.array(d.x))[0]) for q in states[(len(states) - 1) // len(t)::(len(states) - 1) // len(t)]])
        errors[a] = np.sqrt(np.sum((u - midpoint) ** 2, axis=-1))
        assert np.allclose(np.sqrt(errors[a] ** 2 @ d.mass) / now, r["error_projection"], rtol=1e-3)

    def bound(share, part=1.0):
        # value that the error exceeds only on this share of the area (of the nodes with part = 1), largest value over all times and both norms
        w, values = d.mass * part, []
        for e in np.concatenate(list(errors.values())):
            order = np.argsort(-e)
            values.append(e[order][np.searchsorted(np.cumsum(w[order]), share * w.sum())])
        return max(values)
    p_max, e_max, near_max = 0.7 * np.abs(exact[:, :, 0]).max(), bound(0.01), bound(0.05, np.hypot(*d.x) < zoom)
    fig, axes = plt.subplots(3, len(t), figsize=(2.75 * len(t) + 1.6, 8.4), layout="constrained")
    for j, time in enumerate(t):
        im = _field(axes[0, j], d, exact[j, :, 0], p_max)
        axes[0, j].set_title(rf"$t = {time:g}$", fontsize=14)
        for i, (a, e) in enumerate(errors.items(), 1):
            im_e = _field(axes[i, j], d, e[j], e_max, "Blues")
            axes[i, j].set_title(rf"{100 * runs[a]['error_projection'][j]:.1f}\,\%", fontsize=13)
            inset = axes[i, j].inset_axes([0.56, 0.02, 0.42, 0.42])  # the free quadrant: the same error within |x| < zoom
            im_near = _field(inset, d, e[j], near_max, "Oranges")
            inset.set(xlim=(-zoom, zoom), ylim=(-zoom, zoom))
            for side in inset.spines.values():
                side.set(visible=True, color=MUTED, lw=0.8)
    fig.colorbar(im, ax=axes[0], shrink=0.8, pad=0.01, extend="both")
    fig.colorbar(im_near, ax=axes[1:], shrink=0.6, pad=0.01, extend="max", label=rf"error, $|x|, |y| < {zoom:g}$ (small images)")
    fig.colorbar(im_e, ax=axes[1:], shrink=0.6, pad=0.01, extend="max", label=r"error $(|e_p|^2 + |e_v|^2)^{1/2}$, whole domain")
    fig.suptitle(rf"{runs[0]['n_params']} parameters, $\tau = {problem['T'] / N:g}$, $\varepsilon = {power(eps)}$; percentages: relative error without the "
                 "time step part", fontsize=13, color=MUTED)
    for ax, label in zip(axes[:, 0], ("solution $p$", r"error with $L^2(\Gamma)$", r"error with $H^1(\Gamma)$")):
        ax.set_ylabel(label, fontsize=15)
    save(fig, name)


def centers_plot(file, name, N=120, eps=1e-4):
    # log-polar inputs log sqrt(|x - c|^2 + d^2) whose centre c starts at a random point (semilinear_networks.py): distance of c(t) to the
    # corner for all seeds, and below the part of the solution that is within 0.1 of the corner
    from semilinear import DEFAULTS, reference
    from semilinear_networks import Flexible
    ref, u = reference({**DEFAULTS, "m": 0, "compact": True, "sigma": 0.1, "fine": 1.0, "frames": 24}, 480, np.zeros((0, 1)))
    near = np.hypot(*ref.domain.x) < 0.1
    part = np.sqrt(np.sum(u[0] ** 2, axis=-1) @ (ref.domain.mass * near)) / ref.norm(u[0])
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.2), sharex=True, height_ratios=[2, 1])
    seeds = set()
    for r in load(file):
        c = r["config"]
        if c["kind"] != "flexible" or c["net"] != {"polar": 1, "floor": 0.01, "centers": "random"} or (c["N"], c["eps"]) != (N, eps) or r["n_params"] > 2500:
            continue
        n, F = Flexible(c["width"], c["depth"], **c["net"]), np.load(r["frames_file"])
        q = F[:, n.offsets[len(n.hidden)]:n.offsets[len(n.hidden) + 1]]
        axes[0].semilogy(np.linspace(0, r["t"][-1], len(F)), np.hypot(*q.T), color=SLOTS[c["alpha"]], marker="os"[c["alpha"]], ms=4, lw=1.6)
        seeds.add(c.get("seed", 0))
    for a, label in ((0, r"$L^2(\Gamma)$"), (1, r"$H^1(\Gamma)$")):
        axes[0].plot([], [], color=SLOTS[a], marker="os"[a], ms=6, lw=1.6, label=label)
    axes[0].set_ylabel("distance of the learned\ncenter to the corner")
    axes[0].legend(loc="upper right", fontsize=12)
    axes[1].plot(np.linspace(0, 1.2, 25), 100 * np.concatenate([[0.0], part]), color=MUTED, lw=2)
    axes[1].set(xlabel=r"$t$", ylabel="solution within 0.1\nof the corner [\\%]", xlim=(0, 1.2), ylim=(0, None))
    for ax in axes:
        grid(ax)
    k = len(seeds)
    axes[0].set_title(f"Log-polar inputs, {k} random start{'s' if k > 1 else ''} per norm", fontsize=12, color=MUTED)
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=1.2)
    save(fig, name)


def traces_plot(file, name):
    # semilinear equation, all runs (semilinear_corner.py traces): error at T that the boundary values of the network cause, over three norms of
    # their time integral G = int_0^T p dt on Gamma. By the Dirichlet principle this error is at least |G|_{H^{1/2}(Gamma)} (line in the middle)
    runs, fig = load(file), plt.figure(figsize=(13.2, 4.6))
    axes = fig.subplots(1, 3, sharey=True)
    y = np.array([100 * r["from_boundary"] for r in runs])
    x = np.array([[100 * v for v in r["integral"][-1]] for r in runs])
    alpha = np.array([r["config"]["alpha"] for r in runs])
    names = [r"$\|G\|_{L^2(\Gamma)}$", r"$|G|_{H^{1/2}(\Gamma)}$", r"$|G|_{H^1(\Gamma)}$"]
    for i, ax in enumerate(axes):
        for a, mark, label in ((0, "o", r"runs with $L^2(\Gamma)$"), (1, "s", r"runs with $H^1(\Gamma)$")):
            ax.plot(x[alpha == a, i], y[alpha == a], mark, ms=8, color=SLOTS[a], mec="white", mew=1, label=label, zorder=3)
        lo, hi = 0.7 * x[:, i].min(), 1.4 * x[:, i].max()
        if i == 1:
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.2, label="lower bound", zorder=2)
        ratio = y / x[:, i]
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), xlabel=names[i] + r" [\% of the solution]",
               title=rf"error / norm: {ratio.min():.2g} to {ratio.max():.2g}")
        ax.title.set(fontsize=12, color=MUTED)
        grid(ax)
    axes[0].set_ylabel("error caused by the\nboundary values at $T$ [\\%]")
    axes[1].legend(loc="lower right", fontsize=11)
    fig.tight_layout(w_pad=1.5)
    save(fig, name)


def accumulated_trace_plot(files, name):
    # semilinear equation: G(s) = int_0^T p dt on the two walls over the signed distance s to the corner, for pairs of runs that differ only in
    # the norm of the boundary term. The error of v is at least the H^{1/2}(Gamma) seminorm of G
    from semilinear_corner import DEFAULTS, PROBLEM, build, initial_pulse
    omega, psi0, u0 = initial_pulse({**PROBLEM, "m": 0, "compact": True, "sigma": 0.1})
    r = np.concatenate([[0.0], np.geomspace(1e-4, 1.2, 600)])
    walls = [np.array([r, 0 * r]), np.array([r * np.cos(omega), r * np.sin(omega)])]
    s = np.concatenate([-r[::-1], r])
    x = np.concatenate([walls[0][:, ::-1], walls[1]], axis=1)
    runs = {json.dumps(q["config"], sort_keys=True): q for f in files for q in load(f)}
    want = [(dict(kind="mlp", width=32, n_interior=7000, n_boundary=3500, N=60, eps=1e-4), r"sine network, 3363 parameters, $\tau = 0.02$"),
            (dict(kind="flexible", width=24, depth=4, net={}, N=120, eps=1e-4), r"sine network, 1947 parameters, $\tau = 0.01$"),
            (dict(kind="flexible", width=23, depth=4, net={"polar": 1}, N=120, eps=1e-4), r"log-polar inputs, 1869 parameters, $\tau = 0.01$")]
    fig = plt.figure(figsize=(13.2, 4.2))
    axes = fig.subplots(1, len(want), sharey=True)
    for ax, (c, title) in zip(axes, want):
        for a in (0, 1):
            q = runs[json.dumps({**c, "alpha": a}, sort_keys=True)]
            network, frames = build({**DEFAULTS, **q["config"]}, omega, psi0, u0)[0], np.load(q["frames_file"])
            p = np.array([np.asarray(network.values(f, x)[0][:, 0]) for f in frames])
            p, dt = p - p[0], q["t"][-1] / (len(frames) - 1)
            G = dt * (p.sum(0) - (p[0] + p[-1]) / 2)
            ax.plot(s, 100 * G / 0.1, color=SLOTS[a], lw=1.8, label=[r"$L^2(\Gamma)$", r"$H^1(\Gamma)$"][a], zorder=3 - a)
        ax.set(xlim=(-0.6, 0.6), xticks=[-0.4, -0.2, 0, 0.2, 0.4], xlabel="signed distance to the corner")
        ax.set_title(title, fontsize=12, color=MUTED)
        grid(ax)
    axes[0].set_ylabel(r"$G / \max \psi_0$ [\%], \ $G = \int_0^T p \, dt$")  # max psi_0 = sigma = 0.1
    axes[0].legend(fontsize=12)
    fig.tight_layout(w_pad=1.5)
    save(fig, name)


def few_parameters_plot(name):
    # pulse at the corner: error at T without the time step part over the number of parameters that evolve in time, tau = 0.005
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    path = lambda f: os.path.join(folder, f)
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    last = lambda r: 100 * r["error_projection"][-1]
    nets = [r for r in load(path("effort.jsonl")) + load(path("corner_convergence_gn5.jsonl")) if r["config"].get("alpha") == 1 and r["config"]["N"] == 240
            and r["config"]["eps"] == 1e-5 and r["config"].get("T", 1.2) == 1.2 and r["config"].get("kind", "mlp") == "mlp"]
    small = [r for f in ("small.jsonl", "convergence_grid_j5.jsonl") if os.path.exists(path(f)) for r in load(path(f))
             if r["config"]["alpha"] == 1 and r["config"]["N"] == 240 and r["config"]["eps"] == 1e-4 and r["config"]["kind"] == "fourier"]
    linear = json.load(open(path("pod.json")))
    curved = [r for r in load(path("manifold.jsonl")) if r["N"] == 240]
    best = {}
    for r in curved:
        n, e = r["config"]["n"], 100 * r["test"]["network"][-1]
        best[n] = min(best.get(n, np.inf), e)
    ax.plot(*zip(*[(r["n_params"], last(r)) for r in nets]), "D", ms=7, color=SLOTS[2], label="sine networks, all weights evolve")
    ax.plot(*zip(*[(r["n_params"], last(r)) for r in small]), "^", ms=8, color=SLOTS[3], label="Fourier features and tanh network, all weights evolve")
    ax.plot([int(n) for n in linear], [100 * linear[n]["network"][-1] for n in linear], "o-", ms=7, lw=2, color=SLOTS[0], label="linear: POD modes of 48 other solutions")
    if os.path.exists(path("eigenbasis.json")):
        free = json.load(open(path("eigenbasis.json")))["test case"]
        ax.plot([int(n) for n in free], [100 * e[-1] for e in free.values()], "v-", ms=7, lw=2, color=SLOTS[4], label="linear: eigenfunctions of the Laplacian, no training")
    ax.plot(sorted(best), [best[n] for n in sorted(best)], "s-", ms=7, lw=2, color=SLOTS[1], label="nonlinear: pretrained manifold")
    rest = [(r["config"]["n"], 100 * r["test"]["network"][-1]) for r in curved if 100 * r["test"]["network"][-1] > best[r["config"]["n"]]]
    if rest:
        ax.plot(*zip(*rest), "s", ms=6, mfc="none", color=SLOTS[1], label="the same, other seeds and trainings")
    ax.set(xscale="log", yscale="log", xlabel="number of parameters that evolve in time", ylabel=r"error at $t = 1.2$ without time step part [\%]")
    ticks = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    ax.set_xticks(ticks, [str(k) for k in ticks])
    ax.set_xticks([], minor=True)
    grid(ax)
    ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    save(fig, name)


def corner_plateau_plot(file, name):
    # variants of the H1(Gamma) run at the corner up to t = 0.6 (corner_plateau.py): error, defect and rejected updates
    from corner_plateau import BASE, VARIANTS
    sort = lambda c: json.dumps(c, sort_keys=True)
    runs = {sort(r["config"]): r for r in load(file)}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    smooth = lambda v, k: np.convolve(np.asarray(v, float), np.ones(k) / k, mode="valid")
    for i, (label, change) in enumerate(VARIANTS.items()):
        r = runs.get(sort({**BASE, **change}))
        if r is None:
            continue
        color, marker = (INK, "o") if i == 0 else (SLOTS[i - 1], MARKERS[i])
        tau = r["config"]["T"] / r["config"]["N"]
        if not np.all(np.isfinite(r["error"])):
            label += f" (diverged at $t = {tau * len(r['steps']['defect']):.2f}$)"
        axes[0].plot(r["t"], 100 * np.array(r["error"]), color=color, marker=marker, ms=7, lw=2,
                     label=f"{label} ({r['n_params']} parameters)" if "width" in change else label)
        for ax, key, k in ((axes[1], "defect", 5), (axes[2], "rejected", 10)):
            v = smooth(r["steps"][key], k)
            ax.plot(tau * (np.arange(len(v)) + (k + 1) / 2), v, color=color, lw=1.6)
    axes[0].set(xlabel="$t$", ylabel=r"relative error [\%]", title="error", xticks=[0.2, 0.4, 0.6], xlim=(0.15, 0.65))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=10.5, frameon=False)
    axes[1].set(xlabel="$t$", yscale="log", title="defect per step (mean over 5 steps)")
    axes[2].set(xlabel="$t$", title="rejected updates per step (mean over 10 steps)")
    for ax in axes:
        grid(ax)
    fig.tight_layout(w_pad=2, rect=(0, 0.13, 1, 1))
    save(fig, name)


def weight_plot(file, name):
    # over the weight beta of the boundary term, for L2(Gamma) and H1(Gamma): relative error and ||p||_{L2(Gamma)} at T
    # (lines: median over the seeds, small points: single runs, dashed: "balance", dotted: no boundary term), and the
    # error of the midpoint rule without network, i.e. of the time step alone
    runs = load(file)
    number = lambda r: r["config"]["beta"] if not isinstance(r["config"]["beta"], str) else -1
    quantities = [(lambda r: r["error"][-1], r"relative $L^2(\Omega)$ error at $T$"),
                  (lambda r: r["trace"][-1][0], r"$\|p\|_{L^2(\Gamma)}$ at $T$")]
    c, domain, speed, psi0, p0, _, _ = setup(runs[0]["config"])
    ev = Evaluation(domain, speed, psi0, p0, runs[0]["t"], c["K"])
    u = ev.reference.solve_midpoint(ev.a[:, :8], c["T"], c["N"], c["frames"])[-1]
    exact = ev.u[-1, :8]
    step_error = np.sqrt(np.mean(ev.reference.norms(u - exact) ** 2) / np.mean(ev.reference.norms(exact) ** 2))
    print(f"midpoint rule without network: {step_error:.3e}")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, (value, label) in zip(axes, quantities):
        for i, (alpha, text) in enumerate([(0, r"$L^2(\Gamma)$"), (1, r"$H^1(\Gamma)$")]):
            mine = [r for r in runs if r["config"]["alpha"] == alpha]
            betas = sorted({number(r) for r in mine if number(r) > 0})
            values = [[value(r) for r in mine if number(r) == b] for b in betas]
            ax.loglog(betas, [np.median(v) for v in values], marker=MARKERS[i], ms=8, lw=2, color=SLOTS[i], label=text)
            for b, v in zip(betas, values):
                if len(v) > 1:
                    ax.loglog([b] * len(v), v, marker=MARKERS[i], ms=4, ls="", color=SLOTS[i], alpha=0.45)
            balanced = [value(r) for r in mine if number(r) < 0]
            if balanced:
                ax.axhline(np.median(balanced), ls="--", lw=1.5, color=SLOTS[i], label=text + r", balanced $\beta_n$")
        none = [value(r) for r in runs if number(r) == 0]
        if none:
            ax.axhline(np.median(none), ls=":", lw=1.5, color=MUTED, label="no boundary term")
        ax.set_xlabel(r"weight $\beta$ of the boundary term")
        ax.set_ylabel(label)
        grid(ax)
    axes[0].axhline(step_error, ls="-", lw=1.2, color=INK, label="time step alone (no network)")
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{100 * v:g}" + r"\,\%")
    axes[0].yaxis.set_minor_formatter(lambda v, _: f"{100 * v:g}" + r"\,\%" if round(v / 10 ** np.floor(np.log10(v))) in (2, 5) else "")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=12)
    fig.tight_layout()
    save(fig, name)


if __name__ == "__main__":
    style()
    if sys.argv[1] == "corner_defects":
        corner_defects_plot(sys.argv[2])
        sys.exit()
    if sys.argv[1] == "few_parameters":
        few_parameters_plot(sys.argv[2])
        sys.exit()
    if sys.argv[1] == "corner_runs":
        corner_runs_plot(sys.argv[2])
        sys.exit()
    kind, file, name, *rest = sys.argv[1:]
    if kind == "corner_plateau":
        corner_plateau_plot(file, name)
    elif kind == "corner_convergence":
        options = dict(v.split("=") for v in rest if "=" in v)
        corner_convergence_plot([file, *[v for v in rest if "=" not in v]], name,
                                float(options["t"]) if "t" in options else None, options.get("main", "usual"))
    elif kind == "corner_split":
        corner_split_plot(file, name, *[int(v) for v in rest])
    elif kind == "corner_error":
        corner_error_plot(file, [name, *rest])
    elif kind == "corner_network":
        corner_network_plot(file, name, *[int(v) for v in rest])
    elif kind == "candidate":
        candidate_convergence_plot(file, name, rest[0])
    elif kind == "accumulated_trace":
        accumulated_trace_plot([file, *rest], name)
    elif kind == "traces":
        traces_plot(file, name)
    elif kind == "defects":
        defects_plot([file, *rest], name)
    elif kind == "corner_errors":
        corner_errors_plot(file, name, *rest[:1], *[int(v) for v in rest[1:]])
    elif kind == "centers":
        centers_plot(file, name)
    elif kind == "norms_convergence":
        norms_convergence_plot(file, name)
    elif kind == "parametrizations":
        parametrizations_plot(file, name)
    elif kind == "semilinear_gn5":
        candidate_convergence_plot(file, name, "Semilinear equation, sine network with 3363 parameters, Jacobian renewed after every update, at most 5 iterations per step",
                                   "linear equation", True)
    elif kind == "size":
        size_plot(file, [name, *rest])
    elif kind == "corner":
        corner_plot(file, name, rest[0])
    elif kind == "pool":
        pool_plot(file, [name, *rest])
    elif kind == "tau":
        tau_plot(file, name)
    elif kind == "lines":
        lines_plot(file, name, rest[0])
    elif kind == "scaling":
        scaling_plot(file, name, rest[0])
    elif kind == "solution":
        solution_plot(file, name, *[int(v) for v in rest])
    elif kind == "parameters":
        parameters_plot(file, name, *[int(v) for v in rest])
    elif kind == "sections":
        sections_plot(file, name, *[int(v) for v in rest])
    elif kind == "family":
        family_plot(file, name, *[int(v) for v in rest])
    elif kind == "weight":
        weight_plot(file, name)
    elif kind == "adaptive":
        adaptive_plot(file, name, rest[0], *[float(v) for v in rest[1:]])
