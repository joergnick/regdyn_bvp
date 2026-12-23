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


def candidate_convergence_plot(file, name, title):
    # corner_convergence_gn5 for another parametrization (effort.py convergence): lines = file, dotted = 3363 parameters, solver gn5
    T, eps_all, steps = 1.2, [1e-4, 1e-5], [30, 60, 120, 240, 480]
    def table(path):
        return {(r["config"]["alpha"], r["config"]["N"], r["config"]["eps"]): r for r in (load(path) if os.path.exists(path) else [])}
    runs, old = table(file), table(os.path.join(os.path.dirname(file), "corner_convergence_gn5.jsonl"))
    error = lambda d, a, N, e: 100 * d[a, N, e]["error"][-1]
    thin = dict(lw=1.3, ls=":", ms=4, alpha=0.9)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.4), sharey=True)
    alone = {N: 100 * r["error_time"][-1] for d in (old, runs) for (_, N, _), r in d.items()}
    for a, norm in enumerate([r"$L^2(\Gamma)$", r"$H^1(\Gamma)$"]):
        top, bottom = axes[:, a]
        top.loglog([T / N for N in steps], [alone[N] for N in steps], color=MUTED, lw=1.5, ls="--", label="time step alone")
        for ax, outer, inner, x, colors, marks in ((top, eps_all, steps, lambda N, e: T / N, sequential(5)[3:], "os"),
                                                   (bottom, steps, eps_all, lambda N, e: e, sequential(6)[1:], "^Dosv")):
            for o, color, mark in zip(outer, colors, marks):
                pair = (lambda i, o=o: (i, o)) if ax is top else (lambda i, o=o: (o, i))
                for d, style in ((runs, dict(lw=2, ms=7)), (old, thin)):
                    points = [(x(*pair(i)), error(d, a, *pair(i))) for i in inner if (a, *pair(i)) in d and np.isfinite(error(d, a, *pair(i)))]
                    if points:
                        label = (rf"$\varepsilon = {power(o)}$" if ax is top else rf"$N = {o}$") if d is runs else None
                        ax.loglog(*zip(*points), color=color, marker=mark, label=label, **style)
            ax.plot([], [], color=MUTED, **thin, label="sine network, 3363 parameters")
            ax.set_xticks([], minor=True)
            ax.legend(fontsize=11, loc="lower right")
            grid(ax)
        top.set(title=norm, xlabel=r"time step $\tau$", xlim=(0.0021, 0.048), ylim=(0.8, 110))
        top.set_xticks([T / N for N in steps[::-1]], [f"{T / N:g}" for N in steps[::-1]])
        bottom.set(xlabel=r"$\varepsilon$", xlim=(0.6e-5, 1.5e-2), xticks=eps_all)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"relative error at $t = 1.2$ [\%]")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(w_pad=2, h_pad=2)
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
