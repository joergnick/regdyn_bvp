import json
import os
import sys

from jax import numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from plots import INK, MARKERS, MUTED, SLOTS, _field, grid, load, save, sequential, style
from semilinear import DEFAULTS, evaluation_parameters, extrapolated, setup

# Figures for semilinear.py
# usage: python semilinear_plots.py solution results/semilinear.jsonl name '{"N": 200, "alpha": 1, ...}'
#        python semilinear_plots.py effect results/semilinear.jsonl name '{...}'   change of p by the bumps, network and reference
#        python semilinear_plots.py study results/semilinear.jsonl name [a_max]   error over width, t and effect of a
#        python semilinear_plots.py convergence results/semilinear_convergence.jsonl name   error over tau, without bumps
#        python semilinear_plots.py convergence_eps results/semilinear_m2.jsonl name   error over tau, a line per eps
#        python semilinear_plots.py norms results/semilinear_norms.jsonl name  L2(Gamma) against H1(Gamma) without bumps

NORMS = {0: (r"$L^2(\Gamma)$", SLOTS[0], MARKERS[0]), 1: (r"$H^1(\Gamma)$", SLOTS[1], MARKERS[1])}


def full(r):
    return {**DEFAULTS, **r["config"]}


def pc(r, key="error"):
    return 100 * np.array(r[key])  # (parameters a, times)


def solution(file, name, selection):
    # p of the reference and of the network and the error of p at the final time, for a = 0, a Sobol point and a = (1, ..., 1)
    r = next(r for r in load(file) if all(full(r)[k] == v for k, v in json.loads(selection).items()))
    c, _, _, speed, network = setup(r["config"])
    a = evaluation_parameters(c)
    ref, exact = extrapolated(c, a)
    x, params = jnp.array(ref.domain.x), np.load(r["frames_file"])
    middle = 1 + int(np.argmax(np.array(r["effect_of_a"])[1:-2, -1]))  # the Sobol point with the largest effect
    shown = [(0, "$a = 0$"), (middle, "random $a$"), (a.shape[1] - 2, r"$a = (1, \dots, 1)$")]
    times = [len(r["t"]) // 2, len(r["t"]) - 1]
    fig, axes = plt.subplots(len(shown), 1 + 3 * len(times), figsize=(19, 8.6), constrained_layout=True)
    limit = float(np.abs(exact[:, times[-1], :, 0]).max())
    change = lambda k: np.asarray(speed(x, jnp.repeat(jnp.array(a[:, k])[:, None], x.shape[1], axis=1))) - 1
    largest = max(np.abs(change(k)).max() for k, _ in shown)  # the bumps overlap
    for row, (k, label) in zip(axes, shown):
        z = jnp.concatenate([x, jnp.repeat(jnp.array(a[:, k])[:, None], x.shape[1], axis=1)])
        im0 = _field(row[0], ref.domain, change(k), largest, "RdBu_r")
        row[0].set_ylabel(label)
        for j, i in enumerate(times):
            u, v = np.asarray(network.values(params[i + 1], z)[0])[:, 0], exact[k, i, :, 0]
            e = pc(r)[k, i]
            for ax, q, bound in zip(row[1 + 3 * j:], (v, u, u - v), (limit, limit, limit / 15)):
                im = _field(ax, ref.domain, q, bound, "RdBu_r")
                if bound == limit:
                    im1 = im
            row[3 + 3 * j].set_title(rf"error ${e:.1f}\,\%$", fontsize=12)
    axes[0, 0].set_title("$c - 1$")
    for j, i in enumerate(times):
        axes[0, 1 + 3 * j].set_title(rf"reference $p$, $t = {r['t'][i]:.1f}$", fontsize=12)
        axes[0, 2 + 3 * j].set_title("network", fontsize=12)
    fig.colorbar(im0, ax=axes[:, 0], shrink=0.9, location="bottom",
                 ticks=[-round(0.8 * largest, 2), 0, round(0.8 * largest, 2)])
    fig.colorbar(im1, ax=axes[:, 1:-1], shrink=0.4, location="bottom", label="$p$")
    fig.colorbar(im, ax=axes[:, -1], shrink=0.9, location="bottom", label="error of $p$")
    save(fig, name)


def effect(file, name, selection):
    # what the bumps change at the final time: p(a) - p(0) of the reference and of the network (each minus its own solution
    # for a = 0), and the error of p on the same colour scale
    r = next(r for r in load(file) if all(full(r)[k] == v for k, v in json.loads(selection).items()))
    c, _, _, speed, network = setup(r["config"])
    a = evaluation_parameters(c)
    ref, exact = extrapolated(c, a)
    x, params, size = jnp.array(ref.domain.x), np.load(r["frames_file"])[-1], np.array(r["effect_of_a"])[:, -1]
    sobol = 1 + np.argsort(size[1:1 + c["K"]])[::-1]
    vertex = 1 + c["K"] + int(np.argmax(size[1 + c["K"]:-2]))
    shown = [(sobol[0], "random $a$"), (sobol[1], "random $a$"), (vertex, r"random corner, $a_j = \pm 1$"), (len(size) - 2, r"$a = (1, \dots, 1)$")]
    field = lambda k: jnp.concatenate([x, jnp.repeat(jnp.array(a[:, k])[:, None], x.shape[1], axis=1)])
    p = {k: np.asarray(network.values(params, field(k))[0])[:, 0] for k in [0] + [k for k, _ in shown]}
    fig, axes = plt.subplots(len(shown), 5, figsize=(15.5, 12.5), constrained_layout=True)
    limit = float(np.abs(exact[:, -1, :, 0]).max())
    for row, (k, label) in zip(axes, shown):
        change, v = np.asarray(speed(x, field(k)[2:])) - 1, exact[k, -1, :, 0]
        row[0].set_ylabel(label)
        bound = float(np.abs(v - exact[0, -1, :, 0]).max())  # own scale in every row
        images = [_field(row[0], ref.domain, change, np.abs(change).max(), "RdBu_r"), _field(row[1], ref.domain, v, limit, "RdBu_r")]
        for ax, q in zip(row[2:], (v - exact[0, -1, :, 0], p[k] - p[0], p[k] - v)):
            images.append(_field(ax, ref.domain, q, bound, "RdBu_r"))
        for im, ax, m in ((images[0], row[0], np.abs(change).max()), (images[1], row[1], limit), (images[4], row[4], bound)):
            fig.colorbar(im, ax=ax, shrink=0.75, ticks=[-float("%.1g" % (0.65 * m)), 0, float("%.1g" % (0.65 * m))])
        row[2].set_title(rf"${100 * size[k]:.1f}\,\%$ of the solution", fontsize=12)
        row[4].set_title(rf"${pc(r)[k, -1]:.1f}\,\%$ of the solution", fontsize=12)
    for ax, title in zip(axes[0], ("$c - 1$", "reference $p(a)$", "reference $p(a) - p(0)$", "network $p(a) - p(0)$", "error of $p(a)$")):
        ax.set_title(title + ("\n" + ax.get_title() if ax.get_title() else ""), fontsize=12)
    save(fig, name)


def study(file, name, a_max="0.015"):
    # N = 100, network without singular functions, both norms: error over the width of the network (every point one a), its
    # part from the boundary values, error over t and against the effect of a for the widest network
    runs = [r for r in load(file) if np.isfinite(pc(r)).all() and full(r)["a_max"] == float(a_max) and full(r)["vertices"] == 8
            and full(r)["corner_terms"] == 0 and full(r)["N"] == 100 and full(r)["eps"] == 1e-4
            and (full(r)["split"] or full(r)["alpha"] == 0)]  # H1(Gamma) without split: some steps did not converge
    widths = sorted({full(r)["width"] for r in runs})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)
    for alpha, (label, color, marker) in NORMS.items():
        group = [r for r in runs if full(r)["alpha"] == alpha]
        for i, r in enumerate(group):
            x, e = widths.index(full(r)["width"]) + (0.2 if alpha else -0.2) + 0.09 * (full(r)["seed"] - 0.5), pc(r)[:, -1]
            axes[0].scatter(np.full(len(e), x), e, marker=marker, s=26, color=color, alpha=0.45, lw=0, label=label if i == 0 else None)
            axes[0].plot([x - 0.04, x + 0.04], [100 * r["from_boundary"][-1]] * 2, color=color, lw=3)
        for i, r in enumerate(r for r in group if full(r)["width"] == widths[-1]):
            axes[1].plot(r["t"], pc(r).max(axis=0), marker=marker, ms=7, lw=2, color=color, label=label + ", worst $a$" if i == 0 else None)
            axes[1].plot(r["t"], np.sqrt(np.mean(pc(r) ** 2, axis=0)), marker=marker, ms=5, lw=1.4, ls=":", color=color,
                         label=label + ", rms over $a$" if i == 0 else None)
            axes[2].scatter(pc(r, "effect_of_a")[1:, -1], pc(r)[1:, -1], marker=marker, s=38, color=color, alpha=0.75, lw=0,
                            label=label if i == 0 else None)
    axes[0].plot([], [], color=MUTED, lw=3, label="boundary values alone, $a = 0$")
    axes[0].axhline(5, color=MUTED, lw=1.2, ls="--")
    axes[0].set_xticks(range(len(widths)), [f"width {w}" for w in widths])
    axes[0].set(ylabel=r"error at $T$, all tested $a$ [\%]", xlim=(-0.5, len(widths) - 0.5), ylim=(0, None))
    axes[1].set(xlabel="$t$", ylabel=rf"error, width {widths[-1]} [\%]", ylim=(0, None))
    top = axes[2].get_xlim()[1]
    axes[2].plot([0, top], [0, top], ":", color=MUTED, lw=1.4, label="solution for $a = 0$ used instead")
    axes[2].set(xlabel=r"change of the solution by $a$ [\%]", ylabel=rf"error at $T$, width {widths[-1]} [\%]", xlim=(0, top),
                ylim=(0, 1.5 * max(pc(r)[:, -1].max() for r in runs)))
    for ax in axes:
        grid(ax)
    axes[0].set_ylim(0, 1.45 * max(pc(r)[:, -1].max() for r in runs))
    for ax in axes:
        ax.legend(fontsize=11, loc="upper left" if ax is axes[1] else "upper right",
                  **(dict(frameon=True, framealpha=1, edgecolor="none") if ax is axes[2] else {}))
    save(fig, name)


def convergence(file, name, time="-1"):
    # error over tau for both norms, eps = 1e-4, without bumps; dashed: midpoint rule without network
    runs, k = [r for r in load(file)], int(time)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    values = lambda r: (100 * r["error"][0][k], 100 * r["from_boundary"][k])
    steps = {full(r)["N"]: 100 * r["error_time"][0][k] for r in runs}
    taus = lambda Ns: [full(runs[0])["T"] / N for N in Ns]
    for alpha, (label, color, marker) in NORMS.items():
        group = sorted([r for r in runs if full(r)["alpha"] == alpha and np.isfinite(values(r)[0])], key=lambda r: full(r)["N"])
        for ax, i in zip(axes, (0, 1)):
            if group:
                ax.loglog(taus([full(r)["N"] for r in group]), [values(r)[i] for r in group], marker=marker, ms=8, lw=2, color=color,
                          label=label)
    N = np.array(sorted(steps))
    axes[0].loglog(taus(N), [steps[n] for n in N], "--", color=MUTED, lw=1.6, label="midpoint rule without network")
    axes[0].set_ylabel(rf"relative error at $t = {runs[0]['t'][k]:g}$ [\%]")
    axes[1].set_ylabel(r"error from the boundary values alone [\%]")
    for ax, ticks in zip(axes, ([1, 2, 5, 10, 20, 50, 100], [0.1, 0.2, 0.5, 1, 2, 5, 10, 20])):
        low, high = ax.get_ylim()
        ax.set_xticks(taus(N), [f"{t:g}" for t in taus(N)])
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set(xlabel=r"time step $\tau$", ylim=(low, high))
        grid(ax)
        ax.legend(fontsize=11)
    save(fig, name)


def convergence_eps(file, name, time="-1"):
    # error over tau, one line per eps, one panel per norm; error = root mean square over the tested a
    runs, k = load(file), int(time)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True, sharey=True)
    rms = lambda r, key="error": np.sqrt(np.mean(pc(r, key)[:, k] ** 2))
    epsilons, tau = [1e-3, 1e-4, 1e-5, 1e-6], lambda r: full(r)["T"] / full(r)["N"]
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(epsilons)))
    alone = sorted({tau(r): rms(r, "error_time") for r in runs}.items())
    for ax, alpha in zip(axes, (0, 1)):
        ax.loglog(*zip(*alone), "--", color=MUTED, lw=1.6, label="time step alone")
        for eps, color, marker in zip(epsilons, colors, "o^sD"):
            group = sorted((tau(r), rms(r)) for r in runs if full(r)["alpha"] == alpha and full(r)["eps"] == eps and np.isfinite(rms(r)))
            if group:
                ax.loglog(*zip(*group), marker=marker, ms=8, lw=2, color=color, label=rf"$\varepsilon = 10^{{{round(np.log10(eps))}}}$")
        ax.set_xticks([t for t, _ in alone], [f"{t:g}" for t, _ in alone])
        ax.set(xlabel=r"time step $\tau$", title=NORMS[alpha][0], ylim=(0.2, 200))
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100], ["0.5", "1", "2", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        grid(ax)
        ax.legend(fontsize=11, loc="lower right")
    axes[0].set_ylabel(rf"relative error at $t = {runs[0]['t'][k]:g}$" + (r", rms over $a$" if full(runs[0])["m"] else "") + r" [\%]")
    save(fig, name)


def norms(file, name):
    # every run with N = 240: error at T, the part of it that the wrong boundary values cause, and |p|_{H1(Gamma)}
    runs = [r for r in load(file) if full(r)["N"] == 240 and np.isfinite(r["error"][0][-1])]
    cases = [(180, 32, 0, "flat wall\nwidth 32"), (270, 24, 0, "corner\nwidth 24"), (270, 32, 0, "corner\nwidth 32")]
    panels = [(r"relative error at $T$ [\%]", lambda r: 100 * r["error"][0][-1]),
              (r"error from the boundary values alone [\%]", lambda r: 100 * r["from_boundary"][-1] if "from_boundary" in r else np.nan),
              (r"$\|\partial_\tau p\|_{L^2(\Gamma)}$ at $T$ (exact: 0)", lambda r: r["trace"][0][-1][2])]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), constrained_layout=True)
    for ax, (label, value) in zip(axes, panels):
        for alpha, (norm, color, marker) in NORMS.items():
            points = [(k + (0.13 if alpha else -0.13), value(r)) for k, (omega, width, terms, _) in enumerate(cases) for r in runs
                      if (full(r)["omega"], full(r)["width"], full(r)["corner_terms"], full(r)["alpha"]) == (omega, width, terms, alpha)]
            if not points:
                continue
            ax.scatter(*np.array(points).T, marker=marker, s=75, color=color, alpha=0.8, lw=0, label=norm)
        ax.set_yscale("log")
        ax.set_xticks(range(len(cases)), [t for *_, t in cases], fontsize=11)
        ax.set(ylabel=label, xlim=(-0.5, len(cases) - 0.5))
        grid(ax)
    corner = next(r for r in runs if full(r)["omega"] == 270)
    axes[0].axhline(100 * corner["error_time"][0][-1], ls="--", lw=1.4, color=MUTED, label="time step alone (corner)")
    axes[0].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[1].set_yticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    axes[0].minorticks_off()
    axes[1].minorticks_off()
    axes[0].legend(fontsize=11)
    save(fig, name)


if __name__ == "__main__":
    style()
    {"solution": solution, "effect": effect, "study": study, "convergence": convergence, "convergence_eps": convergence_eps, "norms": norms}[sys.argv[1]](*sys.argv[2:])
