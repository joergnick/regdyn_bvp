import json
import os.path
import sys

import matplotlib.pyplot as plt
import numpy as np

from schroedinger_1d import FOLDER_2D as FOLDER

# Convergence plots of the network experiment of schroedinger_2d_slit_nn (fixed network and quadrature): the L2 error
# against the finite difference reference at the final time, (1) over the time step tau = T/N with one line per eps,
# (2) over eps with one line per tau. Reads the metrics written by solve_slit_nn (one json object per line).
# usage: python convergence_nn_slit.py results.jsonl [extra.jsonl ...]
# The lines are the runs with the baseline (10 x 10 nodes per panel, 4 hidden layers of width 20); the runs of the
# extra files (other quadrature or network) are added as open markers, one marker per configuration.

BASELINE = (10, 20, 4)  # nodes per panel (each direction), width, depth
MARKERS = ["s", "^", "D", "v", "P", "*", "h", "X"]


def load(files):
    # {(n_nodes, width, depth): {(tau, eps): (error at T, FD difference at T, T)}}
    groups = {}
    for file in files:
        for line in open(file):
            m = json.loads(line)
            c = m["config"]
            if (c.get("model") == "gauss" or c.get("gauss_steps", 5) != 5 or c.get("damping", 0.9) != 0.9
                    or c.get("recompute_jacobian", False)):
                continue
            T = m["t"][-1]
            group = groups.setdefault((c.get("n_nodes", 5), c.get("hidden_size", 20), c.get("depth", 4)), {})
            group[(T / c.get("N", 100), c.get("eps", 1e-2))] = (m["error"][-1], m["fd"][-1], T)
    return groups


def label(group):
    n_nodes, width, depth = group
    return f"{n_nodes} x {n_nodes} nodes, {depth} x {width} network"


def convergence_plots(file, *extra_files):
    groups = load([file] + [f for f in extra_files if os.path.exists(f)])
    runs = groups.pop(BASELINE)
    extras = list(groups.items())
    # all (tau, eps) of all configurations, so that extra runs at other values are shown as well
    keys = set(runs).union(*[set(other) for _, other in extras])
    taus, epss = sorted({k[0] for k in keys}), sorted({k[1] for k in keys})
    T = next(iter(runs.values()))[2]
    # error of the reference with step h: about |u_h - u_2h| / 3 (second order)
    fd_error = np.median([v[1] for v in runs.values()]) / 3

    def error(tau, eps):
        e = runs.get((tau, eps), (np.nan,))[0]
        return e if np.isfinite(e) and e < 10 else np.nan  # diverged runs are left out

    def diverged(tau, eps):
        e = runs.get((tau, eps), (0.0,))[0]
        return not (np.isfinite(e) and e < 10)

    for name, xs, lines, x_label, line_label, key in [
            ("tau", taus, epss, r"time step $\tau$", r"$\varepsilon$ = {:g}", lambda x, l: (x, l)),
            ("eps", epss, taus, r"regularization $\varepsilon$", r"$\tau$ = {:g}", lambda x, l: (l, x))]:
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        colors = plt.cm.Blues(np.linspace(0.45, 0.95, len(lines)))
        top = 1.5 * np.nanmax([error(*k) for k in runs] + [fd_error])
        for i, (color, l) in enumerate(zip(colors, lines)):
            ax.loglog(xs, [error(*key(x, l)) for x in xs], "o-", color=color, lw=2, ms=6, label=line_label.format(l))
            # diverged runs: crosses at the top edge, slightly shifted per line so that they do not overlap
            bad = np.array([x for x in xs if diverged(*key(x, l))])
            shift = 1 + 0.05 * (i - (len(lines) - 1) / 2)
            ax.loglog(bad * shift, [top] * len(bad), "x", color=color, ms=9, mew=2)
            # other configurations: open markers at the same (tau, eps)
            for marker, (group, other) in zip(MARKERS, extras):
                points = [(x, other[key(x, l)][0]) for x in xs
                          if key(x, l) in other and np.isfinite(other[key(x, l)][0])]
                if points:
                    ax.loglog(*zip(*points), marker, mfc="none", mec=color, ms=11, mew=1.8)
        ax.plot([], [], "x", color="0.3", ms=9, mew=2, label="diverged")
        for marker, (group, _) in zip(MARKERS, extras):
            ax.plot([], [], marker, mfc="none", mec="0.3", ms=11, mew=1.8, label=label(group))
        ax.axhline(fd_error, color="0.5", ls="--", lw=1.2, label="FD reference error (est.)")
        if name == "tau":
            x = np.array([taus[0], taus[-1]])
            ax.loglog(x, 0.5 * fd_error * (x / x[0]) ** 2, ":", color="0.4", lw=1.2, label=r"$\mathcal{O}(\tau^2)$")
        ax.set_xlabel(x_label)
        ax.set_ylabel(rf"$\|u - u_{{FD}}\|_{{L^2}}$ at $t = {T:g}$")
        ax.grid(True, which="both", color="0.9", lw=0.6)
        ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        ax.set_title(f"lines: {label(BASELINE)}" + ("; open markers: other configurations" if extras else ""),
                     fontsize=10)
        fig.tight_layout()
        out = os.path.join(FOLDER, f"convergence_nn_slit_{name}.png")
        fig.savefig(out, dpi=150)
        print(out)
    # table of the errors
    print("eps \\ tau " + " ".join(f"{t:9.5f}" for t in taus))
    for e in epss:
        print(f"{e:9.0e} " + " ".join(f"{error(t, e):9.3e}" for t in taus))


def function_self_convergence(series):
    # ||u_tau - u_tau/2||_L2 at t = T on a grid of Omega (h = 0.05, the box of the network), for comparison with the
    # parameter differences: the function can converge although the (non-unique) parameters do not
    from NN_complex import make_forward_re_im
    from schroedinger_2d_slit_nn import BOX, SLIT, STRIP
    import jax.numpy as jnp
    h = 0.05
    gx, gy = np.arange(BOX[0], BOX[1] + h / 2, h), np.arange(BOX[2], BOX[3] + h / 2, h)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    inside = ~((np.abs(X) < STRIP / 2) & (np.abs(Y) > SLIT / 2))
    xs = jnp.array(np.stack([X[inside], Y[inside]]))
    result = {}
    for (group, eps), runs in series:
        forward, _ = make_forward_re_im(2, group[1], depth=group[2])
        taus = sorted(runs)
        u = {t: np.array(forward(jnp.array(runs[t]), xs)).ravel() for t in taus}
        result[(group, eps)] = [np.sqrt(np.sum(np.abs(u[t] - u[s]) ** 2) * h ** 2) for s, t in zip(taus[:-1], taus[1:])]
    return result


def parameter_convergence(files):
    # Self convergence of the final weights in tau, for each eps (and configuration) separately: the relative
    # difference to the run with the smallest tau, |theta_tau - theta_ref| / |theta_ref|, and between successive step
    # sizes, |theta_tau - theta_tau/2| / |theta_tau/2|. Separate image (convergence_nn_slit_params.png).
    from schroedinger_2d_slit_nn import final_weights_file
    weights = {}  # {(configuration, eps): {tau: theta}}
    for file in files:
        for line in open(file):
            m = json.loads(line)
            c = m["config"]
            if (c.get("model") == "gauss" or c.get("gauss_steps", 5) != 5 or c.get("damping", 0.9) != 0.9
                    or c.get("recompute_jacobian", False)):
                continue
            path = final_weights_file(m["tag"])
            if not os.path.exists(path) or not (np.isfinite(m["error"][-1]) and m["error"][-1] < 10):
                continue  # missing or diverged
            theta = np.load(path)
            if np.all(np.isfinite(theta)):
                group = (c.get("n_nodes", 5), c.get("hidden_size", 20), c.get("depth", 4))
                weights.setdefault((group, c.get("eps", 1e-2)), {})[m["t"][-1] / c.get("N", 100)] = theta
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    series = sorted(((k, v) for k, v in weights.items() if len(v) >= 2), key=lambda kv: kv[0])
    function_differences = function_self_convergence(series)
    colors = plt.cm.Blues(np.linspace(0.45, 0.95, len({k[1] for k, _ in series})))
    color_of = dict(zip(sorted({k[1] for k, _ in series}), colors))
    print("\nparameter self convergence (relative), per configuration and eps")
    for (group, eps), runs in series:
        taus = sorted(runs)
        ref = runs[taus[0]]
        to_ref = [np.linalg.norm(runs[t] - ref) / np.linalg.norm(ref) for t in taus[1:]]
        successive = [np.linalg.norm(runs[t] - runs[s]) / np.linalg.norm(runs[s]) for s, t in zip(taus[:-1], taus[1:])]
        style = "o-" if group == BASELINE else "s--"
        lab = rf"$\varepsilon$ = {eps:g}" + ("" if group == BASELINE else f" ({label(group)})")
        axes[0].loglog(taus[1:], to_ref, style, color=color_of[eps], lw=2, ms=6, label=lab)
        axes[1].loglog(taus[1:], successive, style, color=color_of[eps], lw=2, ms=6, label=lab)
        print(f"{label(group)}, eps {eps:g}: tau {taus}")
        print("   to tau_min:  " + " ".join(f"{v:.3e}" for v in to_ref))
        print("   successive:  " + " ".join(f"{v:.3e}" for v in successive)
              + "   ratios: " + " ".join(f"{a / b:.2f}" for a, b in zip(successive[1:], successive[:-1])))
        print("   u, successive ||u_tau - u_tau/2||_Omega: "
              + " ".join(f"{v:.3e}" for v in function_differences[(group, eps)]))
    all_taus = sorted({t for _, runs in series for t in runs})
    x = np.array([all_taus[1], all_taus[-1]])
    for ax in axes:
        ax.loglog(x, 0.5 * (x / x[-1]) ** 2, ":", color="0.4", lw=1.2, label=r"$\mathcal{O}(\tau^2)$")
        ax.set_xlabel(r"time step $\tau$")
        ax.grid(True, which="both", color="0.9", lw=0.6)
    axes[0].set_ylabel(r"$\|\theta_\tau - \theta_{\tau_{min}}\| / \|\theta_{\tau_{min}}\|$ at $t = T$")
    axes[1].set_ylabel(r"$\|\theta_\tau - \theta_{\tau/2}\| / \|\theta_{\tau/2}\|$ at $t = T$")
    axes[0].set_title("difference to the smallest time step (same eps)", fontsize=10)
    axes[1].set_title("difference between successive time steps (same eps)", fontsize=10)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    out = os.path.join(FOLDER, "convergence_nn_slit_params.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    convergence_plots(*sys.argv[1:])
    parameter_convergence([f for f in sys.argv[1:] if os.path.exists(f)])
