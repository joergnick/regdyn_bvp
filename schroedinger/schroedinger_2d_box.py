import json
import os.path
import pickle
import sys
import time

from NN_complex import make_forward_re_im, make_laplacian_jacobian_re_im
from schroedinger_1d import FOLDER_2D
from schroedinger_2d_slit_nn import ThetaSchroedingerNN2D, fit_initial_condition_2d, gauss_legendre_panels
import jax
from jax import random, numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

# i u_t = -Delta u on the square Omega = (-X, X)^2 with homogeneous Dirichlet bc on all four edges: a Gaussian pulse
# (center (X0, Y0), momentum (KX, KY), width SIGMA) inside the square, which hits the wall x = X at t ~ 0.3. The
# initial value is the method-of-images sum at t = 0 (it satisfies the bc exactly), and the exact solution is the
# product of the 1D image sums in x and y (as in schroedinger_1d_study). Network 4 x 20 (make_forward_re_im) and the
# integrator ThetaSchroedingerNN2D of the slit (theta 1/2, GN 10, damping 1, Jacobian recomputed every iteration,
# L2 + alpha H1 seminorm on Gamma), composite Gauss-Legendre quadrature with n_nodes x n_nodes nodes per panel in
# Omega and n_nodes per panel on Gamma.
# usage: python schroedinger_2d_box.py run eps N [n_nodes]  |  python schroedinger_2d_box.py plot

X = 2.0
X0, Y0, KX, KY, SIGMA = -0.5, 0.0, 4.0, 0.0, 0.5
IMAGES = 4
T_END = 0.5
PANEL = 0.5
HIDDEN, DEPTH = 20, 4
FOLDER = os.path.join(FOLDER_2D, "box")
RESULTS = os.path.join(FOLDER, "results_box.jsonl")
CACHE = os.path.expanduser("~/.cache/regdyn_bvp")
NS, EPS = [50, 100, 200, 400, 800], [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def free_gaussian(y, t, y0, k):
    # free flow of the normalized 1D packet exp(-a (y - y0)^2 + i k (y - y0)), a = 1/(2 sigma^2)
    a = 1 / (2 * SIGMA ** 2)
    b = 2 * a * y0 + 1j * k
    c = -a * y0 ** 2 - 1j * k * y0 + 0.25 * np.log(2 * a / np.pi)
    s = 1 + 4j * a * t
    return jnp.exp(-a / s * y ** 2 + b / s * y + c + 1j * b ** 2 * t / s - 0.5 * jnp.log(s))


def images(y, t, y0, k):
    # odd with respect to y = -X and y = X
    return sum(free_gaussian(y + 4 * X * m, t, y0, k) - free_gaussian(2 * X - y + 4 * X * m, t, y0, k)
               for m in range(-IMAGES, IMAGES + 1))


def exact(x, t):
    # x: (2, M)
    return images(x[0], t, X0, KX) * images(x[1], t, Y0, KY)


def quadrature(n_nodes, panel=PANEL):
    # (nodes (2, M), weights (M, 1)) of Omega and (nodes, weights, tangent direction) of Gamma, in the format of
    # quadrature_omega and quadrature_gamma
    g, w = gauss_legendre_panels([-X, X], n_nodes, panel)
    G1, G2 = np.meshgrid(g, g, indexing="ij")
    xx, ww = np.stack([G1.ravel(), G2.ravel()]), np.outer(w, w).ravel()
    xs, ws, tangent = [], [], []
    for axis in (0, 1):  # the fixed coordinate of the edge; the tangent is the other one
        for value in (-X, X):
            points = np.full((2, len(g)), value)
            points[1 - axis] = g
            xs.append(points)
            ws.append(w)
            tangent.append(np.full(len(g), 1 - axis))
    return (jnp.array(xx), jnp.array(ww).reshape(-1, 1), jnp.array(np.concatenate(xs, axis=1)),
            jnp.array(np.concatenate(ws)).reshape(-1, 1), np.concatenate(tangent))


X_REF, W_REF = quadrature(16, 0.25)[:2]  # errors: 16 x 16 nodes on panels of size 0.25


def l2(v):
    return float(jnp.sqrt(jnp.sum(W_REF[:, 0] * jnp.abs(v) ** 2)))


def initial_params(forward, param_count, batched, iter_steps=400, seed=0):
    # Levenberg-Marquardt fit of u_0 with the 10 x 10 rule (the same u_0 for all quadratures of the time stepping),
    # initialization as schroedinger_2d_slit_nn.initial_params; cached
    file = os.path.join(CACHE, f"nn_box_hs{HIDDEN}_d{DEPTH}_it{iter_steps}_x{X0}_{Y0}_k{KX}_{KY}_s{SIGMA}"
                               f"_seed{seed}.pickle")
    if os.path.exists(file):
        with open(file, "rb") as f:
            return pickle.load(f)
    h = HIDDEN
    scales = np.concatenate([np.ones(3 * h)] + [np.r_[np.full(h * h, 1 / np.sqrt(h)), np.ones(h)]
                                                for _ in range(DEPTH - 1)]
                            + [np.full(2 * h, 1 / np.sqrt(h)), [1.0, 1.0]]).reshape(-1, 1)
    params = scales * random.normal(random.PRNGKey(seed), (param_count, 1), dtype=jnp.float64)
    xx, w = quadrature(10)[:2]
    params = fit_initial_condition_2d(forward, params, xx, w, lambda x: exact(x, 0.0), iter_steps, batched=batched)
    with open(file, "wb") as f:
        pickle.dump(params, f)
    return params


def tag(eps, N, n_nodes):
    return f"hs{HIDDEN}_d{DEPTH}_q{n_nodes}_{PANEL}_alpha1.0_T{T_END}_N{N}_eps{eps}_GN10_damp1.0_recompute"


def frames_file(eps, N, n_nodes):
    return os.path.join(CACHE, f"nn_box_frames_{tag(eps, N, n_nodes)}.pickle")


def run(eps, N, n_nodes=10, n_frames=10):
    forward, param_count = make_forward_re_im(2, HIDDEN, jnp.tanh, DEPTH)
    batched = make_laplacian_jacobian_re_im(2, HIDDEN, DEPTH)
    start = time.time()
    params = initial_params(forward, param_count, batched)
    fit_time = time.time() - start
    integrator = ThetaSchroedingerNN2D(params, forward, eps, 10, alpha=1.0, damping=1.0, recompute_jacobian=True,
                                       batched=batched, quadrature=quadrature(n_nodes))
    print(f"box: network {DEPTH} x {HIDDEN}, {param_count} parameters; {integrator.xx.shape[1]} nodes in Omega "
          f"(padded), {integrator.xx_border.shape[1]} on Gamma; eps = {eps}, N = {N}", flush=True)
    start = time.time()
    saved = integrator.integrate(N, T_END, save_frames=n_frames)
    runtime = time.time() - start
    frames = [np.asarray(params)] + [np.asarray(p) for p in saved]
    with open(frames_file(eps, N, n_nodes), "wb") as f:
        pickle.dump(frames, f)
    ts = [T_END * i / n_frames for i in range(n_frames + 1)]
    errors, norms = [], []
    for t, p in zip(ts, frames):
        if np.all(np.isfinite(p)):
            u = forward(jnp.array(p).ravel(), X_REF)[0]
            errors.append(l2(u - exact(X_REF, t)))
            norms.append(l2(u))
        else:
            errors.append(float("nan"))
            norms.append(float("nan"))
    print(" t    | error     | norm", flush=True)
    for t, e, n in zip(ts, errors, norms):
        print(f"{t:.2f} | {e:.3e} | {n:.4f}", flush=True)
    print(f"integration: {runtime:.1f} s", flush=True)
    metrics = {"tag": tag(eps, N, n_nodes), "eps": eps, "N": N, "n_nodes": n_nodes, "params": int(param_count),
               "t": ts, "error": errors, "norm": norms, "runtime": runtime, "fit_time": fit_time,
               "fit_error": errors[0], "gn_ratios": integrator.gn_ratios}
    os.makedirs(FOLDER, exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(metrics) + "\n")
    return metrics


def load(n_nodes=10, results_file=RESULTS):
    out = {}
    if os.path.exists(results_file):
        for line in open(results_file):
            m = json.loads(line)
            if m["n_nodes"] == n_nodes and "error" in m:
                out[(m["N"], m["eps"])] = m  # the last run counts
    return out


def use_latex():
    # LaTeX for all text in the figures
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 12,
                         "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"})


def save(fig, path):
    # path without extension: pdf and png
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=110, bbox_inches="tight")


def plots(n_nodes=10, results_file=RESULTS, prefix=None, label=None, folder=FOLDER, title=None):
    # error at T over tau (lines per eps) and over eps (lines per N), styled as the 1D convergence plots;
    # results_file, prefix, label: other ansatzes (default: the network); folder, title: other experiments
    prefix = prefix or f"convergence_box_q{n_nodes}"
    label = label or rf"network ${DEPTH} \times {HIDDEN}$, ${n_nodes} \times {n_nodes}$ nodes per panel"
    use_latex()
    plt.rcParams.update({"font.size": 22})
    results = load(n_nodes, results_file)
    nan = np.full(11, np.nan)
    err = {(N, eps): np.array(results[(N, eps)]["error"]) if (N, eps) in results else nan for N in NS for eps in EPS}
    markers = ["s", "o", "x", "*", "D", "v"]
    eps_lines = sorted(EPS, reverse=True)  # light: large eps, dark: small eps (as in 1D)
    taus = np.array([T_END / N for N in NS])
    # one figure per x axis, formatted as convergence_1d_<ansatz>_<x>_<tag>_large.png (no defect panel: the 2D runs
    # do not store delta_n)
    for x_name, x_values, lines in [("tau", taus, eps_lines), ("eps", np.array(eps_lines), NS)]:
        colors = plt.cm.Greys(np.linspace(0.35, 1.0, len(lines)))
        fig, ax = plt.subplots(figsize=(9.5, 7.5))
        for i, line in enumerate(lines):
            pts = [(N, line) for N in NS] if x_name == "tau" else [(line, eps) for eps in eps_lines]
            pts = [p for p in pts if p in results]
            xs = np.array([T_END / N if x_name == "tau" else eps for N, eps in pts])
            ys = np.array([err[p][-1] for p in pts])
            ok = np.isfinite(ys)
            ax.loglog(xs[ok], ys[ok], marker=markers[i], color=colors[i], ms=7, mfc="none",
                      label=rf"$\varepsilon = {line:g}$" if x_name == "tau" else rf"$N = {line}$")
            ax.plot(xs[~ok], [3.0] * int((~ok).sum()), markers[i], color=colors[i], ms=7, alpha=0.6)
        if x_name == "tau":
            ax.loglog(taus, 0.08 * (taus / taus[0]) ** 2, "k--", lw=1, label=r"$\mathcal{O}(\tau^2)$")
        else:
            ax.loglog(x_values, 0.2 * x_values / x_values[0], "k--", lw=1, label=r"$\mathcal{O}(\varepsilon)$")
        ax.set_xlabel(r"time step $\tau$" if x_name == "tau" else r"regularization $\varepsilon$")
        ax.set_title("Time convergence plot" if x_name == "tau" else r"$\varepsilon$ convergence plot")
        ax.set_ylim(1e-4, 5)  # the same limits for all ansatzes
        ax.grid(True, which="major", alpha=0.3)
        ax.set_ylabel(r"$\|u_N - u(T)\|_{L^2(\Omega)}$")
        ax.legend(fontsize=20, loc="lower right")
        fig.tight_layout()
        save(fig, os.path.join(folder, f"{prefix}_{x_name}_notitle"))
        title = title or rf"2D Schr\"odinger, Dirichlet on $(-{X:g}, {X:g})^2$, Gaussian pulse"
        fig.suptitle(fontsize=16, t=rf"{title}: {label}" "\n" r"$\theta = 1/2$, GN 10, damping 1.0, recomputed Jacobian")
        fig.tight_layout()
        save(fig, os.path.join(folder, f"{prefix}_{x_name}"))
        plt.close(fig)
    shown = [2, 4, 6, 8, 10]
    print(f"{'N':>4} {'eps':>6} | " + " ".join(f"t={t:.1f}  " for t in (0.1, 0.2, 0.3, 0.4, 0.5)) + "| runtime")
    for N in NS:
        for eps in EPS:
            if (N, eps) in results:
                print(f"{N:4d} {eps:6g} | " + " ".join(f"{v:7.4f}" for v in err[(N, eps)][shown])
                      + f" | {results[(N, eps)]['runtime']:6.0f} s")


def solution_plot(eps, N, n_nodes=10, evaluate=None, frames=None, name=None, label=None):
    # |u|^2 (numerical) and |u - u_exact|^2 at t = 0, T/2, T from the stored frames (every T/10); evaluate(p, x)
    # and frames: other ansatzes (default: the network of run)
    if evaluate is None:
        forward = make_forward_re_im(2, HIDDEN, jnp.tanh, DEPTH)[0]
        evaluate = lambda p, x: forward(jnp.array(p).ravel(), x)[0]
        with open(frames_file(eps, N, n_nodes), "rb") as f:
            frames = pickle.load(f)
        name = f"solution_box_{tag(eps, N, n_nodes)}"
        label = rf"network ${DEPTH} \times {HIDDEN}$, ${n_nodes} \times {n_nodes}$ nodes per panel"
    use_latex()
    g = np.linspace(-X, X, 201)
    G1, G2 = np.meshgrid(g, g, indexing="ij")
    pts = jnp.array(np.stack([G1.ravel(), G2.ravel()]))
    shown = [0, 5, 10]
    ts = [T_END * f / 10 for f in shown]
    u = [np.asarray(evaluate(frames[f], pts)).reshape(G1.shape) for f in shown]
    u_ex = [np.asarray(exact(pts, t)).reshape(G1.shape) for t in ts]
    density = [np.abs(v) ** 2 for v in u]
    error = [np.abs(v - w) ** 2 for v, w in zip(u, u_ex)]
    vmax = max(d.max() for d in density)
    emax = max(e.max() for e in error)
    fig, axes = plt.subplots(2, len(shown), figsize=(4.2 * len(shown), 8), sharex=True, sharey=True)
    for j, t in enumerate(ts):
        for i, (values, title, style) in enumerate([
                (density[j], r"$|u_n|^2$", dict(cmap="viridis", vmin=0, vmax=vmax)),
                (np.maximum(error[j], emax * 1e-6), r"$|u_n - u(t_n)|^2$",
                 dict(cmap="magma", norm=plt.matplotlib.colors.LogNorm(emax * 1e-6, emax)))]):
            im = axes[i, j].pcolormesh(g, g, values.T, shading="auto", rasterized=True, **style)
            axes[i, j].set_aspect("equal")
            axes[i, j].set_title(rf"{title}, $t = {t:g}$")
            if j == len(shown) - 1:
                fig.colorbar(im, ax=axes[i, :], shrink=0.85, pad=0.02)
        axes[1, j].set_xlabel("$x$")
    for i in range(2):
        axes[i, 0].set_ylabel("$y$")
    save(fig, os.path.join(FOLDER, name))
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]), *[int(a) for a in sys.argv[4:5]])
    elif sys.argv[1] == "solution":
        solution_plot(float(sys.argv[2]), int(sys.argv[3]), *[int(a) for a in sys.argv[4:5]])
    else:
        plots(*[int(a) for a in sys.argv[2:3]])
