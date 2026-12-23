import json
import os.path
import pickle

from NN_complex import make_forward_re_im
from schroedinger_1d import FOLDER_2D as FOLDER
from schroedinger_2d_slit import SLIT, STRIP, fd_reference_cached
from schroedinger_2d_slit_nn import BOX
import jax
from jax import numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

# Convergence plots of the 2D single slit (network 4 x 20, fixed integrator: theta 1/2, GN 10, damping 1, Jacobian
# recomputed every iteration) from the cached frames of solve_slit_nn, for 5 x 5 and 10 x 10 Gauss-Legendre nodes per
# panel (volume; n_nodes per panel on the boundary).
# Reference: the Richardson extrapolation (4 u_h - u_2h) / 3 of the finite difference Crank-Nicolson solutions
# (h = 0.05 and 0.1) on the grid of u_2h, which removes the O(h^2) error of the 5-point Laplacian;
# ||u_h - u_2h|| / 3 estimates the error of u_h.
# usage: python error_plots_2d.py

CACHE = os.path.expanduser("~/.cache/regdyn_bvp")
HIDDEN, DEPTH, T = 20, 4, 0.5
QUADRATURES = [5, 10]
L, H = 12.0, 0.05
NS, EPS = [50, 100, 200, 400], [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
VARIANT = "GN10_damp1.0_recompute"
RESULTS = os.path.join(FOLDER, "results_2d_gn10rec.jsonl")
SHOWN = [2, 4, 6, 8, 10]  # frames t = 0.1, ..., 0.5 of the comparison plot


def frames_file(N, eps, n_nodes):
    return os.path.join(CACHE, f"nn_slit_frames_tanh_re_im_hs{HIDDEN}_d{DEPTH}_q{n_nodes}_0.5_alpha1.0_T{T}_N{N}"
                               f"_eps{eps}_{VARIANT}.pickle")


def references():
    _, fine = fd_reference_cached(L, H, T, int(round(1000 * T)), 10)
    g, coarse = fd_reference_cached(L, 2 * H, T, int(round(1000 * T)), 10)
    fine_on_coarse = [u[::2, ::2] for u in fine]
    return g, [(4 * u - v) / 3 for u, v in zip(fine_on_coarse, coarse)], fine_on_coarse, coarse


G, U_R, U_H, U_2H = references()
TS = np.linspace(0, T, len(U_R))
X, Y = np.meshgrid(G, G, indexing="ij")
IN_BOX = (X >= BOX[0]) & (X <= BOX[1]) & (Y >= BOX[2]) & (Y <= BOX[3])
BARRIER = (np.abs(X) < STRIP / 2) & (np.abs(Y) > SLIT / 2)
XS = jnp.array(np.stack([X.ravel(), Y.ravel()]))
FORWARD, _ = make_forward_re_im(2, HIDDEN, jnp.tanh, DEPTH)


def l2(v):
    return float(np.sqrt(np.sum(np.abs(np.where(BARRIER, 0, v)) ** 2) * (2 * H) ** 2))


def errors(N, eps, n_nodes):
    # L2 errors at all frame times against the Richardson reference (nan if the run is missing, incomplete or for
    # the frames after a divergence)
    file = frames_file(N, eps, n_nodes)
    if not os.path.exists(file):
        return np.full(len(TS), np.nan)
    with open(file, "rb") as f:
        params = pickle.load(f)
    if len(params) != len(U_R):
        return np.full(len(TS), np.nan)
    out = []
    for p, ref in zip(params, U_R):
        p = np.asarray(p).ravel()
        if not np.all(np.isfinite(p)):
            out.append(np.nan)
            continue
        u = np.where(IN_BOX & ~BARRIER, np.array(FORWARD(jnp.array(p), XS)).reshape(X.shape), 0)
        out.append(l2(u - ref))
    return np.array(out)


def runtimes():
    out = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            m = json.loads(line)
            if m["hidden_size"] == HIDDEN and m["depth"] == DEPTH and m.get("alpha", 1.0) == 1.0:
                out[(m["n_nodes"], m["N"], m["eps"])] = m["runtime"]  # the last run counts
    return out


def convergence_plot(err, n_nodes, fd_estimate, file):
    # error at T over tau (lines per eps) and over eps (lines per N)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    markers = "osD^v"
    for i, eps in enumerate(EPS):
        axes[0].loglog([T / N for N in NS], [err[(N, eps)][-1] for N in NS], "-" + markers[i], color=f"C{i}",
                       label=f"eps = {eps:g}")
    for i, N in enumerate(NS):
        axes[1].loglog(EPS, [err[(N, eps)][-1] for eps in EPS], "-" + markers[i], color=f"C{i}", label=f"N = {N}")
    for ax in axes:
        ax.axhline(fd_estimate[-1], ls=":", color="0.4", label="FD error estimate at T")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    # the same limits for all quadratures (comparable plots)
    axes[0].set_xlim(1e-3, 1.25e-2)
    axes[1].set_xlim(8e-4, 1.25e-1)
    axes[0].set_ylim(5e-2, 3)
    axes[0].set_xlabel("tau")
    axes[1].set_xlabel("eps")
    axes[0].set_ylabel(f"L2 error at T = {T} (Richardson reference)")
    fig.suptitle(f"Single slit, network {DEPTH} x {HIDDEN}, {n_nodes} x {n_nodes} nodes per panel, GN 10, damping 1, "
                 f"Jacobian recomputed every iteration")
    plt.savefig(os.path.join(FOLDER, file), dpi=120, bbox_inches="tight")
    plt.close(fig)


def quadrature_plot(err, fd_estimate):
    # rows: t = 0.1, ..., 0.5; columns: over tau (lines per eps), over eps (lines per N); solid 5 x 5, dashed 10 x 10
    fig, axes = plt.subplots(len(SHOWN), 2, figsize=(12, 3.2 * len(SHOWN)), sharex="col")
    for row, f in enumerate(SHOWN):
        for col, (outer, inner, x) in enumerate([(EPS, NS, lambda N, eps: T / N), (NS, EPS, lambda N, eps: eps)]):
            ax = axes[row, col]
            for i, a in enumerate(outer):
                for q, style in zip(QUADRATURES, ["-o", "--s"]):
                    key = (lambda b: (b, a)) if col == 0 else (lambda b: (a, b))
                    pts = [key(b) for b in inner]
                    ax.loglog([x(*k) for k in pts], [err[q][k][f] for k in pts], style, color=f"C{i}", ms=4,
                              mfc="none" if q != QUADRATURES[0] else None,
                              label=(f"{'eps' if col == 0 else 'N'} = {a:g}, {q} x {q}"))
            ax.axhline(fd_estimate[f], ls=":", color="0.4")
            ax.grid(True, which="both", alpha=0.3)
            ax.set_title(f"t = {TS[f]:.2f}", fontsize=10)
            if row == 0:
                ax.legend(fontsize=6.5, ncol=2, loc="lower right")
        axes[row, 0].set_ylabel("L2 error")
    axes[-1, 0].set_xlabel("tau")
    axes[-1, 1].set_xlabel("eps")
    fig.suptitle(f"Single slit, network {DEPTH} x {HIDDEN}, fixed integrator: solid 5 x 5, dashed 10 x 10 nodes "
                 f"per panel; dotted: FD error estimate", y=1.0)
    fig.tight_layout()
    plt.savefig(os.path.join(FOLDER, "error_2d_quadrature.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    fd_estimate = np.array([l2(a - b) / 3 for a, b in zip(U_H, U_2H)])
    err = {q: {(N, eps): errors(N, eps, q) for N in NS for eps in EPS} for q in QUADRATURES}
    convergence_plot(err[5], 5, fd_estimate, "error_2d_convergence.png")
    convergence_plot(err[10], 10, fd_estimate, "error_2d_convergence_q10.png")
    quadrature_plot(err, fd_estimate)

    times = runtimes()
    print(f"{'N':>4} {'eps':>6} | " + " | ".join(f"{q:2d}x{q:<2d}: t=0.2    t=0.5  runtime" for q in QUADRATURES))
    for N in NS:
        for eps in EPS:
            cells = [f"{err[q][(N, eps)][4]:8.3e} {err[q][(N, eps)][-1]:8.3e} {times.get((q, N, eps), np.nan):6.0f}s"
                     for q in QUADRATURES]
            print(f"{N:4d} {eps:6g} | " + " | ".join(cells))
    print("FD error estimate at t = 0.2, 0.5: " + ", ".join(f"{fd_estimate[f]:.3e}" for f in (4, 10)))


if __name__ == "__main__":
    main()
