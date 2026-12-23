import os.path
import pickle
import time

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from fourier_packets import (FourierPacketScheme, pack_packets, evaluate_u, norms, KS, K_DEGREE, RHO,
                             fit_initial_condition, distance)
from schroedinger_1d import FOLDER_2D as FOLDER
from schroedinger_2d_slit import X0, K_MOMENTUM, SIGMA, SLIT, STRIP, fd_reference_cached

# Single-slit experiment (geometry, initial packet and finite difference reference of schroedinger_2d_slit) with
# the wave packets of fourier_packets: u = sum_j g_j(x) sum_k a_jk e^{ik.x}, k in {-5, ..., 5}^2, all integrals
# analytic (PDE residual on R^2, L2 + alpha H1 boundary term on Gamma).


K_ZERO = np.flatnonzero((KS[:, 0] == 0) & (KS[:, 1] == 0))[0]  # the mode k = (0, 0)
MOMENTUM = np.array([1j * K_MOMENTUM, 0.0])  # the momentum of u_0 in the linear term p of the envelope


def exact_initial():
    # one packet that is exactly u_0: envelope exp(-|x - (x0, 0)|^2/(2 sigma^2) + i k (x - x0)) (momentum in the
    # linear term p, phase in xi) and the coefficient on the mode k = (0, 0)
    A = 1 / (2 * SIGMA ** 2)
    a = np.zeros((1, len(KS)), dtype=np.complex128)
    a[0, K_ZERO] = 1 / (np.sqrt(np.pi) * SIGMA)
    # exponent p.(x - b) + p.b + xi = i k x for xi = 0
    return pack_packets(np.sqrt(A - RHO) * np.eye(2, dtype=np.complex128)[None], np.array([[X0, 0.0]]),
                        MOMENTUM[None], np.zeros(1, dtype=np.complex128), a)


def initial_params(P=5, uniform=1.5, a_envelope=1.0, amplitude=0.3, seed=0, reg_eps=1e-2, steps=100, rounds=2):
    # All P packets active, fitted to u_0 as for the Gaussians (initial_params_fitted of schroedinger_2d_slit_full):
    # centers sampled uniformly in (x0, 0) + [-uniform, uniform]^2, envelopes A = a_envelope I, coefficient
    # momentum k in the envelope, coefficient `amplitude` on the mode k = (0, 0) (so that the Gaussian parameters are
    # active), then the regularized
    # dynamical fit (fit_initial_condition), repeated `rounds` times with the new misfit.
    rng = np.random.default_rng(seed)
    b = np.array([X0, 0.0]) + rng.uniform(-uniform, uniform, (P, 2))
    L = np.sqrt(a_envelope - RHO) * np.tile(np.eye(2, dtype=np.complex128), (P, 1, 1))
    a = np.zeros((P, len(KS)), dtype=np.complex128)
    a[:, K_ZERO] = amplitude
    params = pack_packets(L, b, np.tile(MOMENTUM, (P, 1)), np.zeros(P, dtype=np.complex128), a)
    target = exact_initial()
    print(f"initial guess: L2(R^2) error {distance(params, target):.3e}", flush=True)
    for r in range(rounds):
        params = fit_initial_condition(params, target, reg_eps, steps)
        print(f"fit of the initial condition, round {r + 1}: L2(R^2) error {distance(params, target):.3e}", flush=True)
    return params


def solve_slit_fourier(eps=1e-2, gauss_steps=5, damping=0.9, alpha=1.0, T=0.5, N=200, n_frames=10, params=None,
                       recompute_jacobian=False):
    # Returns the metrics per frame; the parameters of the frames are stored in the cache
    barrier = (STRIP, SLIT)
    params = initial_params() if params is None else params
    P = params.shape[0] // (20 + 2 * len(KS))
    print(f"{P} packets x (Gaussian x {len(KS)} Fourier modes k1, k2 >= 0, k1 + k2 <= {K_DEGREE}), {params.shape[0]} real parameters, "
          f"rho = {RHO}, eps = {eps}, N = {N}, {gauss_steps} GN iterations damped by {damping}^k, alpha = {alpha}")
    scheme = FourierPacketScheme(params, eps, gauss_steps, barrier, alpha=alpha, damping=damping,
                                 recompute_jacobian=recompute_jacobian)
    start = time.time()
    saved = scheme.integrate(N, T, save_frames=n_frames)
    runtime = time.time() - start
    print(f"integration: {runtime:.1f} s")
    frames_params = [jnp.asarray(params).ravel()] + saved
    ts = [T * i / n_frames for i in range(n_frames + 1)]

    L, h = 12.0, 0.05
    g, frames_fd = fd_reference_cached(L, h, T, int(round(1000 * T)), n_frames)
    _, frames_fd_coarse = fd_reference_cached(L, 2 * h, T, int(round(1000 * T)), n_frames)
    X, Y = np.meshgrid(g, g, indexing="ij")
    xs, ys = jnp.array(X.ravel()), jnp.array(Y.ravel())
    u_frames = [np.array(evaluate_u(p, xs, ys)).reshape(X.shape) if jnp.all(jnp.isfinite(p))
                else np.full(X.shape, np.nan) for p in frames_params]

    def l2_grid(v, step=h):
        g_ = np.linspace(-L, L, v.shape[0])
        inside = (np.abs(g_)[:, None] < STRIP / 2) & (np.abs(g_)[None, :] > SLIT / 2)
        return np.sqrt(np.sum(np.abs(np.where(inside, 0, v)) ** 2) * step ** 2)

    tag = (f"fourier_P{P}_deg{K_DEGREE}_rho{RHO}_alpha{alpha}_T{T}_N{N}_eps{eps}_GN{gauss_steps}_damp{damping}"
           f"{'_recompute' if recompute_jacobian else ''}")
    with open(os.path.expanduser(f"~/.cache/regdyn_bvp/frames_{tag}.pickle"), "wb") as f:
        pickle.dump([np.asarray(p) for p in frames_params], f)
    ratios = np.array(scheme.gn_ratios, dtype=float)
    metrics = {"tag": tag, "params": int(params.shape[0]), "runtime": runtime, "t": ts, "norm": [], "gamma": [],
               "error": [], "fd": [], "gn_ratio_median": float(np.nanmedian(ratios)) if np.isfinite(ratios).any()
               else None}
    print(f"\n{'t':>5} | {'||u||_R2':>8} | {'||u||_Gamma':>11} | {'||u - u_FD||':>12} | {'FD: ||u_h - u_2h||':>18}")
    for t, p, u, u_fd, u_fd2 in zip(ts, frames_params, u_frames, frames_fd, frames_fd_coarse):
        fd = l2_grid(u_fd[::2, ::2] - u_fd2, 2 * h)
        if not jnp.all(jnp.isfinite(p)):
            print(f"{t:5.2f} | nan")
            for key, value in [("norm", np.nan), ("gamma", np.nan), ("error", np.nan), ("fd", fd)]:
                metrics[key].append(float(value))
            continue
        norm, norm_gamma = norms(p, barrier)
        error = l2_grid(u - u_fd)
        print(f"{t:5.2f} | {norm:8.4f} | {norm_gamma:11.3e} | {error:12.3e} | {fd:18.3e}", flush=True)
        for key, value in [("norm", norm), ("gamma", norm_gamma), ("error", error), ("fd", fd)]:
            metrics[key].append(float(value))

    shown = list(range(0, n_frames + 1, max(1, n_frames // 5)))
    vmax = max(np.abs(u).max() for u in frames_fd)
    color_norm = plt.matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=vmax)
    fig, axes = plt.subplots(3, len(shown), figsize=(4 * len(shown), 11), sharex=True, sharey=True)
    for j, f in enumerate(shown):
        for i, (values, label) in enumerate([(np.abs(u_frames[f]), "|u|, Fourier packets"),
                                             (np.abs(frames_fd[f]), "|u|, FD"),
                                             (np.abs(u_frames[f] - frames_fd[f]), "|difference|")]):
            ax = axes[i, j]
            im = ax.pcolormesh(g, g, values.T, shading="auto", cmap="Blues", norm=color_norm, rasterized=True)
            for sign in (1, -1):
                ax.add_patch(plt.Rectangle((-STRIP / 2, SLIT / 2 if sign > 0 else -L), STRIP, L - SLIT / 2,
                                           color="0.3"))
            if i == 0 and np.all(np.isfinite(np.asarray(frames_params[f]))):
                centers = np.asarray(frames_params[f]).reshape(P, -1)[:, 8:10]
                ax.plot(centers[:, 0], centers[:, 1], "x", color="C3", ms=6, mew=1.2)
            ax.set_xlim(-8, 6)
            ax.set_ylim(-6, 6)
            ax.set_aspect("equal")
            ax.set_title(f"{label}, t = {ts[f]:.2f}")
    fig.colorbar(im, ax=axes, shrink=0.6, label="sqrt scale")
    fig.suptitle(f"Single slit, {P} packets Gaussian x Fourier modes k1, k2 >= 0, k1 + k2 <= {K_DEGREE} (analytic integrals), "
                 f"N = {N}, eps = {eps}, alpha = {alpha} (crosses: envelope centers)")
    plt.savefig(os.path.join(FOLDER, f"slit_2d_{tag}.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    solve_slit_fourier()
