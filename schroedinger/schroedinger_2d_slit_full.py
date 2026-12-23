import os.path
import time

from gaussians_2d_full import *
from schroedinger_1d import FOLDER_2D as FOLDER
from schroedinger_2d_slit import X0, K_MOMENTUM, SIGMA, SLIT, STRIP, fd_reference_cached
import matplotlib.pyplot as plt

# Single-slit experiment (geometry, initial packet and finite difference reference from schroedinger_2d_slit) with
# the Gaussians of gaussians_2d_full:
#     c exp(-(x - b)^T (conj(L)^T L + rho I) (x - b) + p^T x + xi),   L in C^{2x2}, b in R^2, p in C^2, xi, c in C.
# The centers b are parameters, so a narrow Gaussian far from the origin keeps parameters of order one (with
# exp(-a x^2 + b x), its amplitude would be exp(-a x0^2)). Every step minimizes (Gauss-Newton, regularized)
#     ||(u_{n+1} - u_n)/tau - i Delta (u_{n+1} + u_n)/2||^2_{R^2} + ||(u_{n+1} - u_n)/tau||^2_Gamma
#         + alpha ||d_tau (u_{n+1} - u_n)/tau||^2_Gamma.


def initial_params(extra_centers, alpha_extra=0.25, n_poly=0):
    # The incoming packet exactly (A = I/(2 sigma^2), center (x0, 0), momentum k), plus Gaussians with zero
    # amplitude at the given centers with A = alpha_extra I and momentum -k for x < 0 and +k for x >= 0.
    # A = conj(L)^T L + rho I with L = sqrt(alpha - rho) I.
    mx, my = np.array(extra_centers).T
    K = len(mx) + 1
    alphas = np.concatenate([[1 / (2 * SIGMA ** 2)], np.full(K - 1, alpha_extra)])
    L = np.sqrt(alphas - RHO)[:, None, None] * np.eye(2)
    b = np.stack([np.concatenate([[X0], mx]), np.concatenate([[0.0], my])], axis=1)
    momentum = np.concatenate([[K_MOMENTUM], np.where(mx < 0, -K_MOMENTUM, K_MOMENTUM)])
    p = np.stack([1j * momentum, np.zeros(K)], axis=1)
    coeffs = np.zeros((len(monomials(n_poly)), K), dtype=np.complex128)
    coeffs[0, 0] = 1 / (np.sqrt(np.pi) * SIGMA)
    return pack(L.astype(np.complex128), b, p, np.zeros(K, dtype=np.complex128), coeffs)


def initial_family(D=5):
    # u_0 = exp(-|x - (x0, 0)|^2/(2 sigma^2) + i k x) / (sqrt(pi) sigma) as a family in the local coordinates
    # w = x - (x0, 0): exp(-a0 |w|^2 + i k w_1 + i k x0)
    a0 = 1 / (2 * SIGMA ** 2)
    Q = jnp.zeros((1, 1, D, D), dtype=jnp.complex128).at[0, 0, 0, 0].set(1 / (np.sqrt(np.pi) * SIGMA))
    A = jnp.array([[[a0, 0.0], [0.0, a0]]], dtype=jnp.complex128)
    beta = jnp.array([[1j * K_MOMENTUM, 0.0]])
    return Q, A, beta, jnp.array([1j * K_MOMENTUM * X0]), jnp.array([[X0, 0.0]])


def initial_params_fitted(K=50, l=3.0, seed=0, reg_eps=1e-2, steps=100, rounds=2, n_poly=0, uniform=None):
    # Initial guess: K centers sampled from |u_0|^2 (normal around (x0, 0) with standard deviation sigma/sqrt(2)),
    # or, with uniform = r, uniformly in the square (x0, 0) + [-r, r]^2,
    # L = l I (narrow Gaussians, fast decay), momentum k, no chirp, prefactor 0. Then the regularized dynamical fit
    # of u_0 (fit_initial_condition), repeated rounds times with the new misfit (as in main.py).
    rng = np.random.default_rng(seed)
    if uniform is None:
        b = np.array([X0, 0.0]) + SIGMA / np.sqrt(2) * rng.standard_normal((K, 2))
    else:
        b = np.array([X0, 0.0]) + rng.uniform(-uniform, uniform, (K, 2))
    L = np.tile(l * np.eye(2, dtype=np.complex128), (K, 1, 1))
    p = np.tile(np.array([1j * K_MOMENTUM, 0.0]), (K, 1))
    params = pack(L, b, p, np.zeros(K, dtype=np.complex128), np.zeros((len(monomials(n_poly)), K), dtype=np.complex128))
    target = initial_family(n_poly + 5)
    for r in range(rounds):
        params = fit_initial_condition(params, target, reg_eps, steps, n_poly)
        error = jnp.sqrt(norm_sq(concat(solution_family(params, n_poly), scale(target, -1.0))))
        print(f"fit of the initial condition, round {r + 1}: L2(R^2) error {error:.3e}")
    return params


def boundary_centers():
    # 20 centers along the barrier: in front of the left faces and of the slit, in the slit, and behind it
    front = [(-0.35, y) for y in (-2.25, -1.75, -1.25, -0.75, -0.3, 0.3, 0.75, 1.25, 1.75, 2.25)]
    slit = [(0.0, -0.25), (0.0, 0.25)]
    behind = [(0.35, y) for y in (-1.25, -0.75, -0.35, 0.0, 0.35, 0.75, 1.25)] + [(0.7, 0.0)]
    return np.array(front + slit + behind)


def initial_params_hybrid(K_fit=10, n_poly=1, centers=None, l=3.0, amplitude=1e-3, alpha=1.0, reg_eps=1e-2,
                          steps=100):
    # K_fit Gaussians fitted to u_0 (initial_params_fitted), plus sharp Gaussians (L = l I) with a tiny amplitude at
    # the given centers near Gamma (momentum k, no chirp; not zero, so that their tangents are not degenerate). All
    # of them are then fitted together (fit_initial_condition with the barrier): u_0 on Omega and the homogeneous bc
    # on Gamma (L2 + alpha H1 seminorm), so the new Gaussians stay small and do not spoil the fit.
    barrier = (STRIP, SLIT)
    centers = boundary_centers() if centers is None else centers
    fitted = initial_params_fitted(K_fit, n_poly=n_poly)
    K = len(centers)
    coeffs = np.zeros((len(monomials(n_poly)), K), dtype=np.complex128)
    coeffs[0] = amplitude
    extra = pack(np.tile(l * np.eye(2, dtype=np.complex128), (K, 1, 1)), centers,
                 np.tile(np.array([1j * K_MOMENTUM, 0.0]), (K, 1)), np.zeros(K, dtype=np.complex128), coeffs)
    # parameter-major ordering: stack the Gaussians per parameter
    params = jnp.concatenate([fitted.reshape(n_params(n_poly), -1), extra.reshape(n_params(n_poly), -1)],
                             axis=1).reshape(-1, 1)
    target = initial_family(n_poly + 5)

    def report(p, name):
        u = solution_family(p, n_poly)
        new = tuple(x[K_fit:] for x in u)
        error = jnp.sqrt(norm_sq(concat(u, scale(target, -1.0)), lambda f, g: inner_omega(f, g, barrier)))
        boundary = jnp.sqrt(norm_sq(u, lambda f, g: inner_gamma(f, g, barrier, alpha=alpha)))
        print(f"{name}: L2(Omega) error {error:.3e}, ||u||_Gamma (L2 + alpha H1) {boundary:.3e}, "
              f"||new Gaussians||_R2 {jnp.sqrt(norm_sq(new)):.3e}")

    report(params, "hybrid initial guess")
    params = fit_initial_condition(params, target, reg_eps, steps, n_poly, barrier=barrier, alpha=alpha)
    report(params, "hybrid after the fit with the bc")
    return params


def solve_slit(n_poly=0, grid=7, alpha=1.0, gauss_steps=5, eps=1e-2, damping=0.9, init="fitted", K_fit=50, T=1.0,
               N=400, n_frames=4, params=None, volume="plane"):
    # init: "fitted": K_fit Gaussians fitted to u_0 (initial_params_fitted), "grid": the exact packet plus
    # zero-amplitude Gaussians on a grid x grid grid around the slit (initial_params)
    # damping: damped Gauss-Newton, iteration k = 0, 1, ... updates by damping^k times the Gauss-Newton step
    # volume: the PDE residual on "plane" (R^2) or "exterior" (Omega = R^2 minus the two strips)
    extra_centers = [(mx, my) for mx in np.linspace(-3, 3, grid) for my in np.linspace(-3, 3, grid)]
    barrier = (STRIP, SLIT)

    # "hybrid": K_fit Gaussians fitted to u_0 plus sharp small Gaussians near Gamma (initial_params_hybrid)
    if params is None:  # params: an already computed initial state
        if init == "hybrid":
            params = initial_params_hybrid(K_fit, n_poly=n_poly, alpha=alpha)
        elif init == "fitted":
            params = initial_params_fitted(K_fit, n_poly=n_poly)
        else:
            params = initial_params(extra_centers, n_poly=n_poly)
    K = params.shape[0] // n_params(n_poly)
    print(f"K = {K} Gaussians (full L, moved centers, polynomial degree {n_poly}), {params.shape[0]} real parameters, "
          f"sigma = {SIGMA}, x0 = {X0}, k = {K_MOMENTUM}, rho = {RHO}, alpha = {alpha}, eps = {eps}, {gauss_steps} "
          f"GN iterations damped by {damping}^k, volume term on {volume}")
    integrator = AnalyticThetaSchroedinger2DFull(params, eps, gauss_steps, barrier=barrier, n_poly=n_poly, alpha=alpha,
                                                 damping=damping, volume=volume)
    start = time.time()
    saved = integrator.integrate(N, T, return_values=True, save_frames=n_frames)
    print(f"Gaussian integration: {time.time() - start:.1f} s")
    frames_params = [params] + [jnp.array(np.real(saved[:, [i]])) for i in range(n_frames)]
    ts = [T * i / n_frames for i in range(n_frames + 1)]

    L, h = 12.0, 0.05
    start = time.time()
    n_fd = int(round(1000 * T))
    g, frames_fd = fd_reference_cached(L, h, T, n_fd, n_frames)
    _, frames_fd_coarse = fd_reference_cached(L, 2 * h, T, n_fd, n_frames)
    print(f"Finite difference reference (h = {h} and {2 * h}): {time.time() - start:.1f} s")

    X, Y = np.meshgrid(g, g, indexing="ij")
    xs, ys = jnp.array(X.ravel()), jnp.array(Y.ravel())
    u_gauss = [np.array(evaluate(solution_family(p, n_poly), xs, ys)).reshape(X.shape) for p in frames_params]

    def l2_grid(v, step=h):
        # over Omega (the barrier is not part of the domain)
        g_ = np.linspace(-L, L, v.shape[0])
        inside = (np.abs(g_)[:, None] < STRIP / 2) & (np.abs(g_)[None, :] > SLIT / 2)
        return np.sqrt(np.sum(np.abs(np.where(inside, 0, v)) ** 2) * step ** 2)

    # ||u||_R2, ||u||_Omega and ||u||_Gamma analytic, the errors on the grid of the reference (over Omega)
    print(f"\n{'t':>5} | {'||u||_R2':>8} | {'||u||_Omega':>11} | {'||u||_Gamma':>11} | {'||u - u_FD||':>12} | "
          f"{'FD: ||u_h - u_2h||':>18}")
    # metrics per frame (returned, in the format of schroedinger_2d_slit_nn.solve_slit_nn)
    metrics = {"tag": f"gauss_K{K}_npoly{n_poly}_rho{RHO}_{volume}_N{N}_eps{eps}_GN{gauss_steps}_damp{damping}",
               "params": int(params.shape[0]), "t": ts, "norm": [], "gamma": [], "error": [], "fd": []}
    for t, p, u, u_fd, u_fd2 in zip(ts, frames_params, u_gauss, frames_fd, frames_fd_coarse):
        f = solution_family(p, n_poly)
        metrics["fd"].append(float(l2_grid(u_fd[::2, ::2] - u_fd2, 2 * h)))
        if jnp.isnan(p).any():
            print(f"{t:5.2f} | nan")
            for key in ("norm", "gamma", "error"):
                metrics[key].append(float("nan"))
            continue
        metrics["norm"].append(float(jnp.sqrt(norm_sq(f, lambda f_, g_: inner_omega(f_, g_, barrier)))))
        metrics["gamma"].append(float(jnp.sqrt(norm_sq(f, lambda f_, g_: inner_gamma(f_, g_, barrier)))))
        metrics["error"].append(float(l2_grid(u - u_fd)))
        print(f"{t:5.2f} | {jnp.sqrt(norm_sq(f)):8.4f} | "
              f"{jnp.sqrt(norm_sq(f, lambda f_, g_: inner_omega(f_, g_, barrier))):11.4f} | "
              f"{jnp.sqrt(norm_sq(f, lambda f_, g_: inner_gamma(f_, g_, barrier))):11.3e} | "
              f"{l2_grid(u - u_fd):12.3e} | {l2_grid(u_fd[::2, ::2] - u_fd2, 2 * h):18.3e}")

    vmax = max(np.abs(u).max() for u in frames_fd)
    norm = plt.matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=vmax)
    fig, axes = plt.subplots(3, n_frames + 1, figsize=(4 * (n_frames + 1), 11), sharex=True, sharey=True)
    for j, t in enumerate(ts):
        for i, (values, name) in enumerate([(np.abs(u_gauss[j]), "|u|, Gaussians"),
                                            (np.abs(frames_fd[j]), "|u|, finite differences"),
                                            (np.abs(u_gauss[j] - frames_fd[j]), "|difference|")]):
            ax = axes[i, j]
            im = ax.pcolormesh(g, g, values.T, shading="auto", cmap="Blues", norm=norm, rasterized=True)
            for sign in (1, -1):
                ax.add_patch(plt.Rectangle((-STRIP / 2, SLIT / 2 if sign > 0 else -L), STRIP, L - SLIT / 2,
                                           color="0.3"))
            if i == 0:
                # centers b of the Gaussians
                centers = np.array(unpack(frames_params[j].ravel(), n_poly)[1])
                ax.plot(centers[:, 0], centers[:, 1], "x", color="C3", ms=4, mew=0.8)
            ax.set_xlim(-8, 6)
            ax.set_ylim(-6, 6)
            ax.set_aspect("equal")
            ax.set_title(f"{name}, t = {t:.2f}")
    fig.colorbar(im, ax=axes, shrink=0.6, label="sqrt scale")
    fig.suptitle(f"Single slit, {K} Gaussians with full L and moved centers (degree {n_poly}), sigma = {SIGMA}, "
                 f"rho = {RHO}, N = {N}, eps = {eps}, alpha = {alpha}, {gauss_steps} GN iterations damped by "
                 f"{damping}^k, volume term on {volume} (crosses: centers)")
    plt.savefig(os.path.join(FOLDER, f"slit_2d_full_sigma{SIGMA}_rho{RHO}_K{K}_npoly{n_poly}_alpha{alpha}_T{T}"
                                     f"_N{N}_eps{eps}"
                                     f"_GN{gauss_steps}_damp{damping}_{init}"
                                     f"{'_exterior' if volume == 'exterior' else ''}.png"), dpi=120, bbox_inches="tight")
    plt.show()
    return metrics


if __name__ == "__main__":
    solve_slit()
