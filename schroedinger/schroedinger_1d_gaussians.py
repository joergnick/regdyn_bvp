import os.path
import time

from gaussians import *
from schroedinger_1d import ThetaSchroedinger1D, FOLDER
import matplotlib.pyplot as plt

# 1D linear Schrödinger equation on the whole real line,  i u_t = - u_xx,  with a sum of K complex Gaussians as
# parametrization. The Gauss-Newton scheme is run twice:
#   - with all integrals over R computed analytically (AnalyticThetaSchroedinger1D)
#   - with Simpson quadrature on the truncated domain [-L, L] (ThetaSchroedinger1D without boundary terms)
#
# Initial condition u_0 = (1 + x) exp(-a0 x^2 + b0 x) = (1 + d/db) G(x, 0; b) at b = b0, where G is a Gaussian.
# A Gaussian stays a Gaussian under the free Schrödinger flow, with (s = 1 + 4i a0 t)
#     a(t) = a0/s,  b(t) = b/s,  c(t) = i b^2 t/s - log(s)/2,
# and since d/db commutes with the flow, the exact solution is u(t) = (1 + dc/db + x db/db) G(x, t; b0).

A0, B0 = 1.0, 1.0j


def exact_family(t):
    s = 1 + 4j * A0 * t
    Q = jnp.zeros((1, DEG), dtype=jnp.complex128).at[0, 0].set(1 + 2j * B0 * t / s).at[0, 1].set(1 / s)
    return Q, jnp.array([A0 / s]), jnp.array([B0 / s]), jnp.array([1j * B0 ** 2 * t / s - 0.5 * jnp.log(s)])


def l2_error_analytic(params, family):
    # ||u(params) - family||_{L2(R)}, computed exactly
    Q, a, b, c = family
    return jnp.sqrt(norm_sq(concat(solution_family(params), (-Q, a, b, c))))


def initial_params(K):
    # The amplitudes exp(gamma) enter linearly: for fixed alpha, beta they are obtained by an (exact) L2
    # projection, which gives the starting point for Levenberg-Marquardt on all parameters.
    alpha = jnp.ones(K, dtype=jnp.complex128)
    beta = B0 + jnp.linspace(-1, 1, K)
    basis = solution_family(jnp.concatenate([alpha, beta, jnp.zeros(K)]).reshape(-1, 1))
    amplitudes = jnp.linalg.solve(inner(basis, basis), jnp.sum(inner(basis, exact_family(0.0)), axis=1))
    params = jnp.concatenate([alpha, beta, jnp.log(amplitudes)]).reshape(-1, 1)
    print("Error after projection:", l2_error_analytic(params, exact_family(0.0)))
    return fit_initial_condition_analytic(params, exact_family(0.0), 3000)


def compare_analytic_and_quadrature():
    K = 4
    N = 256
    T = 1
    eps = 1e-3
    gauss_steps = 10
    L = 20
    resolutions_quad = [25, 50, 100, 200, 400]
    save_frames = 4

    resolution_plot = 1000
    vertices = jnp.array([[-L], [L]])
    xx_plot = jnp.linspace(-L, L, resolution_plot).reshape(1, -1)

    params = initial_params(K)
    print("Error after fitting:", l2_error_analytic(params, exact_family(0.0)))
    Ts = [T * (i + 1) / save_frames for i in range(save_frames)]

    def run(integrator):
        start = time.time()
        saved_p = integrator.integrate(N, T, return_values=True, save_frames=save_frames)
        elapsed = time.time() - start
        errors = [l2_error_analytic(jnp.array(saved_p[:, [i]]), exact_family(Ts[i])) for i in range(save_frames)]
        return integrator.params, errors, elapsed

    print("--- analytic integrals ---")
    params_analytic, errors_analytic, time_analytic = run(
        AnalyticThetaSchroedinger1D(xx_plot, params, eps, gauss_steps, theta=0.5))

    nn_forward, _ = make_forward_gaussians(K)
    results_quad = []
    for res in resolutions_quad:
        print(f"--- Simpson quadrature on [-{L}, {L}], resolution_quad = {res} ---")
        params_quad, errors_quad, time_quad = run(
            ThetaSchroedinger1D(vertices, xx_plot, res, params, nn_forward, eps, gauss_steps, theta=0.5,
                                quad_type="simpson", boundary_weight=0.0))
        diff = l2_error_analytic(params_quad, solution_family(params_analytic))
        results_quad.append((params_quad, errors_quad, diff, time_quad))

    print(f"\nL2(R) errors at times {Ts} (N = {N}, eps = {eps}, K = {K})")
    print(f"{'method':>22} | " + " | ".join(f"t = {t:<6}" for t in Ts) + " | diff to analytic | time [s]")
    print(f"{'analytic':>22} | " + " | ".join(f"{e:.3e}" for e in errors_analytic) + f" | {0:16.3e} | {time_analytic:.1f}")
    for res, (_, errors_quad, diff, time_quad) in zip(resolutions_quad, results_quad):
        print(f"{f'Simpson, res = {res}':>22} | " + " | ".join(f"{e:.3e}" for e in errors_quad)
              + f" | {diff:16.3e} | {time_quad:.1f}")

    # Left: solution at T. Right: errors at T against the quadrature resolution
    x = xx_plot[0]
    res_shown = resolutions_quad[1]
    u_quad = nn_forward(results_quad[1][0], xx_plot).ravel()
    u_analytic = nn_forward(params_analytic, xx_plot).ravel()
    u_exact = evaluate(exact_family(T), x)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, part, name in zip(axes[:2], [jnp.real, jnp.abs], ["Re u", "|u|"]):
        ax.plot(x, part(evaluate(exact_family(0.0), x)), color="gray", lw=1, label="exact, t = 0")
        ax.plot(x, part(u_exact), "k", lw=2, label=f"exact, t = {T}")
        ax.plot(x, part(u_analytic), "--", label="analytic integrals")
        ax.plot(x, part(u_quad), ":", lw=2, label=f"Simpson, res = {res_shown}")
        ax.set_xlim(-8, 12)
        ax.set_title(f"{name}")
    axes[0].legend(fontsize=8)

    ax = axes[2]
    ax.loglog(resolutions_quad, [r[1][-1] for r in results_quad], "o-", label="Simpson: error to exact")
    # Differences below ~1e-8 are not resolved by the analytic norm (see norm_sq) and are shown at that level
    norm_floor = 1e-8
    ax.loglog(resolutions_quad, [max(r[2], norm_floor) for r in results_quad], "s-",
              label="Simpson: difference to analytic")
    ax.axhline(errors_analytic[-1], color="k", ls="--", label="analytic: error to exact")
    ax.axhline(norm_floor, color="gray", ls=":", label="resolution of the analytic norm")
    ax.set_xlabel(f"resolution_quad (nodes on [-{L}, {L}])")
    ax.set_title(f"L2 errors at t = {T}")
    ax.legend(fontsize=8)

    fig.suptitle(f"1D Schrödinger on R, sum of {K} Gaussians, N = {N}, eps = {eps}")
    fig.tight_layout()
    plt.savefig(os.path.join(FOLDER, f"gaussians_analytic_vs_quadrature_K{K}_N{N}_eps{eps}.png"), dpi=150)
    plt.show()


def spacetime_plot():
    # Space-time plot of the solution computed with analytic integrals; the parameters are saved at every step
    K = 4
    N = 256
    T = 1
    eps = 1e-3
    gauss_steps = 10
    x_range = (-10, 15)
    resolution_plot = 500

    x = jnp.linspace(*x_range, resolution_plot)
    params = initial_params(K)
    integrator = AnalyticThetaSchroedinger1D(x.reshape(1, -1), params, eps, gauss_steps, theta=0.5)
    saved_p = integrator.integrate(N, T, return_values=True, save_frames=N)
    saved_p = np.concatenate([np.array(params), saved_p], axis=1)
    ts = np.linspace(0, T, N + 1)

    nn_forward, _ = make_forward_gaussians(K)
    u = np.stack([np.array(nn_forward(jnp.array(saved_p[:, [i]]), x.reshape(1, -1))).ravel() for i in range(N + 1)])
    u_exact = np.stack([np.array(evaluate(exact_family(t), x)) for t in ts])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    re_max = np.max(np.abs(u.real))
    panels = [(np.abs(u), "|u|", dict(cmap="Blues", vmin=0)),
              (u.real, "Re u", dict(cmap="RdBu_r", vmin=-re_max, vmax=re_max)),
              (np.abs(u - u_exact), "|u - u_exact|",
               dict(cmap="Oranges", norm=plt.matplotlib.colors.LogNorm(vmin=1e-7, vmax=np.abs(u - u_exact).max())))]
    for ax, (values, name, style) in zip(axes, panels):
        im = ax.pcolormesh(x, ts, values, shading="auto", rasterized=True, **style)
        fig.colorbar(im, ax=ax)
        ax.set_title(name)
        ax.set_xlabel("x")
    axes[0].set_ylabel("t")

    fig.suptitle(f"1D Schrödinger on R, sum of {K} Gaussians (analytic integrals), N = {N}, eps = {eps}")
    fig.tight_layout()
    plt.savefig(os.path.join(FOLDER, f"gaussians_spacetime_K{K}_N{N}_eps{eps}.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    compare_analytic_and_quadrature()
    spacetime_plot()
