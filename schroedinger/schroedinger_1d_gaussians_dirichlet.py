import os.path

from gaussians import *
from schroedinger_1d import ThetaSchroedinger1D, FOLDER
from schroedinger_1d_gaussians import exact_family, B0
import matplotlib.pyplot as plt

# 1D linear Schrödinger equation  i u_t = - u_xx  on Omega = (-X, X), X = 2, with homogeneous Dirichlet bc.
# The parametrization is a sum of K complex Gaussians, each multiplied by a quadratic polynomial, and every time
# step solves (Gauss-Newton, regularized)
#     ||(u_{n+1} - u_n)/h - i theta u_xx(p_{n+1}) - i (1-theta) u_xx(p_n)||^2_Omega + |(u_{n+1} - u_n)/h|^2_Gamma
# with Gamma = {-X, X}. All integrals over Omega are computed exactly (complex error function); as a check, the
# same scheme is run with Simpson quadrature.
#
# Exact solution by the method of images: with G the free (whole line) solution from schroedinger_1d_gaussians,
#     u(x, t) = sum_m [ G(x + 4Xm, t) - G(2X - x + 4Xm, t) ],
# which is odd with respect to x = X and x = -X and hence vanishes there for all t. Its initial value is
# u_0 = (1 + x) exp(-x^2 + i x) minus its reflections (plus exponentially small images).

X = 2.0
DOMAIN = (-X, X)
IMAGES = 6  # |m| <= IMAGES; the neglected images are below exp(-(4X * IMAGES)^2 / 40) at t <= 1.5
N_POLY = 2  # degree of the polynomial prefactor of each Gaussian


def exact_family_dirichlet(t):
    G = exact_family(t)
    terms = []
    for m in range(-IMAGES, IMAGES + 1):
        terms.append(transform(G, 1, 4 * X * m))
        Q, a, b, c = transform(G, -1, 2 * X + 4 * X * m)
        terms.append((-Q, a, b, c))
    return concat(*terms)


def l2_error_analytic(params, family):
    # ||u(params) - family||_{L2(Omega)}, computed exactly
    Q, a, b, c = family
    return jnp.sqrt(norm_sq(concat(solution_family(params, N_POLY), (-Q, a, b, c)), DOMAIN))


def initial_params(K, alpha_init):
    # K Gaussians with variance 1/(2 alpha_init), centered at equidistant points of [-X, X], with the momentum B0
    # of the initial wave packet. The polynomial prefactors enter linearly: c_0k + c_1k x + c_2k x^2 are obtained by
    # an exact L2 projection and converted to exp(gamma_k) (1 + q_1k x + q_2k x^2). Then Levenberg-Marquardt.
    centers = jnp.linspace(-X, X, K)
    alpha = jnp.full(K, alpha_init, dtype=jnp.complex128)
    beta = 2 * alpha_init * centers + B0
    gaussians = (jnp.tile(alpha, N_POLY + 1), jnp.tile(beta, N_POLY + 1), jnp.zeros((N_POLY + 1) * K, jnp.complex128))
    monomials = jnp.repeat(jnp.eye(N_POLY + 1, DEG, dtype=jnp.complex128), K, axis=0)
    basis = (monomials, *gaussians)
    target = exact_family_dirichlet(0.0)
    coeffs = jnp.linalg.solve(inner(basis, basis, DOMAIN),
                              jnp.sum(inner(basis, target, DOMAIN), axis=1)).reshape(N_POLY + 1, K)
    params = jnp.concatenate([alpha, beta, jnp.log(coeffs[0]), (coeffs[1:] / coeffs[0]).ravel()]).reshape(-1, 1)
    print(f"K = {K} Gaussians with quadratic prefactors. Error after projection:",
          l2_error_analytic(params, target))
    return fit_initial_condition_analytic(params, target, 3000, domain=DOMAIN, n_poly=N_POLY)


def solve_dirichlet():
    T = 1.5
    N = 768
    eps = 3e-3
    gauss_steps = 10
    K = 9
    alpha_init = 4.0
    resolution_quad = 100
    resolution_plot = 400
    save_frames = N

    x = jnp.linspace(-X, X, resolution_plot)
    xx_plot = x.reshape(1, -1)
    params = initial_params(K, alpha_init)
    print("Error after fitting:", l2_error_analytic(params, exact_family_dirichlet(0.0)),
          " |u(+-X)|:", jnp.abs(evaluate(solution_family(params, N_POLY), jnp.array(DOMAIN))))

    ts = np.linspace(0, T, N + 1)
    report_steps = [N // 4, N // 2, 3 * N // 4, N]

    print("--- analytic integrals ---")
    integrator = AnalyticThetaSchroedinger1D(xx_plot, params, eps, gauss_steps, theta=0.5, domain=DOMAIN,
                                             lambda_dampening=1.0, n_poly=N_POLY)
    saved_analytic = np.concatenate([np.array(params), integrator.integrate(N, T, True, save_frames)], axis=1)

    print(f"--- Simpson quadrature, resolution_quad = {resolution_quad} ---")
    nn_forward, _ = make_forward_gaussians(K, N_POLY)
    integrator = ThetaSchroedinger1D(jnp.array([[-X], [X]]), xx_plot, resolution_quad, params, nn_forward, eps,
                                     gauss_steps, theta=0.5, lambda_dampening=1.0, quad_type="simpson",
                                     boundary_weight=1.0)
    saved_quad = np.concatenate([np.array(params), integrator.integrate(N, T, True, save_frames)], axis=1)

    def p(saved, n):
        return jnp.array(saved[:, [n]])

    print(f"\nL2(Omega) errors (K = {K}, N = {N}, eps = {eps})")
    print(f"{'t':>6} | {'analytic':>9} | {'Simpson':>9} | {'difference':>10} | {'|u(-X)|, |u(X)| (analytic)':>26}")
    for n in report_steps:
        u_border = jnp.abs(evaluate(solution_family(p(saved_analytic, n), N_POLY), jnp.array(DOMAIN)))
        print(f"{ts[n]:6.3f} | {l2_error_analytic(p(saved_analytic, n), exact_family_dirichlet(ts[n])):.3e} | "
              f"{l2_error_analytic(p(saved_quad, n), exact_family_dirichlet(ts[n])):.3e} | "
              f"{l2_error_analytic(p(saved_quad, n), solution_family(p(saved_analytic, n), N_POLY)):.3e} | "
              f"{u_border[0]:.2e}, {u_border[1]:.2e}")

    # Space-time plots: numerical solution (top) and exact solution (bottom), pointwise error and L2 error over time
    u = np.stack([np.array(nn_forward(p(saved_analytic, n), xx_plot)).ravel() for n in range(N + 1)])
    u_exact = np.stack([np.array(evaluate(exact_family_dirichlet(t), x)) for t in ts])
    error = np.abs(u - u_exact)
    error_steps = np.arange(0, N + 1, 8)
    l2_errors = {name: [l2_error_analytic(p(saved, n), exact_family_dirichlet(ts[n])) for n in error_steps]
                 for name, saved in [("analytic integrals", saved_analytic), (f"Simpson, res = {resolution_quad}",
                                                                              saved_quad)]}

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    abs_max = max(np.abs(u).max(), np.abs(u_exact).max())
    re_max = max(np.abs(u.real).max(), np.abs(u_exact.real).max())
    for row, (values, label) in enumerate([(u, "numerical"), (u_exact, "exact")]):
        for col, (part, name, style) in enumerate([(np.abs, "|u|", dict(cmap="Blues", vmin=0, vmax=abs_max)),
                                                   (np.real, "Re u", dict(cmap="RdBu_r", vmin=-re_max,
                                                                         vmax=re_max))]):
            ax = axes[row, col]
            im = ax.pcolormesh(x, ts, part(values), shading="auto", rasterized=True, **style)
            fig.colorbar(im, ax=ax)
            ax.set_title(f"{name}, {label}")
            ax.set_ylabel("t")
    for ax in axes[:, :2].ravel():
        ax.set_xlabel("x")

    ax = axes[0, 2]
    im = ax.pcolormesh(x, ts, error, shading="auto", rasterized=True, cmap="Oranges",
                       norm=plt.matplotlib.colors.LogNorm(vmin=1e-7, vmax=error.max()))
    fig.colorbar(im, ax=ax)
    ax.set_title("|u - u_exact| (analytic integrals)")
    ax.set_xlabel("x")
    ax.set_ylabel("t")

    ax = axes[1, 2]
    for name, values in l2_errors.items():
        ax.semilogy(ts[error_steps], values, label=name)
    ax.set_xlabel("t")
    ax.set_title("L2(Omega) error")
    ax.legend()

    fig.suptitle(f"1D Schrödinger on (-{X:g}, {X:g}), Dirichlet bc, {K} Gaussians x quadratic polynomials "
                 f"(analytic integrals), N = {N}, eps = {eps}")
    fig.tight_layout()
    plt.savefig(os.path.join(FOLDER, f"gaussians_dirichlet_spacetime_K{K}_npoly{N_POLY}_N{N}_eps{eps}.png"),
                dpi=150)
    plt.show()


if __name__ == "__main__":
    solve_dirichlet()
