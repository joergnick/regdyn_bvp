import os.path
import time

from gaussians_2d import *
from schroedinger_1d import FOLDER_2D as FOLDER
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import matplotlib.pyplot as plt

# Single-slit experiment for  i u_t = -Delta u  on Omega = R^2 minus the barrier
#     [-d/2, d/2] x [a/2, inf)  and  [-d/2, d/2] x (-inf, -a/2]   (two half-infinite strips of width d),
# with homogeneous Dirichlet bc on Gamma, the boundary of the strips (the bc is only imposed on this interface, the
# interior of the strips is not part of Omega). A Gaussian wave packet with momentum k in x-direction starts at x0 < 0.
# The solution is approximated by a sum of K 2D Gaussians (gaussians_2d), and every time step solves the regularized
# least-squares problem of the implicit midpoint rule (= Crank-Nicolson for this linear problem)
#     ||(u_{n+1} - u_n)/tau - i Delta (u_{n+1} + u_n)/2||^2_Omega + ||(u_{n+1} - u_n)/tau||^2_Gamma
#         + alpha ||d_tau (u_{n+1} - u_n)/tau||^2_Gamma   (d_tau: tangential derivative, H1 seminorm on Gamma)
# with Gauss-Newton; all integrals over Omega and Gamma are analytic.
# As there is no closed form solution, the result is compared to a finite difference Crank-Nicolson reference.

X0, K_MOMENTUM, SIGMA = -5.0, 4.0, 0.5
SLIT = 2.0  # a
STRIP = 0.4  # d


def initial_packet(sigma=SIGMA):
    # u_0 = exp(-((x-x0)^2 + y^2)/(2 sigma^2) + i k x) / (sqrt(pi) sigma), as Gaussian parameters
    ax = 1 / (2 * sigma ** 2)
    amplitude = np.exp(-X0 ** 2 / (2 * sigma ** 2)) / (np.sqrt(np.pi) * sigma)
    return ax, X0 / sigma ** 2 + 1j * K_MOMENTUM, ax, 0.0, amplitude


def initial_params(extra_centers, alpha_extra=1.0, n_poly=0):
    # The incoming packet exactly, plus Gaussians with zero polynomial prefactor at the given centers (with momentum
    # -k for x < 0 (reflected waves) and +k for x >= 0 (transmitted waves)), which the dynamics can switch on
    ax0, bx0, ay0, by0, c0 = initial_packet()
    mx, my = np.array(extra_centers).T
    momentum = np.where(mx < 0, -K_MOMENTUM, K_MOMENTUM)
    ax = np.concatenate([[ax0], np.full(len(mx), alpha_extra)])
    bx = np.concatenate([[bx0], 2 * alpha_extra * mx + 1j * momentum])
    ay = np.concatenate([[ay0], np.full(len(mx), alpha_extra)])
    by = np.concatenate([[by0], 2 * alpha_extra * my])
    coeffs = np.zeros((len(monomials(n_poly)), len(mx) + 1), dtype=np.complex128)
    coeffs[0, 0] = c0  # constant coefficient of the incoming packet
    return jnp.array(np.concatenate([ax, bx, ay, by, coeffs.ravel()]).astype(np.complex128).reshape(-1, 1))


def fd_reference(L, h, T, n_steps, n_frames):
    # Crank-Nicolson with the 5-point Laplacian on [-L, L]^2 (Dirichlet on the box), the nodes in the barrier
    # (|x| <= d/2, |y| >= a/2) are Dirichlet nodes as well. Returns the grid axis and the solution at n_frames + 1
    # equidistant times.
    n = int(round(2 * L / h)) + 1
    g = np.linspace(-L, L, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    free = (np.abs(X) < L - h / 2) & (np.abs(Y) < L - h / 2)
    free &= ~((np.abs(X) <= STRIP / 2 + 1e-12) & (np.abs(Y) >= SLIT / 2 - 1e-12))
    D = sp.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]) / h ** 2
    lap = (sp.kron(D, sp.identity(n)) + sp.kron(sp.identity(n), D)).tocsr()
    idx = np.flatnonzero(free.ravel())
    lap = lap[idx][:, idx]
    dt = T / n_steps
    A = (sp.identity(len(idx)) - 0.5j * dt * lap).tocsc()
    B = (sp.identity(len(idx)) + 0.5j * dt * lap).tocsr()
    lu = splu(A)

    ax0, bx0, ay0, by0, c0 = initial_packet()
    u = np.exp(-ax0 * X ** 2 + bx0 * X - ay0 * Y ** 2 + by0 * Y) * c0
    v = u.ravel()[idx]
    frames = [np.where(free, u, 0)]
    for s in range(1, n_steps + 1):
        v = lu.solve(B @ v)
        if s % (n_steps // n_frames) == 0:
            w = np.zeros(n * n, dtype=np.complex128)
            w[idx] = v
            frames.append(w.reshape(n, n))
    return g, frames


def fd_reference_cached(L, h, T, n_steps, n_frames, cache_dir=os.path.expanduser("~/.cache/regdyn_bvp/fd_reference")):
    # fd_reference, computed once per setup and stored (compressed) outside the repository; the key contains
    # everything the reference depends on
    key = (f"x0{X0}_k{K_MOMENTUM}_sigma{SIGMA}_slit{SLIT}_strip{STRIP}_L{L}_h{h}_T{T}_steps{n_steps}"
           f"_frames{n_frames}")
    file = os.path.join(cache_dir, key + ".npz")
    if os.path.exists(file):
        data = np.load(file)
        return data["g"], list(data["frames"])
    g, frames = fd_reference(L, h, T, n_steps, n_frames)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(file, g=g, frames=np.array(frames))
    return g, frames


def free_space_check():
    # Without wall, a single Gaussian is exact; the zero-amplitude Gaussians must stay (almost) switched off
    T, N, eps = 0.5, 200, 1e-3
    params = initial_params([(-1.0, 0.0), (1.0, 0.0)])
    integrator = AnalyticThetaSchroedinger2D(params, eps, 10, barrier=None)
    integrator.integrate(N, T)
    exact = free_gaussian_family(*initial_packet(), T)
    error = jnp.sqrt(norm_sq(concat(solution_family(integrator.params), scale(exact, -1.0))))
    print(f"Free space check (T = {T}, N = {N}): L2(R^2) error {error:.3e}, "
          f"|c| of the extra Gaussians {np.abs(np.array(split_params(integrator.params)[4][0, 1:]))}")


def solve_slit(n_poly=0, grid=7, alpha=1.0):
    # n_poly: total degree of the polynomial prefactors. grid: the zero-amplitude Gaussians are placed on a
    # grid x grid grid of [-3, 3]^2 (K = grid^2 + 1 Gaussians). alpha: weight of the H1 seminorm on Gamma
    T = 1.0
    N = 400
    n_frames = 4
    eps = 1e-3
    gauss_steps = 3
    # Zero-amplitude Gaussians on a grid around the barrier, with variance 1/(2 alpha_extra) = 2
    extra_centers = [(mx, my) for mx in np.linspace(-3, 3, grid) for my in np.linspace(-3, 3, grid)]
    alpha_extra = 0.25

    params = initial_params(extra_centers, alpha_extra, n_poly)
    K = params.shape[0] // n_params(n_poly)
    print(f"K = {K} Gaussians with polynomial prefactors of degree {n_poly} ({params.shape[0]} complex parameters), "
          f"slit width {SLIT}, strip width {STRIP}, k = {K_MOMENTUM}")
    barrier = (STRIP, SLIT)
    integrator = AnalyticThetaSchroedinger2D(params, eps, gauss_steps, barrier=barrier, n_poly=n_poly, alpha=alpha)
    start = time.time()
    saved = integrator.integrate(N, T, return_values=True, save_frames=n_frames)
    print(f"Gaussian integration: {time.time() - start:.1f} s")
    frames_params = [params] + [jnp.array(saved[:, [i]]) for i in range(n_frames)]
    ts = [T * i / n_frames for i in range(n_frames + 1)]

    L, h = 12.0, 0.05
    start = time.time()
    g, frames_fd = fd_reference(L, h, T, 1000, n_frames)
    _, frames_fd_coarse = fd_reference(L, 2 * h, T, 1000, n_frames)
    print(f"Finite difference reference (h = {h} and {2 * h}): {time.time() - start:.1f} s")

    X, Y = np.meshgrid(g, g, indexing="ij")
    xs, ys = jnp.array(X.ravel()), jnp.array(Y.ravel())
    u_gauss = [np.array(evaluate(solution_family(p, n_poly), xs, ys)).reshape(X.shape) for p in frames_params]

    def l2_grid(v, step=h):
        # over Omega: the Gaussians are not zero inside the barrier, which is not part of the domain
        n = v.shape[0]
        g_ = np.linspace(-L, L, n)
        inside = (np.abs(g_)[:, None] < STRIP / 2) & (np.abs(g_)[None, :] > SLIT / 2)
        return np.sqrt(np.sum(np.abs(np.where(inside, 0, v)) ** 2) * step ** 2)

    print(f"\n{'t':>5} | {'||u||_Omega':>11} | {'||u||_Gamma':>11} | {'||u - u_FD||':>12} | {'FD: ||u_h - u_2h||':>18}")
    for t, p, u, u_fd, u_fd2 in zip(ts, frames_params, u_gauss, frames_fd, frames_fd_coarse):
        u_wall = jnp.sqrt(norm_sq(solution_family(p, n_poly), lambda f, g_: inner_gamma(f, g_, barrier)))
        u_norm = jnp.sqrt(norm_sq(solution_family(p, n_poly), lambda f, g_: inner_omega(f, g_, barrier)))
        print(f"{t:5.2f} | {u_norm:11.4f} | {u_wall:11.3e} | "
              f"{l2_grid(u - u_fd):12.3e} | {l2_grid(u_fd[::2, ::2] - u_fd2, 2 * h):18.3e}")

    # Snapshots: Gaussians (top), finite differences (middle), difference (bottom)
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
                ax.add_patch(plt.Rectangle((-STRIP / 2, sign * SLIT / 2 if sign > 0 else -L), STRIP,
                                           L - SLIT / 2, color="0.3"))
            ax.set_xlim(-8, 6)
            ax.set_ylim(-6, 6)
            ax.set_aspect("equal")
            ax.set_title(f"{name}, t = {t:.2f}")
    fig.colorbar(im, ax=axes, shrink=0.6, label="sqrt scale")
    fig.suptitle(f"Single slit (width {SLIT}, barrier width {STRIP}), {K} Gaussians x polynomials of degree {n_poly}, "
                 f"analytic integrals, N = {N}, eps = {eps}, alpha = {alpha}, {gauss_steps} GN iterations")
    plt.savefig(os.path.join(FOLDER, f"slit_2d_d{STRIP}_sigma{SIGMA}_K{K}_npoly{n_poly}_alpha{alpha}_N{N}_eps{eps}"
                                     f"_GN{gauss_steps}.png"), dpi=120,
                bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    free_space_check()
    solve_slit(n_poly=1)
    # n_poly=2 diverges for eps = 1e-3 (Gauss-Newton with frozen Jacobian), see the notes in the conversation log
