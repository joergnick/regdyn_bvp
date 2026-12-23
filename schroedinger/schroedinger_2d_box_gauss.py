import json
import os.path
import pickle
import sys
import time

from gaussians import _moments_interval_series
from schroedinger_2d_box import X, X0, Y0, KX, KY, SIGMA, IMAGES, T_END, X_REF, FOLDER, CACHE, l2, exact
import jax
from jax import jit, vmap, jacfwd, numpy as jnp
import numpy as np
from numpy.polynomial import chebyshev

jax.config.update("jax_enable_x64", True)

# The box experiment of schroedinger_2d_box (i u_t = -Delta u on (-X, X)^2, Dirichlet, Gaussian pulse, exact solution
# by images) with K Gaussian wave packets times tensor Chebyshev polynomials instead of the network:
#     u = sum_j sum_{m,n <= DEG} c_jmn T_m(x/X) T_n(y/X) exp(-(a1^2 + RHO)(x - b1)^2 + p1 (x - b1) + zeta)
#                                                    * exp(-(a2^2 + RHO)(y - b2)^2 + p2 (y - b2)),
# a, b real, p, zeta, c complex. Same scheme as ThetaSchroedingerNN2D (theta 1/2, GN 10, damping 1, Jacobian recomputed
# every iteration, L2 + alpha H1 seminorm of (u - u_n)/tau on Gamma, 3/2 and 1/2 eps^2/tau^2 regularization), but all
# integrals over Omega and Gamma are analytic: u, Delta u and their parameter derivatives are polynomials of degree
# <= 9 per variable (stored as coefficients in the monomials of xi = x/X, eta = y/X) times the Gaussian of their
# packet, so every integral factorizes into 1D moments int xi^k exp(-A x^2 + B x + C) dx over (-X, X), which are
# evaluated in closed form (power series of the integrand on EDGES sub-intervals, exact up to ~1e-12 relative to the
# mass of the Gaussian). The initial value (image sum = sum of Gaussians) is fitted analytically as well. Only the
# error against the exact solution is measured by quadrature (X_REF).
# usage: python schroedinger_2d_box_gauss.py run eps N | solution eps N | plot

RHO = 0.5
K = 10
DEG = 5
NC = DEG + 1
D = 10  # monomial coefficients per variable: degree <= 9 (parameter derivatives of the Laplacian)
P_PACKET = 4 + 2 * (3 + NC * NC)
N_PARAMS = K * P_PACKET
EDGES = np.linspace(-X, X, 33)
TERMS = 120
HANKEL = np.add.outer(np.arange(D), np.arange(D))
CHEB = np.zeros((NC, D))  # CHEB[m, k]: coefficient of xi^k in T_m(xi)
for _m in range(NC):
    CHEB[_m, :_m + 1] = chebyshev.cheb2poly(np.eye(NC)[_m])
RESULTS = os.path.join(FOLDER, "results_box_gauss.jsonl")


# ---------------------------------------------------------------- analytic moments

def hankel(A, B, C):
    # H[..., k, l] = int_{-X}^{X} xi^(k + l) exp(-A x^2 + B x + C) dx (A > 0): sum over the sub-intervals EDGES of the
    # power series of the integrand around their midpoints (gaussians._moments_interval_series); sub-intervals on
    # which |integrand| < e^-650 contribute 0
    lo, hi = EDGES[:-1], EDGES[1:]
    m, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    A, B, C = A[..., None], B[..., None], C[..., None]
    negligible = jnp.real(C - A * m ** 2 + B * m) + jnp.abs(jnp.real(B - 2 * A * m)) * h < -650
    M = _moments_interval_series(jnp.where(negligible, 1.0, A), jnp.where(negligible, 0j, B),
                                 jnp.where(negligible, 0j, C), 2 * D - 2, lo, hi, terms=TERMS)
    M = jnp.where(negligible[..., None], 0, M).sum(axis=-2) / X ** np.arange(2 * D - 1)
    return M[..., HANKEL]


def pair_hankel(ef, eg):
    # Hankel matrices of conj(exp(phi_f)) exp(phi_g) for all pairs; e = (alpha, beta, gamma) of exp(-alpha x^2 +
    # beta x + gamma), each (n,) -> (n_f, n_g, D, D)
    return hankel(jnp.real(ef[0])[:, None] + jnp.real(eg[0])[None, :], jnp.conj(ef[1])[:, None] + eg[1][None, :],
                  jnp.conj(ef[2])[:, None] + eg[2][None, :])


def x_form(q):
    # (alpha, beta, gamma) in x of the exponent with xi-coefficients q = (q0, q1, q2) (ascending)
    return -q[..., 2] / X ** 2, q[..., 1] / X, q[..., 0]


# ---------------------------------------------------------------- polynomial coefficients (..., D, D) in (xi, eta)

def shift(T, k, axis):
    if k == 0:
        return T
    pad = [(0, 0)] * T.ndim
    pad[axis] = (k, 0)
    return jax.lax.slice_in_dim(jnp.pad(T, pad), 0, D, axis=axis)


def mul(T, q, axis):
    # T times the polynomial q (..., n) in the variable of axis (-2: xi, -1: eta), truncated at degree D - 1
    return sum(q[..., k, None, None] * shift(T, k, axis) for k in range(q.shape[-1]))


def der(T, axis):
    # d/dxi (axis -2) or d/deta (axis -1)
    n = jnp.arange(1, D).reshape((-1, 1) if axis == -2 else (1, -1))
    pad = [(0, 0)] * T.ndim
    pad[axis] = (0, 1)
    return jnp.pad(n * jax.lax.slice_in_dim(T, 1, D, axis=axis), pad)


def grad_factor(T, q, axis):
    # exp(-phi) d/dx (T exp(phi)) (axis -2) or d/dy (axis -1), q: xi- (eta-) coefficients of phi
    return (der(T, axis) + mul(T, jnp.stack([q[..., 1], 2 * q[..., 2]], axis=-1), axis)) / X


def laplace_factor(T, qx, qy):
    # exp(-phi) Delta (T exp(phi)), phi = qx(xi) + qy(eta)
    return grad_factor(grad_factor(T, qx, -2), qx, -2) + grad_factor(grad_factor(T, qy, -1), qy, -1)


# ---------------------------------------------------------------- the ansatz

def unpack(w):
    # w (P_PACKET,): a1, a2, b1, b2, Re(p1, p2, zeta, c), Im(p1, p2, zeta, c)
    z = w[4:4 + 3 + NC * NC] + 1j * w[4 + 3 + NC * NC:]
    return w[0], w[1], w[2], w[3], z[0], z[1], z[2], z[3:].reshape(NC, NC)


def exponents(w):
    # xi- and eta-coefficients (ascending, (3,)) of the exponent of one packet
    a1, a2, b1, b2, p1, p2, zeta, _ = unpack(w)
    al1, al2 = a1 ** 2 + RHO, a2 ** 2 + RHO
    qx = jnp.stack([-al1 * b1 ** 2 - p1 * b1 + zeta, (2 * al1 * b1 + p1) * X, -al1 * X ** 2 + 0j])
    qy = jnp.stack([-al2 * b2 ** 2 - p2 * b2 + 0j, (2 * al2 * b2 + p2) * X, -al2 * X ** 2 + 0j])
    return qx, qy


def polynomial(w):
    c = unpack(w)[7]
    return CHEB.T @ c @ CHEB  # (D, D)


def values(w):
    # polynomial factors of u and Delta u of one packet, and its exponents
    U = polynomial(w)
    qx, qy = exponents(w)
    return U, laplace_factor(U, qx, qy), qx, qy


def tangents(w):
    # polynomial factors of du/dw and d(Delta u)/dw of one packet (P_PACKET, D, D):
    # d/dw (U exp(phi)) = (dU/dw + U dphi/dw) exp(phi)
    U, L, qx, qy = values(w)
    dU = jnp.moveaxis(jacfwd(polynomial)(w), -1, 0)
    dqx, dqy = jacfwd(lambda v: exponents(v)[0])(w).T, jacfwd(lambda v: exponents(v)[1])(w).T
    dU = dU + mul(U, dqx, -2) + mul(U, dqy, -1)
    return U, L, dU, laplace_factor(dU, qx, qy), qx, qy


def evaluate(w, x):
    # u at the points x (2, M), directly from the parametrization (independent of the coefficient representation)
    def chebyshev_values(xi):
        # T_0, ..., T_DEG at xi by the three-term recurrence
        T = [jnp.ones_like(xi), xi]
        for _ in range(NC - 2):
            T.append(2 * xi * T[-1] - T[-2])
        return jnp.stack(T[:NC])

    def packet(v):
        a1, a2, b1, b2, p1, p2, zeta, c = unpack(v)
        tx, ty = chebyshev_values(x[0] / X), chebyshev_values(x[1] / X)
        poly = jnp.einsum("mn,mi,ni->i", c, tx, ty)
        return poly * jnp.exp(-(a1 ** 2 + RHO) * (x[0] - b1) ** 2 + p1 * (x[0] - b1) + zeta
                              - (a2 ** 2 + RHO) * (x[1] - b2) ** 2 + p2 * (x[1] - b2))
    return jnp.sum(vmap(packet)(w.reshape(K, P_PACKET)), axis=0)


# ---------------------------------------------------------------- inner products of families

def volume_inner(F, ef, G, eg, H=None):
    # <sum_j F_j exp(phi_j), sum_i G_i exp(psi_i)>_Omega per packet pair and leading index:
    # F (Kf, p, D, D), G (Kg, q, D, D), e = (qx, qy) each (n, 3) -> (Kf, p, Kg, q)
    if H is None:
        H = pair_hankel(x_form(ef[0]), x_form(eg[0])), pair_hankel(x_form(ef[1]), x_form(eg[1]))
    Hx, Hy = H
    Z = jnp.einsum("jiac,iqcd->jiqad", Hx, G)
    Z = jnp.einsum("jibd,jiqad->jiqab", Hy, Z)
    return jnp.einsum("jpab,jiqab->jpiq", jnp.conj(F), Z)


def edge_inner(F, ef, G, eg, H, alpha):
    # sum over the four edges of Gamma of <f, g> + alpha <d_tan f, d_tan g> (exact), same shapes as volume_inner
    Hx, Hy = H
    total = 0
    for axis, Hpar in [(-2, Hy), (-1, Hx)]:  # edges xi = +-1 (integral in eta) and eta = +-1 (integral in xi)
        tangent_axis = -1 if axis == -2 else -2
        k = 0 if axis == -2 else 1
        for s in (-1.0, 1.0):
            powers = s ** np.arange(D)
            ef_val = jnp.exp(jnp.sum(ef[k] * s ** np.arange(3), axis=-1))  # exp(phi) of the normal variable at s
            eg_val = jnp.exp(jnp.sum(eg[k] * s ** np.arange(3), axis=-1))

            def restrict(T):
                return jnp.einsum("...ab,a->...b" if axis == -2 else "...ab,b->...a", T, powers)

            for Tf, Tg, weight in [(F, G, 1.0),
                                   (grad_factor(F, ef[1 - k][:, None], tangent_axis),
                                    grad_factor(G, eg[1 - k][:, None], tangent_axis), alpha)]:
                f = restrict(Tf) * ef_val[:, None, None]
                g = restrict(Tg) * eg_val[:, None, None]
                total = total + weight * jnp.einsum("jpb,jibd,iqd->jpiq", jnp.conj(f), Hpar, g)
    return total


# ---------------------------------------------------------------- scheme

def make_step(theta=0.5, alpha=1.0, lam=1.0, gauss_steps=10):
    eye = jnp.eye(N_PARAMS)

    def system(w, w0, tau):
        U, L, dU, dL, qx, qy = vmap(tangents)(w.reshape(K, P_PACKET))
        U0, L0, qx0, qy0 = vmap(values)(w0.reshape(K, P_PACKET))
        ef, eg = (qx, qy), (jnp.concatenate([qx, qx0]), jnp.concatenate([qy, qy0]))
        H = pair_hankel(x_form(ef[0]), x_form(eg[0])), pair_hankel(x_form(ef[1]), x_form(eg[1]))
        H_new = H[0][:, :K], H[1][:, :K]
        J = dU / tau - 1j * theta * dL
        R = jnp.concatenate([U / tau - 1j * theta * L, -U0 / tau - 1j * (1 - theta) * L0])[:, None]
        Jb = dU / tau
        Rb = jnp.concatenate([U / tau, -lam * U0 / tau])[:, None]
        G = jnp.real(volume_inner(J, ef, J, ef, H_new) + edge_inner(Jb, ef, Jb, ef, H_new, alpha))
        rhs = jnp.real(volume_inner(J, ef, R, eg, H) + edge_inner(Jb, ef, Rb, eg, H, alpha))
        return G.reshape(N_PARAMS, N_PARAMS), rhs.sum(axis=(2, 3)).ravel()

    @jit
    def step(w0, tau, reg_eps):
        reg = reg_eps ** 2 / tau ** 2

        def iteration(k, carry):
            w, first, last = carry
            G, rhs = system(w, w0, tau)
            factor = jax.scipy.linalg.cho_factor(G + 1.5 * reg * eye)
            du = jax.scipy.linalg.cho_solve(factor, -(rhs + 0.5 * reg * (w - w0)))
            n = jnp.linalg.norm(du)
            return w + du, jnp.where(k == 0, n, first), n

        w, first, last = jax.lax.fori_loop(0, gauss_steps, iteration, (w0, 1.0, 1.0))
        return w, last / first

    return step, system


# ---------------------------------------------------------------- initial value (analytic fit)

def image_terms(y0, k):
    # the 1D image sum at t = 0 as Gaussians exp(-alpha y^2 + beta y + gamma) (sign in gamma): (alpha, beta, gamma)
    a = 1 / (2 * SIGMA ** 2)
    b = 2 * a * y0 + 1j * k
    c = -a * y0 ** 2 - 1j * k * y0 + 0.25 * np.log(2 * a / np.pi)
    alpha, beta, gamma = [], [], []
    for m in range(-IMAGES, IMAGES + 1):
        s = 4 * X * m
        alpha += [a, a]
        beta += [b - 2 * a * s, 2 * a * (2 * X + s) - b]
        gamma += [-a * s ** 2 + b * s + c, -a * (2 * X + s) ** 2 + b * (2 * X + s) + c + 1j * np.pi]
    return jnp.array(alpha), jnp.array(beta, dtype=complex), jnp.array(gamma, dtype=complex)


def initial_guess(seed=0):
    rng = np.random.default_rng(seed)
    a = np.sqrt(1 / (2 * SIGMA ** 2) - RHO)
    w = np.zeros((K, P_PACKET))
    w[:, 0] = w[:, 1] = a
    w[:, 2:4] = rng.uniform(-1.5, 1.5, (K, 2))
    w[0, 2:4] = X0, Y0  # one packet at the pulse
    z = np.zeros((K, 3 + NC * NC), dtype=complex)
    z[:, 0], z[:, 1], z[:, 2], z[:, 3] = 1j * KX, 1j * KY, np.log(0.3), 1.0
    w[:, 4:4 + 3 + NC * NC], w[:, 4 + 3 + NC * NC:] = z.real, z.imag
    return jnp.array(w.ravel())


def fit_initial_condition(steps=3000, seed=0, verbose=True):
    # Levenberg-Marquardt for ||u - u_0||_Omega with analytic integrals (u_0 = images_x(x) images_y(y)); cached
    file = os.path.join(CACHE, f"fit_box_gauss_K{K}_deg{DEG}_rho{RHO}_x{X0}_{Y0}_k{KX}_{KY}_s{SIGMA}_it{steps}"
                               f"_seed{seed}.npy")
    if os.path.exists(file):
        return jnp.array(np.load(file))
    ix, iy = image_terms(X0, KX), image_terms(Y0, KY)
    n_img = len(ix[0])
    # u_0 as a family of separable Gaussians: (n_img^2) packets with polynomial 1
    qx_img = jnp.stack([ix[2], ix[1] * X, -ix[0] * X ** 2 + 0j], axis=-1)
    qy_img = jnp.stack([iy[2], iy[1] * X, -iy[0] * X ** 2 + 0j], axis=-1)
    T_img = jnp.zeros((n_img * n_img, 1, D, D), dtype=complex).at[:, 0, 0, 0].set(1.0)
    e_img = (jnp.repeat(qx_img, n_img, axis=0), jnp.tile(qy_img, (n_img, 1)))
    norm0_sq = jnp.real(jnp.sum(pair_hankel(ix, ix)[..., 0, 0]) * jnp.sum(pair_hankel(iy, iy)[..., 0, 0]))

    @jit
    def loss_and_system(w):
        U, L, dU, dL, qx, qy = vmap(tangents)(w.reshape(K, P_PACKET))
        e = (qx, qy)
        H = pair_hankel(x_form(qx), x_form(qx)), pair_hankel(x_form(qy), x_form(qy))
        H_img = pair_hankel(x_form(qx), x_form(e_img[0])), pair_hankel(x_form(qy), x_form(e_img[1]))
        uu = jnp.real(jnp.sum(volume_inner(U[:, None], e, U[:, None], e, H)))
        u_u0 = volume_inner(dU, e, T_img, e_img, H_img), volume_inner(U[:, None], e, T_img, e_img, H_img)
        G = jnp.real(volume_inner(dU, e, dU, e, H)).reshape(N_PARAMS, N_PARAMS)
        rhs = jnp.real(jnp.sum(volume_inner(dU, e, U[:, None], e, H), axis=(2, 3)) - jnp.sum(u_u0[0], axis=(2, 3)))
        loss = uu - 2 * jnp.real(jnp.sum(u_u0[1])) + norm0_sq
        return loss, G, rhs.ravel()

    w = initial_guess(seed)
    loss, G, rhs = loss_and_system(w)
    mu = 1.0
    for k in range(steps):
        w_new = w - jnp.linalg.solve(G + mu * jnp.eye(N_PARAMS), rhs)
        loss_new, G_new, rhs_new = loss_and_system(w_new)
        if loss_new < loss:
            w, loss, G, rhs, mu = w_new, loss_new, G_new, rhs_new, max(mu / 2, 1e-10)
        else:
            mu = min(mu * 4, 1e6)
        if verbose and k % 200 == 0:
            print(f"LM step {k}, L2 error {np.sqrt(max(float(loss), 0)):.3e}, mu {mu:.1e}", flush=True)
    np.save(file, np.asarray(w))
    return w


# ---------------------------------------------------------------- runs

def tag(eps, N):
    return f"K{K}_deg{DEG}_rho{RHO}_T{T_END}_N{N}_eps{eps}_GN10_damp1.0_recompute_alpha1.0"


def run(eps, N, n_frames=10):
    start = time.time()
    w = fit_initial_condition()
    fit_time = time.time() - start
    step, _ = make_step()
    tau = T_END / N
    frames, ratios = [np.asarray(w)], []
    start = time.time()
    for n in range(N):
        w, ratio = step(w, tau, eps)
        ratios.append(float(ratio))
        if n % 10 == 0:
            print(f"step {n}, GN |last update|/|first update| {float(ratio):.2e}", flush=True)
        if (n + 1) % (N // n_frames) == 0:
            frames.append(np.asarray(w))
        if not np.all(np.isfinite(np.asarray(w))):
            print(f"diverged at step {n}", flush=True)
            frames += [np.full(N_PARAMS, np.nan)] * (n_frames + 1 - len(frames))
            break
    runtime = time.time() - start
    with open(os.path.join(CACHE, f"box_gauss_frames_{tag(eps, N)}.pickle"), "wb") as f:
        pickle.dump(frames, f)
    ts = [T_END * i / n_frames for i in range(n_frames + 1)]
    errors, norms = [], []
    for t, p in zip(ts, frames):
        if np.all(np.isfinite(p)):
            u = evaluate(jnp.array(p), X_REF)
            errors.append(l2(u - exact(X_REF, t)))
            norms.append(l2(u))
        else:
            errors.append(float("nan"))
            norms.append(float("nan"))
    print(" t    | error     | norm", flush=True)
    for t, e, n in zip(ts, errors, norms):
        print(f"{t:.2f} | {e:.3e} | {n:.4f}", flush=True)
    print(f"integration: {runtime:.1f} s", flush=True)
    metrics = {"tag": tag(eps, N), "eps": eps, "N": N, "n_nodes": "analytic", "params": N_PARAMS, "t": ts,
               "error": errors, "norm": norms, "runtime": runtime, "fit_time": fit_time, "fit_error": errors[0],
               "gn_ratios": ratios}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(metrics) + "\n")
    return metrics




def plots():
    import schroedinger_2d_box as box
    box.plots("analytic", RESULTS, "convergence_box_gauss",
              rf"${K}$ Gaussians $\times$ Chebyshev polynomials of degree ${DEG}$, analytic integrals")


def solution_plot(eps, N):
    import schroedinger_2d_box as box
    with open(os.path.join(CACHE, f"box_gauss_frames_{tag(eps, N)}.pickle"), "rb") as f:
        frames = pickle.load(f)
    box.solution_plot(eps, N, evaluate=lambda p, x: evaluate(jnp.array(p), x), frames=frames,
                      name=f"solution_box_gauss_{tag(eps, N)}",
                      label=rf"${K}$ Gaussians $\times$ Chebyshev polynomials of degree ${DEG}$, analytic integrals")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "solution":
        solution_plot(float(sys.argv[2]), int(sys.argv[3]))
    else:
        plots()
