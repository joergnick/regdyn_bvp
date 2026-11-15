import json
import os.path
import pickle
import sys
import time

from gaussians import _moments_interval_series
from schroedinger_2d_slit import X0 as PULSE_X, K_MOMENTUM, SIGMA
from schroedinger_2d_slit_nn import BOX, gauss_legendre_panels
from schroedinger_2d_box_gauss import K, DEG, NC, D, RHO, P_PACKET, N_PARAMS, HANKEL, der, mul, unpack, polynomial
import schroedinger_2d_box as box
import schroedinger_2d_smooth_slit as slit
import jax
from jax import jit, vmap, jacfwd, numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# The smooth slit of schroedinger_2d_smooth_slit with the ansatz of schroedinger_2d_box_gauss (K Gaussian wave packets
# times tensor Chebyshev polynomials of degree DEG in xi = (x - CX)/S, eta = y/S, which lie in [-1, 1] on the box) and
# the same scheme (theta 1/2, GN 10, damping 1, Jacobian recomputed every iteration, L2 + alpha H1 seminorm of
# (u - u_n)/tau on Gamma, 3/2 and 1/2 eps^2/tau^2 regularization). Integrals over Omega = box minus the two walls:
# the box and the straight parts of the walls (rectangles) by the closed-form 1D moments of box_gauss (power series on
# sub-intervals of length <= SUB); the two half-disc caps by closed-form moments in y and a Gauss-Legendre rule in
# theta (x = WX + R sin(theta), spectrally accurate; a Gaussian has no closed-form integral over a disc segment).
# On Gamma: closed-form moments on the box edges and the straight faces of the walls, Gauss-Legendre on the arcs.
# The initial packet is represented exactly by the first packet; the other K - 1 packets start with polynomial 0.
# Coordinates are shifted internally by CX (x' = x - CX); evaluate takes physical points.
# Cheaper variants (volume, ignoring the box: the wave does not reach its edges before T = 0.5; Gamma = the walls):
# - "r2_walls": volume integrals over R^2 minus the walls (|y| <= Y_HI): R^2 by the closed-form moments of a
#   Gaussian, the straight parts as above, the caps by a 2D Gauss-Legendre rule in (theta, s)
# - "r2": volume integrals over R^2 (the equation is also imposed inside the walls)
# usage: python schroedinger_2d_smooth_slit_gauss.py run eps N [volume] | plot [volume]

CX = 0.5 * (BOX[0] + BOX[1])
S = 0.5 * (BOX[1] - BOX[0])
X_LO, X_HI, Y_LO, Y_HI = BOX[0] - CX, BOX[1] - CX, BOX[2], BOX[3]
WX = -CX  # the walls are centered at x' = WX
R, YC = slit.R, slit.YC
SUB = 0.125
TERMS = 120


def edges(lo, hi):
    return np.linspace(lo, hi, int(np.ceil((hi - lo) / SUB - 1e-9)) + 1)


EDGES_X, EDGES_Y, EDGES_WALL = edges(X_LO, X_HI), edges(Y_LO, Y_HI), edges(WX - R, WX + R)
EDGES_UP, EDGES_LO = edges(YC, Y_HI), edges(Y_LO, -YC)
THETA, W_THETA = gauss_legendre_panels([-np.pi / 2, np.pi / 2], 10, 0.5 / R)
XI_CAP = (WX + R * np.sin(THETA)) / S  # the cap nodes in xi and their weights (dx = R cos(theta) dtheta)
W_CAP = R * np.cos(THETA) * W_THETA
# y-range of each cap at the nodes (4 sub-intervals of length <= R/4)
CAP_UP = YC - R * np.cos(THETA)[:, None] * (1 - np.linspace(0, 1, 5))
CAP_LO = -CAP_UP[:, ::-1]
# both caps for the R^2 modes: x = WX + R sin(theta), y = +-(YC - R cos(theta) s), s in [0, 1] (dy = R cos(theta) ds)
_s, _w_s = gauss_legendre_panels([0.0, 1.0], 12, 1.0)
CAP_XI = np.tile(np.repeat(XI_CAP, len(_s)), 2)
CAP_ETA = np.concatenate([sign * (YC - R * np.outer(np.cos(THETA), _s).ravel()) / S for sign in (1.0, -1.0)])
CAP_W = np.tile(np.outer(W_CAP * R * np.cos(THETA), _w_s).ravel(), 2)
# the arcs: nodes (xi, eta), unit tangents, weights
_phi, _w_phi = gauss_legendre_panels([-np.pi / 2, np.pi / 2], 10, 0.5 / R)
ARCS = [((WX + R * np.sin(_phi)) / S, sign * (YC - R * np.cos(_phi)) / S, np.cos(_phi), sign * np.sin(_phi), R * _w_phi)
        for sign in (1.0, -1.0)]
RESULTS = os.path.join(slit.FOLDER, "results_smooth_slit_gauss.jsonl")
LABEL = rf"${K}$ Gaussians $\times$ Chebyshev polynomials of degree ${DEG}$, analytic integrals"


# ---------------------------------------------------------------- moments

def hankel(A, B, C, e):
    # H[..., k, l] = int xi^(k + l) exp(-A x^2 + B x + C) dx over [e[..., 0], e[..., -1]] (x shifted): sum over the
    # sub-intervals [e[..., i], e[..., i + 1]] of the power series of the integrand (gaussians._moments_interval_series,
    # as box_gauss.hankel); e (..., n + 1) broadcasts behind A; sub-intervals with |integrand| < e^-650 contribute 0
    lo, hi = e[..., :-1], e[..., 1:]
    m, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    A, B, C = (v[(Ellipsis,) + (None,) * lo.ndim] for v in (A, B, C))
    negligible = jnp.real(C - A * m ** 2 + B * m) + jnp.abs(jnp.real(B - 2 * A * m)) * h < -650
    M = _moments_interval_series(jnp.where(negligible, 1.0, A), jnp.where(negligible, 0j, B),
                                 jnp.where(negligible, 0j, C), 2 * D - 2, lo, hi, terms=TERMS)
    M = jnp.where(negligible[..., None], 0, M).sum(axis=-2) / S ** np.arange(2 * D - 1)
    return M[..., HANKEL]


def hankel_r2(A, B, C):
    # H[..., k, l] = int_R xi^(k + l) exp(-A x^2 + B x + C) dx (x shifted, A > 0) in closed form:
    # sqrt(pi / A) exp(C + B^2 / (4 A)) times the moments of the normal distribution with mean B / (2 A) and
    # variance 1 / (2 A)
    mean, var = B / (2 * A), 1 / (2 * A)
    E = [jnp.ones_like(mean), mean]
    for n in range(1, 2 * D - 2):
        E.append(mean * E[n] + n * var * E[n - 1])
    M = jnp.stack(E, axis=-1) * (jnp.sqrt(jnp.pi / A) * jnp.exp(C + B ** 2 / (4 * A)))[..., None]
    return (M / S ** np.arange(2 * D - 1))[..., HANKEL]


def x_form(q):
    # (alpha, beta, gamma) in x' of the exponent with xi-coefficients q (ascending)
    return -q[..., 2] / S ** 2, q[..., 1] / S, q[..., 0]


def pair_form(qf, qg):
    # exponent of conj(exp(phi_f)) exp(phi_g) for all pairs (qf (nf, 3), qg (ng, 3))
    (af, bf, cf), (ag, bg, cg) = x_form(qf), x_form(qg)
    return (jnp.real(af)[:, None] + jnp.real(ag)[None, :], jnp.conj(bf)[:, None] + bg[None, :],
            jnp.conj(cf)[:, None] + cg[None, :])


def moments(ef, eg, volume="omega"):
    # the Hankel matrices of all pairs on the intervals of Omega and Gamma (x, y: the box, or R for the R^2 modes)
    px, py = pair_form(ef[0], eg[0]), pair_form(ef[1], eg[1])
    if volume != "omega":
        return {"x": hankel_r2(*px), "y": hankel_r2(*py), "wall": hankel(*px, EDGES_WALL),
                "faces": hankel(*py, EDGES_UP) + hankel(*py, EDGES_LO)}
    return {"x": hankel(*px, EDGES_X), "y": hankel(*py, EDGES_Y), "wall": hankel(*px, EDGES_WALL),
            "faces": hankel(*py, EDGES_UP) + hankel(*py, EDGES_LO),
            "caps": jnp.moveaxis(hankel(*py, CAP_UP) + hankel(*py, CAP_LO), 2, 0)}  # (n_theta, nf, ng, D, D)


def slice_moments(M, n):
    # the moments of the pairs with the first n packets of eg
    return {k: v[..., :n, :, :] for k, v in M.items()}


# ---------------------------------------------------------------- polynomial factors in (xi, eta)

def grad_factor(T, q, axis):
    # exp(-phi) d/dx (T exp(phi)) (axis -2) or d/dy (axis -1), q: xi- (eta-) coefficients of phi
    return (der(T, axis) + mul(T, jnp.stack([q[..., 1], 2 * q[..., 2]], axis=-1), axis)) / S


def laplace_factor(T, qx, qy):
    return grad_factor(grad_factor(T, qx, -2), qx, -2) + grad_factor(grad_factor(T, qy, -1), qy, -1)


def exponents(w):
    a1, a2, b1, b2, p1, p2, zeta, _ = unpack(w)
    al1, al2 = a1 ** 2 + RHO, a2 ** 2 + RHO
    qx = jnp.stack([-al1 * b1 ** 2 - p1 * b1 + zeta, (2 * al1 * b1 + p1) * S, -al1 * S ** 2 + 0j])
    qy = jnp.stack([-al2 * b2 ** 2 - p2 * b2 + 0j, (2 * al2 * b2 + p2) * S, -al2 * S ** 2 + 0j])
    return qx, qy


def values(w):
    U = polynomial(w)
    qx, qy = exponents(w)
    return U, laplace_factor(U, qx, qy), qx, qy


def tangents(w):
    U, L, qx, qy = values(w)
    dU = jnp.moveaxis(jacfwd(polynomial)(w), -1, 0)
    dqx, dqy = jacfwd(lambda v: exponents(v)[0])(w).T, jacfwd(lambda v: exponents(v)[1])(w).T
    dU = dU + mul(U, dqx, -2) + mul(U, dqy, -1)
    return U, L, dU, laplace_factor(dU, qx, qy), qx, qy


def evaluate(w, x):
    # u at the physical points x (2, M) directly from the parametrization
    def chebyshev_values(xi):
        T = [jnp.ones_like(xi), xi]
        for _ in range(NC - 2):
            T.append(2 * xi * T[-1] - T[-2])
        return jnp.stack(T[:NC])

    xs = x[0] - CX

    def packet(v):
        a1, a2, b1, b2, p1, p2, zeta, c = unpack(v)
        poly = jnp.einsum("mn,mi,ni->i", c, chebyshev_values(xs / S), chebyshev_values(x[1] / S))
        return poly * jnp.exp(-(a1 ** 2 + RHO) * (xs - b1) ** 2 + p1 * (xs - b1) + zeta
                              - (a2 ** 2 + RHO) * (x[1] - b2) ** 2 + p2 * (x[1] - b2))
    return jnp.sum(vmap(packet)(jnp.asarray(w).reshape(K, P_PACKET)), axis=0)


# ---------------------------------------------------------------- inner products of families

def separable(F, G, Hx, Hy):
    # sum_abcd conj(F_jpab) Hx_jiac Hy_jibd G_iqcd
    Z = jnp.einsum("jiac,iqcd->jiqad", Hx, G)
    Z = jnp.einsum("jibd,jiqad->jiqab", Hy, Z)
    return jnp.einsum("jpab,jiqab->jpiq", jnp.conj(F), Z)


def phi(q, s):
    # exponent with the coefficients q (n, 3) at the points s (m,) -> (n, m)
    return q[:, 0, None] + q[:, 1, None] * s + q[:, 2, None] * s ** 2


def volume_inner(F, ef, G, eg, M, volume="omega"):
    # <sum_j F_j exp(phi_j), sum_i G_i exp(psi_i)>_Omega per packet pair and leading index: F (Kf, p, D, D),
    # G (Kg, q, D, D), e = (qx, qy) each (n, 3), M = moments(ef, eg, volume) -> (Kf, p, Kg, q)
    if volume == "r2":
        return separable(F, G, M["x"], M["y"])
    total = separable(F, G, M["x"], M["y"]) - separable(F, G, M["wall"], M["faces"])
    if volume == "r2_walls":  # caps: 2D Gauss-Legendre
        f, g = point_values(F, ef, CAP_XI, CAP_ETA), point_values(G, eg, CAP_XI, CAP_ETA)
        return total - jnp.einsum("jpm,m,iqm->jpiq", jnp.conj(f), CAP_W, g)
    # caps: closed form in y, Gauss-Legendre in theta
    powers = XI_CAP[None, :] ** np.arange(D)[:, None]  # (D, n_theta)
    ex = jnp.exp(jnp.conj(phi(ef[0], XI_CAP))[:, None, :] + phi(eg[0], XI_CAP)[None, :, :]) * W_CAP  # (Kf, Kg, n)
    Fx = jnp.einsum("jpab,at->jptb", F, powers)
    Gx = jnp.einsum("iqcd,ct->iqtd", G, powers)
    Z = jnp.einsum("tjibd,jit,iqtd->jiqtb", M["caps"], ex, Gx)
    return total - jnp.einsum("jptb,jiqtb->jpiq", jnp.conj(Fx), Z)


def point_values(T, e, xi, eta):
    # T(xi, eta) exp(phi) at the points (xi, eta): T (n, p, D, D) -> (n, p, m)
    v = jnp.einsum("kpab,am,bm->kpm", T, xi[None, :] ** np.arange(D)[:, None], eta[None, :] ** np.arange(D)[:, None])
    return v * jnp.exp(phi(e[0], xi) + phi(e[1], eta))[:, None, :]


def boundary_inner(F, ef, G, eg, M, alpha, volume="omega"):
    # <f, g>_Gamma + alpha <d_tan f, d_tan g>_Gamma (same shapes as volume_inner); R^2 modes: Gamma = the walls
    total = 0
    faces = [(-2, (WX - R) / S, M["faces"]), (-2, (WX + R) / S, M["faces"])]  # faces of the walls
    straight = faces if volume != "omega" else (
        [(-2, X_LO / S, M["y"]), (-2, X_HI / S, M["y"])] + faces  # box edges x = const
        + [(-1, Y_LO / S, M["x"] - M["wall"]), (-1, Y_HI / S, M["x"] - M["wall"])])  # box edges y = const
    for axis, s, H in straight:
        k = 0 if axis == -2 else 1  # the variable fixed at s
        tangent_axis = -1 if axis == -2 else -2
        powers = s ** np.arange(D)
        ef_val = jnp.exp(jnp.sum(ef[k] * s ** np.arange(3), axis=-1))
        eg_val = jnp.exp(jnp.sum(eg[k] * s ** np.arange(3), axis=-1))

        def restrict(T):
            return jnp.einsum("...ab,a->...b" if axis == -2 else "...ab,b->...a", T, powers)

        for Tf, Tg, weight in [(F, G, 1.0), (grad_factor(F, ef[1 - k][:, None], tangent_axis),
                                             grad_factor(G, eg[1 - k][:, None], tangent_axis), alpha)]:
            f = restrict(Tf) * ef_val[:, None, None]
            g = restrict(Tg) * eg_val[:, None, None]
            total = total + weight * jnp.einsum("jpb,jibd,iqd->jpiq", jnp.conj(f), H, g)
    for xi, eta, tx, ty, w in ARCS:
        def on_arc(T, e):
            value = point_values(T, e, xi, eta)
            tangential = (tx * point_values(grad_factor(T, e[0][:, None], -2), e, xi, eta)
                          + ty * point_values(grad_factor(T, e[1][:, None], -1), e, xi, eta))
            return value, tangential
        (f, ft), (g, gt) = on_arc(F, ef), on_arc(G, eg)
        total = total + jnp.einsum("jpm,m,iqm->jpiq", jnp.conj(f), w, g) \
            + alpha * jnp.einsum("jpm,m,iqm->jpiq", jnp.conj(ft), w, gt)
    return total


# ---------------------------------------------------------------- scheme

def make_step(theta=0.5, alpha=1.0, lam=1.0, gauss_steps=10, volume="omega"):
    eye = jnp.eye(N_PARAMS)

    def system(w, w0, tau):
        U, L, dU, dL, qx, qy = vmap(tangents)(w.reshape(K, P_PACKET))
        U0, L0, qx0, qy0 = vmap(values)(w0.reshape(K, P_PACKET))
        ef, eg = (qx, qy), (jnp.concatenate([qx, qx0]), jnp.concatenate([qy, qy0]))
        M = moments(ef, eg, volume)
        M_new = slice_moments(M, K)
        J = dU / tau - 1j * theta * dL
        R_vol = jnp.concatenate([U / tau - 1j * theta * L, -U0 / tau - 1j * (1 - theta) * L0])[:, None]
        Jb = dU / tau
        Rb = jnp.concatenate([U / tau, -lam * U0 / tau])[:, None]
        G = jnp.real(volume_inner(J, ef, J, ef, M_new, volume) + boundary_inner(Jb, ef, Jb, ef, M_new, alpha, volume))
        rhs = jnp.real(volume_inner(J, ef, R_vol, eg, M, volume) + boundary_inner(Jb, ef, Rb, eg, M, alpha, volume))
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


def initial_value():
    # u_0 of the slit, exp(-|x - (PULSE_X, 0)|^2 / (2 SIGMA^2) + i K x) / (sqrt(pi) SIGMA), as the first packet; the
    # other packets (polynomial 0) in front of the walls (moving left) and behind the opening (moving right)
    a = np.sqrt(1 / (2 * SIGMA ** 2) - RHO)
    centers = [(PULSE_X, 0.0, 1), (-3.0, 0.0, 1), (-2.0, 1.5, -1), (-2.0, -1.5, -1), (-1.2, 0.0, -1),
               (-1.2, 2.5, -1), (-1.2, -2.5, -1), (1.0, 0.0, 1), (2.0, 1.5, 1), (2.0, -1.5, 1)]
    w = np.zeros((K, P_PACKET))
    z = np.zeros((K, 3 + NC * NC), dtype=complex)
    for j, (x, y, direction) in enumerate(centers[:K]):
        w[j, :4] = a, a, x - CX, y
        z[j, 0] = direction * 1j * K_MOMENTUM
    z[0, 2] = np.log(1 / (np.sqrt(np.pi) * SIGMA)) + 1j * K_MOMENTUM * PULSE_X
    z[0, 3] = 1.0  # c_00
    w[:, 4:4 + 3 + NC * NC], w[:, 4 + 3 + NC * NC:] = z.real, z.imag
    return jnp.array(w.ravel())


# ---------------------------------------------------------------- runs

def suffix(volume):
    return "" if volume == "omega" else f"_{volume}"


def tag(eps, N, T=slit.T_END, volume="omega"):
    return f"K{K}_deg{DEG}_rho{RHO}_R{R}_T{T}_N{N}_eps{eps}_GN10_damp1.0_recompute_alpha1.0{suffix(volume)}"


def frames_file(eps, N, T=slit.T_END, volume="omega"):
    return os.path.join(slit.CACHE, f"smooth_slit_gauss_frames_{tag(eps, N, T, volume)}.pickle")


def results_file(volume="omega"):
    return os.path.join(slit.FOLDER, f"results_smooth_slit_gauss{suffix(volume)}.jsonl")


def label(volume="omega"):
    return LABEL + {"omega": "", "r2_walls": r" over $\mathbb{R}^2$ minus the walls",
                    "r2": r" over $\mathbb{R}^2$"}[volume]


def run(eps, N, n_frames=10, T=slit.T_END, volume="omega"):
    w = initial_value()
    step, _ = make_step(volume=volume)
    tau = T / N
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
    with open(frames_file(eps, N, T, volume), "wb") as f:
        pickle.dump(frames, f)
    ts = [T * i / n_frames for i in range(n_frames + 1)]
    error = slit.errors(frames, evaluate, T, n_frames)
    print(" t    | error     | FD reference error (estimate)", flush=True)
    for t, (e, r) in zip(ts, error):
        print(f"{t:.2f} | {e:.3e} | {r:.1e}", flush=True)
    print(f"integration: {runtime:.1f} s", flush=True)
    metrics = {"tag": tag(eps, N, T, volume), "eps": eps, "N": N, "n_nodes": "analytic", "T": T, "params": N_PARAMS,
               "t": ts, "volume": volume, "error": [e for e, _ in error], "fd_error": [r for _, r in error],
               "runtime": runtime, "gn_ratios": ratios}
    with open(results_file(volume), "a") as f:
        f.write(json.dumps(metrics) + "\n")
    return metrics


def plots(volume="omega"):
    box.plots("analytic", results_file(volume), f"convergence_smooth_slit_gauss{suffix(volume)}", label(volume),
              folder=slit.FOLDER,
              title=rf"2D Schr\"odinger, smooth slit (walls $|x| \le {R:g}$, round ends), Gaussian pulse")
    slit.best_solution_plot(results_file(volume), evaluate, lambda r: frames_file(r["eps"], r["N"], volume=volume),
                            f"solution_smooth_slit_gauss_best{suffix(volume)}", label(volume))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]), volume=sys.argv[4] if len(sys.argv) > 4 else "omega")
    else:
        plots(*sys.argv[2:3])
