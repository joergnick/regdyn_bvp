import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from jax import jit

import gaussians_2d_full as gf
from gaussians_2d_full import (tangent_polys, laplace, derivative_x, derivative_y, pair_moments, inner,
                               _inner_lines, evaluate)

jax.config.update("jax_enable_x64", True)

# Wave packets "Gaussian x Fourier basis": the solution is a sum of P packets
#     u(x) = sum_j g_j(x) sum_k a_jk exp(i k.x),   k in the set KS of integer modes,
# with the full Gaussians g_j(x) = exp(-(x-b)^T A (x-b) + p^T (x-b) + gamma) of gaussians_2d_full (moved center,
# A = Re(conj(L)^T L) + rho I + i (M + M^T)/2, chirp) and complex coefficients a_jk. All integrals are analytic:
# e^{ik.x} g_j is again a Gaussian (linear term shifted by i k), and the inner product of
#     e^{ik.x} P(x - b_j) g_j   and   e^{ik'.x} Q(x - b_l) g_l
# only depends on k' - k. Every function the scheme needs (u, Delta u, tangential derivatives on Gamma, the
# derivatives with respect to the parameters) is of the form
#     sum_k e^{ik.x} alpha(k) [S_0 + k_1 S_1 + k_2 S_2 + |k|^2 S_3](x - b_j) g_j(x)
# with polynomials S_q (a "stack") and a weight alpha over the k grid, e.g. Delta(e^{ik.x} P g)
# = e^{ik.x} (Delta(P g) + 2i k.grad(P g) - |k|^2 P g). So all inner products follow from the moments of the
# P x P packet pairs with the 441 shifts k' - k (monomial basis tables F) and correlations of the weights over the k
# grid (FFT).
#
# Parameters per packet (real): the 20 Gaussian parameters of gaussians_2d_full (L, b, p, xi, M; without its
# polynomial coefficient, which is fixed to 1) and the real and imaginary parts of the 121 coefficients a_jk.

K_DEGREE = 3
# the modes k = (k1, k2) with k1, k2 >= 0 and k1 + k2 <= K_DEGREE (ordered like the monomials of total degree
# <= K_DEGREE): 10 modes per packet
KS = np.array([(s - j, j) for s in range(K_DEGREE + 1) for j in range(s + 1)])
K_LO = KS.min(axis=0)
SPAN = KS.max(axis=0) - K_LO
# all differences d = k' - k of two modes (a rectangle), and the index of k' - k in DS for all pairs (k, k')
DS = np.array([(d1, d2) for d1 in range(-SPAN[0], SPAN[0] + 1) for d2 in range(-SPAN[1], SPAN[1] + 1)])
D_INDEX = ((KS[None, :, 0] - KS[:, None, 0] + SPAN[0]) * (2 * SPAN[1] + 1)
           + (KS[None, :, 1] - KS[:, None, 1] + SPAN[1]))
H_K = np.stack([np.ones(len(KS)), KS[:, 0], KS[:, 1], np.sum(KS ** 2, axis=1)])  # (4, n_modes): 1, k1, k2, |k|^2
N_FFT = int(2 * SPAN.max() + 2)  # FFT grid for the correlations over the modes (>= 2 SPAN + 1: no wrap-around)
D = 5  # polynomial array size (degree <= 4 needed: Laplacians of the quadratic tangent polynomials)
NB = D * D  # monomial basis of the D x D polynomial arrays
N_GAUSS = 20
N_PER = N_GAUSS + 2 * len(KS)
GAUSS_ROWS = np.r_[0:16, 18:22]  # rows of the gaussians_2d_full layout (n_poly = 0) without the coefficient
RHO = 0.02  # lower bound of Re A (the envelope must be able to spread)
gf.RHO = RHO  # local_exponent of gaussians_2d_full reads the module constant


def n_params(n_packets):
    return n_packets * N_PER


def split(theta):
    # theta (P * N_PER,) packet-major -> Gaussian parameters (P, 20) and coefficients a (P, 121)
    t = theta.reshape(-1, N_PER)
    return t[:, :N_GAUSS], t[:, N_GAUSS:N_GAUSS + len(KS)] + 1j * t[:, N_GAUSS + len(KS):]


def gauss_theta(g):
    # the Gaussian parameters in the layout of gaussians_2d_full (n_poly = 0, coefficient 1, parameter-major)
    P = g.shape[0]
    full = jnp.zeros((P, 22)).at[:, GAUSS_ROWS].set(g).at[:, 16].set(1.0)
    return full.T.reshape(-1, 1)


def exponents(theta):
    # (A, beta, gamma, z) of the P Gaussians (local coordinates w = x - z)
    return gf.local_exponent(gauss_theta(split(theta)[0]), 0)


def gaussian_tangents(theta):
    # polynomials of (d g_j / d gaussian parameter r) / g_j, (P, 20, D, D) (with the center shift, as in
    # gaussians_2d_full.tangent_polys)
    du = tangent_polys(gauss_theta(split(theta)[0]), 0, with_laplace=False)[0]
    return du[:, GAUSS_ROWS]


def one(P):
    return jnp.zeros((P, 1, D, D), dtype=jnp.complex128).at[:, 0, 0, 0].set(1.0)


# --- stacks: (P, R, 4, NB), the polynomials S_q of 1, k_1, k_2, |k|^2

def _stack(*parts):
    P, R = parts[0].shape[:2]
    full = [p if p is not None else jnp.zeros((P, R, D, D), dtype=jnp.complex128) for p in parts]
    return jnp.stack(full, axis=2).reshape(P, R, 4, NB)


def stack_u(Q, exps):
    return _stack(Q, None, None, None)


def stack_laplace(Q, exps):
    f = (Q, *exps)
    return _stack(laplace(f)[0], 2j * derivative_x(f)[0], 2j * derivative_y(f)[0], -Q)


def stack_dx(Q, exps):
    return _stack(derivative_x((Q, *exps))[0], 1j * Q, None, None)


def stack_dy(Q, exps):
    return _stack(derivative_y((Q, *exps))[0], None, 1j * Q, None)


# --- the moment tables F[j, c, l, d, c'] = <w^c g_j e^{ik.x}, w^c' g_l e^{i(k+d).x}> (independent of k)

def tables(exps1, exps2, barrier):
    P1, P2 = exps1[0].shape[0], exps2[0].shape[0]
    basis = jnp.broadcast_to(jnp.eye(NB, dtype=jnp.complex128).reshape(1, NB, D, D), (P1, NB, D, D))
    A, beta, gamma, z = exps2
    d = jnp.array(DS, dtype=jnp.float64)
    # e^{id.x} = e^{id.w + id.z}: linear term beta + i d, constant gamma + i d.z
    shifted = (jnp.broadcast_to(jnp.eye(NB, dtype=jnp.complex128).reshape(1, NB, D, D), (P2 * len(DS), NB, D, D)),
               jnp.repeat(A, len(DS), axis=0),
               (beta[:, None, :] + 1j * d[None]).reshape(-1, 2),
               (gamma[:, None] + 1j * jnp.einsum("di,li->ld", d, jnp.real(z))).reshape(-1),
               jnp.repeat(z, len(DS), axis=0))
    f = (basis, *exps1)
    M = pair_moments(f, shifted, barrier)

    def shape(T):
        return T.reshape(P1, NB, P2, len(DS), NB)

    if barrier is None:
        return {"plane": shape(inner(f, shifted, M))}
    return {"plane": shape(inner(f, shifted, M)),
            "faces": shape(_inner_lines(f, shifted, M, faces=True, ends=False)),
            "ends": shape(_inner_lines(f, shifted, M, faces=False, ends=True))}


# --- inner products of the function sets

def _grid(alpha_h):
    # (..., n_modes) -> (..., N_FFT, N_FFT), the mode k = (k1, k2) at the index k - K_LO, zero elsewhere
    grid = jnp.zeros(alpha_h.shape[:-1] + (N_FFT, N_FFT), dtype=jnp.complex128)
    return grid.at[..., KS[:, 0] - K_LO[0], KS[:, 1] - K_LO[1]].set(alpha_h)


def _correlation(alpha_x, alpha_y):
    # C[j, l, q, q', d] = sum_k conj(alpha_x[j](k) h_q(k)) alpha_y[l](k + d) h_q'(k + d)  (cross-correlation by FFT)
    U = jnp.fft.fft2(_grid(alpha_x[:, None, :] * H_K[None]))  # (P, 4, 32, 32)
    V = jnp.fft.fft2(_grid(alpha_y[:, None, :] * H_K[None]))
    C = jnp.fft.ifft2(jnp.conj(U)[:, None, :, None] * V[None, :, None, :])  # (P, P, 4, 4, 32, 32)
    return C[..., DS[:, 0] % N_FFT, DS[:, 1] % N_FFT]


def inner_ss(Sx, ax, Sy, ay, F):
    # <X_(j,r), Y_(l,s)> for X_(j,r) = sum_k e^{ik.x} ax[j](k) [stack Sx[j, r]] g_j (and Y alike): (P, Rx, P, Ry)
    Hm = jnp.einsum("jcldm,jlqpd->jlqpcm", F, _correlation(ax, ay))
    return jnp.einsum("jaqc,lbpm,jlqpcm->jalb", jnp.conj(Sx), Sy, Hm)


def inner_ds(S1, Sy, ay, F):
    # <X_(j,k0), Y_(l,s)> for the coefficient directions X_(j,k0) = e^{ik0.x} [stack S1[j]] g_j: (P, 121, P, Ry)
    G1 = jnp.einsum("jqc,jcldm->jqldm", jnp.conj(S1), F)
    E = jnp.einsum("jqldm,lbpm->jqlbpd", G1, Sy)  # (P, 4, P, Ry, 4, 441), on the d grid
    # R(k0) = sum_k' ay[l](k') h_q'(k') E(k' - k0): convolution of W = ay h with e~(m) = E(-m)
    W = jnp.fft.fft2(_grid(ay[:, None, :] * H_K[None]))  # (P, 4, 32, 32)
    e = jnp.zeros(E.shape[:-1] + (N_FFT, N_FFT), dtype=jnp.complex128)
    e = e.at[..., (-DS[:, 0]) % N_FFT, (-DS[:, 1]) % N_FFT].set(E)
    R = jnp.fft.ifft2(jnp.fft.fft2(e) * W[None, None, :, None])  # (P, 4, P, Ry, 4, 32, 32)
    R = jnp.sum(R, axis=4)[..., KS[:, 0] - K_LO[0], KS[:, 1] - K_LO[1]]  # (P, 4, P, Ry, n_modes)
    return jnp.einsum("qk,jqlbk->jklb", H_K, R)


def inner_dd(S1x, S1y, F):
    # <X_(j,k0), Y_(l,k0')> for coefficient directions of both sets: (P, 121, P, 121)
    E = jnp.einsum("jqc,lpm,jcldm->jqlpd", jnp.conj(S1x), S1y, F)
    return jnp.einsum("qk,pn,jqlpkn->jkln", H_K, H_K, E[..., D_INDEX])


# --- the scheme

def real_system(HGG, HDG, HDD):
    # real Gram matrix Re(J^H J) for the real parameters (per packet: 20 Gaussian, 121 Re a, 121 Im a), from the
    # complex inner products of the Gaussian tangents t and the coefficient directions psi (Im a: direction i psi)
    P = HGG.shape[0]
    G = jnp.zeros((P, N_PER, P, N_PER))
    n = len(KS)
    g, re, im = slice(0, N_GAUSS), slice(N_GAUSS, N_GAUSS + n), slice(N_GAUSS + n, N_PER)
    HGD = jnp.conj(jnp.transpose(HDG, (2, 3, 0, 1)))
    G = G.at[:, g, :, g].set(jnp.real(HGG))
    G = G.at[:, re, :, g].set(jnp.real(HDG)).at[:, im, :, g].set(jnp.imag(HDG))
    G = G.at[:, g, :, re].set(jnp.real(HGD)).at[:, g, :, im].set(-jnp.imag(HGD))
    G = G.at[:, re, :, re].set(jnp.real(HDD)).at[:, re, :, im].set(-jnp.imag(HDD))
    G = G.at[:, im, :, re].set(jnp.imag(HDD)).at[:, im, :, im].set(jnp.real(HDD))
    return G.reshape(P * N_PER, P * N_PER)


def real_rhs(cG, cD):
    # Re <direction, r>: Gaussian (P, 20), coefficient Re a: Re <psi, r>, Im a: Re <i psi, r> = Im <psi, r>
    return jnp.concatenate([jnp.real(cG), jnp.real(cD), jnp.imag(cD)], axis=1).reshape(-1)


class FourierPacketScheme:
    # The regularized theta-scheme of AnalyticThetaSchroedinger2DFull for this parametrization (all integrals
    # analytic, PDE residual on R^2, L2 + alpha H1 boundary term on Gamma, Gauss-Newton with the Jacobian frozen
    # at theta_n, damped by damping^k)
    def __init__(self, params, reg_eps, gauss_iter_steps, barrier, theta=0.5, lambda_dampening=1.0, alpha=1.0,
                 damping=0.9, recompute_jacobian=False):
        # recompute_jacobian: Gauss-Newton with the Jacobian (and system matrix) of the current iterate
        self.recompute_jacobian = recompute_jacobian
        self.params = jnp.asarray(params).ravel()
        self.reg_eps, self.gauss_iter_steps, self.barrier = reg_eps, gauss_iter_steps, barrier
        self.theta, self.lambda_dampening, self.alpha, self.damping = theta, lambda_dampening, alpha, damping

    def make_step(self, tau):
        th, alpha, barrier = self.theta, self.alpha, self.barrier

        def boundary(Fn):
            return {"l2": Fn["faces"] + Fn["ends"], "faces": Fn["faces"], "ends": Fn["ends"]}

        @jit
        def assemble(params):
            exps = exponents(params)
            a = split(params)[1]
            P = a.shape[0]
            T, O = gaussian_tangents(params), one(P)
            Fn = tables(exps, exps, barrier)
            B = boundary(Fn)
            # volume: J = d(u)/tau - i theta d(Delta u)
            SJ = stack_u(T, exps) / tau - 1j * th * stack_laplace(T, exps)
            S1 = (stack_u(O, exps) / tau - 1j * th * stack_laplace(O, exps))[:, 0]
            # boundary: d(u)/tau, tangential derivatives d_y on the faces, d_x on the ends
            parts = [(SJ, S1, Fn["plane"], 1.0),
                     (stack_u(T, exps) / tau, stack_u(O, exps)[:, 0] / tau, B["l2"], 1.0),
                     (stack_dy(T, exps) / tau, stack_dy(O, exps)[:, 0] / tau, B["faces"], alpha),
                     (stack_dx(T, exps) / tau, stack_dx(O, exps)[:, 0] / tau, B["ends"], alpha)]
            HGG = sum(w * inner_ss(S, a, S, a, F) for S, _, F, w in parts)
            HDG = sum(w * inner_ds(S1_, S, a, F) for S, S1_, F, w in parts)
            HDD = sum(w * inner_dd(S1_, S1_, F) for _, S1_, F, w in parts)
            G = real_system(HGG, HDG, HDD) + 3 / 2.0 * self.reg_eps ** 2 / tau ** 2 * jnp.eye(params.shape[0])
            return G, parts

        @jit
        def rhs(params, params0, parts, params_jac):
            # residual: u/tau - i theta Delta u (iterate) - u0/tau - i (1 - theta) Delta u0 (start) on R^2,
            # (u - lambda u0)/tau (and its tangential derivatives) on Gamma; projected on the Jacobian of params_jac
            # (theta_n, or the iterate with recompute_jacobian)
            exps0, exps, exps_j = exponents(params0), exponents(params), exponents(params_jac)
            a0, a, a_j = split(params0)[1], split(params)[1], split(params_jac)[1]
            P = a.shape[0]
            O = one(P)
            Fk, F0 = tables(exps_j, exps, barrier), tables(exps_j, exps0, barrier)
            residual = [
                (0, Fk["plane"], stack_u(O, exps) / tau - 1j * th * stack_laplace(O, exps), a, 1.0),
                (0, F0["plane"], -stack_u(O, exps0) / tau - 1j * (1 - th) * stack_laplace(O, exps0), a0, 1.0),
                (1, Fk["faces"] + Fk["ends"], stack_u(O, exps) / tau, a, 1.0),
                (1, F0["faces"] + F0["ends"], -self.lambda_dampening * stack_u(O, exps0) / tau, a0, 1.0),
                (2, Fk["faces"], stack_dy(O, exps) / tau, a, alpha),
                (2, F0["faces"], -self.lambda_dampening * stack_dy(O, exps0) / tau, a0, alpha),
                (3, Fk["ends"], stack_dx(O, exps) / tau, a, alpha),
                (3, F0["ends"], -self.lambda_dampening * stack_dx(O, exps0) / tau, a0, alpha)]
            cG = sum(w * inner_ss(parts[i][0], a_j, S, ar, F)[..., 0].sum(axis=2) for i, F, S, ar, w in residual)
            cD = sum(w * inner_ds(parts[i][1], S, ar, F)[..., 0].sum(axis=2) for i, F, S, ar, w in residual)
            return real_rhs(cG, cD) + 1 / 2.0 * self.reg_eps ** 2 / tau ** 2 * (params - params0)

        def step(params):
            params0 = params
            G, parts = assemble(params0)
            factor = scipy.linalg.cho_factor(np.asarray(G))
            p, p_jac = params0, params0
            updates = []
            for k in range(self.gauss_iter_steps):
                if self.recompute_jacobian and k > 0:
                    # the Jacobian (and system matrix) of the iterate; the residual still refers to theta_n
                    G, parts = assemble(p)
                    factor = scipy.linalg.cho_factor(np.asarray(G))
                    p_jac = p
                update = scipy.linalg.cho_solve(factor, -np.asarray(rhs(p, params0, parts, p_jac)))
                updates.append(np.linalg.norm(update))
                p = p + self.damping ** k * jnp.asarray(update)
            # convergence indicator: |last update| / |first update|
            self.gn_ratios.append(updates[-1] / updates[0] if len(updates) > 1 else np.nan)
            return p

        return step

    def integrate(self, steps, time_bound, save_frames=10, callback=None):
        saved, tau = [], time_bound / steps
        self.gn_ratios = []
        step = self.make_step(tau)
        for i in range(steps):
            try:
                self.params = step(self.params)
            except (np.linalg.LinAlgError, ValueError):
                self.params = jnp.full_like(self.params, jnp.nan)
            if i % 10 == 0:
                print(f"integration step {i}", flush=True)
            if (i + 1) % (steps // save_frames) == 0:
                saved.append(self.params)
                if callback is not None:
                    callback(len(saved), (i + 1) * tau, self.params)
            if not jnp.all(jnp.isfinite(self.params)):
                print(f"diverged at step {i}", flush=True)
                saved += [self.params] * (save_frames - len(saved))
                break
        return saved


# --- fit of the initial condition

def fit_initial_condition(theta, target, reg_eps=1e-2, steps=100):
    # Regularized dynamical fitting as gaussians_2d_full.fit_initial_condition (IntegratorFittingInitialRK4): with
    # the misfit f = u_target - u(theta_start) fixed, integrate (M(theta) + eps^2 I) theta' = Re(J^H f) over the
    # pseudo-time [0, 1] with the classical Runge-Kutta method; M = Re(J^H J) on R^2, all analytic.
    # target: parameters of packets that represent u_0 exactly.
    exps_t, a_t = exponents(target), split(target)[1]
    exps_s, a_s = exponents(theta), split(theta)[1]
    S_t, S_s = stack_u(one(a_t.shape[0]), exps_t), stack_u(one(a_s.shape[0]), exps_s)

    @jit
    def velocity(t):
        exps, a = exponents(t), split(t)[1]
        Su, S1 = stack_u(gaussian_tangents(t), exps), stack_u(one(a.shape[0]), exps)[:, 0]
        F = tables(exps, exps, None)["plane"]
        G = real_system(inner_ss(Su, a, Su, a, F), inner_ds(S1, Su, a, F), inner_dd(S1, S1, F))
        Ft, Fs = tables(exps, exps_t, None)["plane"], tables(exps, exps_s, None)["plane"]
        cG = (inner_ss(Su, a, S_t, a_t, Ft)[..., 0].sum(axis=2) - inner_ss(Su, a, S_s, a_s, Fs)[..., 0].sum(axis=2))
        cD = inner_ds(S1, S_t, a_t, Ft)[..., 0].sum(axis=2) - inner_ds(S1, S_s, a_s, Fs)[..., 0].sum(axis=2)
        return jnp.linalg.solve(G + reg_eps ** 2 * jnp.eye(t.shape[0]), real_rhs(cG, cD))

    tau = 1.0 / steps
    for _ in range(steps):
        k1 = velocity(theta)
        k2 = velocity(theta + 0.5 * tau * k1)
        k3 = velocity(theta + 0.5 * tau * k2)
        k4 = velocity(theta + tau * k3)
        theta = theta + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return theta


def distance(theta, target):
    # ||u(theta) - u(target)||_{L2(R^2)}, analytic
    total = 0.0
    for p1, s1 in [(theta, 1), (target, -1)]:
        for p2, s2 in [(theta, 1), (target, -1)]:
            e1, e2 = exponents(p1), exponents(p2)
            a1, a2 = split(p1)[1], split(p2)[1]
            F = tables(e1, e2, None)["plane"]
            total += s1 * s2 * jnp.real(jnp.sum(inner_ss(stack_u(one(a1.shape[0]), e1), a1,
                                                         stack_u(one(a2.shape[0]), e2), a2, F)))
    return jnp.sqrt(jnp.maximum(total, 0.0))


# --- evaluation and norms

def evaluate_u(params, x, y, chunk=20000):
    # u at the points (x, y) (1D arrays)
    exps = exponents(params)
    a = split(params)[1]
    P = a.shape[0]
    out = []
    for s in range(0, x.shape[0], chunk):
        xs, ys = x[s:s + chunk], y[s:s + chunk]
        phase = jnp.exp(1j * (xs[:, None] * KS[None, :, 0] + ys[:, None] * KS[None, :, 1]))  # (n, 121)
        u = 0
        for j in range(P):
            g = evaluate((one(P)[j:j + 1], *(e[j:j + 1] for e in exps)), xs, ys)
            u = u + g * (phase @ a[j])
        out.append(u)
    return jnp.concatenate(out)


def norms(params, barrier, alpha=0.0):
    # ||u||_{L2(R^2)} and ||u||_Gamma (L2 + alpha H1 seminorm), analytic
    exps = exponents(params)
    a = split(params)[1]
    O = one(a.shape[0])
    F = tables(exps, exps, barrier)
    S = stack_u(O, exps)
    plane = jnp.real(jnp.sum(inner_ss(S, a, S, a, F["plane"])))
    gamma = jnp.real(jnp.sum(inner_ss(S, a, S, a, F["faces"] + F["ends"])))
    if alpha:
        Sy, Sx = stack_dy(O, exps), stack_dx(O, exps)
        gamma += alpha * jnp.real(jnp.sum(inner_ss(Sy, a, Sy, a, F["faces"]) + inner_ss(Sx, a, Sx, a, F["ends"])))
    return jnp.sqrt(jnp.maximum(plane, 0)), jnp.sqrt(jnp.maximum(gamma, 0))


def pack_packets(L, b, p, xi, a, M=None):
    # arrays over the P packets -> theta (P * N_PER,)
    P = len(b)
    M = np.zeros((P, 2, 2)) if M is None else np.asarray(M)
    g = np.asarray(gf.pack(L, b, p, xi, np.ones((1, P)), M)).reshape(22, P).T[:, GAUSS_ROWS]
    a = np.asarray(a)
    return jnp.array(np.concatenate([g, a.real, a.imag], axis=1).ravel())
