import os
import pickle
import time

import jax
from jax import jit, vmap, jacfwd, numpy as jnp
import numpy as np
from numpy.polynomial import chebyshev

import problem

jax.config.update("jax_enable_x64", True)

# K = 100 Gaussian wave packets times polynomials of total degree DEG (1: linear; env MINI_DEG) (no adaptivity) for
# the semiclassical slit of problem.py:
#     u = sum_j sum_{m + n <= DEG} c_jmn T_m(xi) T_n(eta) exp(-alpha_j1 (x - b_j1)^2 + p_j1 (x - b_j1) + zeta_j)
#                                                         * exp(-alpha_j2 (y - b_j2)^2 + p_j2 (y - b_j2)),
# xi = (x - CX) / S, eta = y / S, alpha = a^2 + RHO + i g (decay >= RHO, chirp g), b real, p, zeta, c complex.
# u_0: packet 0 = u_0 exactly; the other 99 have amplitude 0 (c = 0, decay ALPHA_EXTRA), placed around the slit with
# the wave vectors of the incoming, reflected, transmitted and diffracted waves (extra_packets).
# Scheme: the theta = 1/2 least-squares step with regularization: minimize over w_{n+1}
#     ||(u_{n+1} - u_n) / tau - i (A u_{n+1} + A u_n) / 2||^2_{L2(R^2)}
#     + ||(u_{n+1} - u_n) / tau||^2_{L2(Gamma)} + ||d_tan (u_{n+1} - u_n) / tau||^2_{L2(Gamma)}
#     + regularization eps^2 / tau^2 |w_{n+1} - w_n|^2 (Gauss-Newton: 3/2 in the matrix, 1/2 in the right-hand side),
# A = DIFFUSION Delta - V / DELTA (A u of a packet is again a polynomial times its Gaussian), Gamma = the walls; all
# volume integrals in closed form over R^2 (Gaussian moments), Gamma: Gauss-Legendre on the faces, the arcs.
# Gauss-Newton: GN_STEPS iterations, the Jacobian recomputed every RECOMPUTE-th, started at w_n.

K_MAX = 100  # with problem.INIT: the number of packets of that fit (no slot for u_0)
if problem.INIT:
    with open(os.path.join(problem.CACHE, problem.INIT + ".pickle"), "rb") as _f:
        _INIT_W = np.asarray(pickle.load(_f)["iterates"][-1])
    K_MAX = None  # set below, once P_PACKET is known
RHO = 0.1
ALPHA_EXTRA = 2.0
GN_STEPS, RECOMPUTE = problem.GN_STEPS, problem.RECOMPUTE  # RECOMPUTE = GN_STEPS: the Jacobian frozen at w_n during a step
FRAME_DT = 0.01  # frames every 0.01

BOX = (-9.0, 6.0, -6.0, 6.0)  # only scales the polynomials (CX, S) and bounds the faces of the walls
CX, S = 0.5 * (BOX[0] + BOX[1]), 0.5 * (BOX[1] - BOX[0])
Y_LO, Y_HI = BOX[2], BOX[3]
WX = -CX  # the walls are centered at x' = x - CX = WX
R, YC = problem.R, problem.YC

DEG = int(os.environ.get("MINI_DEG", 1))
NC = DEG + 1
D = NC + 4  # monomial coefficients per variable: degree <= NC + 3 (parameter derivatives of A)
INDICES = [(m, n) for m in range(NC) for n in range(NC) if m + n <= DEG]  # DEG 1: T_0 T_0, T_0 T_1(eta), T_1(xi) T_0
NB = len(INDICES)
N_REAL = 6  # a1, a2, b1, b2, g1, g2
NZ = 3 + NB  # complex: p1, p2, zeta, c
P_PACKET = N_REAL + 2 * NZ
if problem.INIT:
    K_MAX = _INIT_W.size // P_PACKET
N_PARAMS = K_MAX * P_PACKET
RHOS = np.full(K_MAX, RHO)
HANKEL = np.add.outer(np.arange(D), np.arange(D))
CHEB = np.zeros((NC, D))
for _m in range(NC):
    CHEB[_m, :_m + 1] = chebyshev.cheb2poly(np.eye(NC)[_m])
BASIS = np.stack([np.outer(CHEB[m], CHEB[n]) for m, n in INDICES])
_s = np.array([-1.0, 0.0, 1.0])  # V / DELTA = VX(xi) + VY(eta), ascending coefficients
VX = jnp.array(np.polyfit(_s, problem.scaled_potential(CX + S * _s, 0.0), 2)[::-1])
VY = jnp.array(np.polyfit(_s, problem.scaled_potential(CX, S * _s) - problem.scaled_potential(CX, 0.0), 2)[::-1])


def gauss_legendre_panels(breaks, n_nodes, panel):
    # composite Gauss-Legendre rule on [breaks[i], breaks[i+1]], panels of length <= panel with n_nodes nodes each
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    xs, ws = [], []
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        edges = np.linspace(lo, hi, int(np.ceil((hi - lo) / panel - 1e-9)) + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            xs.append((a + b) / 2 + (b - a) / 2 * nodes)
            ws.append((b - a) / 2 * weights)
    return np.concatenate(xs), np.concatenate(ws)


# Gamma: the faces x = WX -+ R (YC <= |y| <= Y_HI) and the two arcs; problem.GEOMETRY "wall": the face x = 0
# (Y_LO <= y <= Y_HI), no arcs
if problem.GEOMETRY == "wall":
    FACES = [(0.0 - CX) / S]
    _faces = [gauss_legendre_panels([Y_LO, Y_HI], 10, 0.25)]
    ARCS = []
else:
    FACES = [(WX - R) / S, (WX + R) / S]
    _faces = [gauss_legendre_panels([lo, hi], 10, 0.25) for lo, hi in ((YC, Y_HI), (Y_LO, -YC))]
    _phi, _w_phi = gauss_legendre_panels([-np.pi / 2, np.pi / 2], 10, 0.25 / R)
    ARCS = [((WX + R * np.sin(_phi)) / S, sign * (YC - R * np.cos(_phi)) / S, np.cos(_phi), sign * np.sin(_phi),
             R * _w_phi) for sign in (1.0, -1.0)]
FACE_ETA, FACE_W = np.concatenate([g for g, _ in _faces]) / S, np.concatenate([w for _, w in _faces])


# ---------------------------------------------------------------- the ansatz

def pack_packet(a, b, g, p, zeta, c):
    # parameter vector of one packet: a, b, g (2,) real (b in shifted coordinates), p (2,) complex, c (NB,)
    z = np.concatenate([np.asarray(p, complex), [zeta], np.asarray(c, complex).ravel()])
    return np.concatenate([a, b, g, z.real, z.imag])


def unpack(w):
    z = w[N_REAL:N_REAL + NZ] + 1j * w[N_REAL + NZ:]
    return w[0:2], w[2:4], w[4:6], z[0:2], z[2], z[3:]


def exponents(w, rho):
    # xi- and eta-coefficients (ascending, (3,)) of the exponent of one packet with the decay rho
    a, b, g, p, zeta, _ = unpack(w)
    al = a ** 2 + rho + 1j * g
    qx = jnp.stack([-al[0] * b[0] ** 2 - p[0] * b[0] + zeta, (2 * al[0] * b[0] + p[0]) * S, -al[0] * S ** 2])
    qy = jnp.stack([-al[1] * b[1] ** 2 - p[1] * b[1] + 0j, (2 * al[1] * b[1] + p[1]) * S, -al[1] * S ** 2])
    return qx, qy


def phi(q, s):
    # exponent with the coefficients q (n, 3) at the points s (m,) -> (n, m)
    return q[:, 0, None] + q[:, 1, None] * s + q[:, 2, None] * s ** 2


def polynomial(w):
    return jnp.tensordot(unpack(w)[5], BASIS, 1)  # (D, D)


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
    n = jnp.arange(1, D).reshape((-1, 1) if axis == -2 else (1, -1))
    pad = [(0, 0)] * T.ndim
    pad[axis] = (0, 1)
    return jnp.pad(n * jax.lax.slice_in_dim(T, 1, D, axis=axis), pad)


def grad_factor(T, q, axis):
    # exp(-phi) d/dx (T exp(phi)) (axis -2) or d/dy (axis -1), q: xi- (eta-) coefficients of phi
    return (der(T, axis) + mul(T, jnp.stack([q[..., 1], 2 * q[..., 2]], axis=-1), axis)) / S


def laplace_factor(T, qx, qy):
    return grad_factor(grad_factor(T, qx, -2), qx, -2) + grad_factor(grad_factor(T, qy, -1), qy, -1)


def operator(T, qx, qy):
    # polynomial factor of A (T exp(phi)), A = DIFFUSION Delta - V / DELTA
    return problem.DIFFUSION * laplace_factor(T, qx, qy) - mul(T, VX, -2) - mul(T, VY, -1)


def values(w, rho):
    U = polynomial(w)
    qx, qy = exponents(w, rho)
    return U, operator(U, qx, qy), qx, qy


def tangents(w, rho):
    # polynomial factors of du/dw and d(A u)/dw of one packet (P_PACKET, D, D)
    U, L, qx, qy = values(w, rho)
    dU = jnp.moveaxis(jacfwd(polynomial)(w), -1, 0)
    dqx, dqy = jacfwd(lambda v: exponents(v, rho)[0])(w).T, jacfwd(lambda v: exponents(v, rho)[1])(w).T
    dU = dU + mul(U, dqx, -2) + mul(U, dqy, -1)
    return U, L, dU, operator(dU, qx, qy), qx, qy


def point_values(T, e, xi, eta):
    # T(xi, eta) exp(phi) at the points (xi, eta): T (n, p, D, D) -> (n, p, m)
    v = jnp.einsum("kpab,am,bm->kpm", T, xi[None, :] ** np.arange(D)[:, None], eta[None, :] ** np.arange(D)[:, None])
    return v * jnp.exp(phi(e[0], xi) + phi(e[1], eta))[:, None, :]


# ---------------------------------------------------------------- moments and inner products

def hankel_r2(A, B, C):
    # H[..., k, l] = int_R xi^(k + l) exp(-A x^2 + B x + C) dx (Re A > 0) in closed form: sqrt(pi / A)
    # exp(C + B^2 / (4 A)) times the moments of the normal distribution with mean B / (2 A), variance 1 / (2 A)
    mean, var = B / (2 * A), 1 / (2 * A)
    E = [jnp.ones_like(mean), mean]
    for n in range(1, 2 * D - 2):
        E.append(mean * E[n] + n * var * E[n - 1])
    M = jnp.stack(E, axis=-1) * (jnp.sqrt(jnp.pi / A) * jnp.exp(C + B ** 2 / (4 * A)))[..., None]
    return (M / S ** np.arange(2 * D - 1))[..., HANKEL]


def hankel_nodes(A, B, C, eta, w):
    # the same over a 1D quadrature rule (nodes eta = y / S, weights w)
    y = eta * S
    E = jnp.exp(-A[..., None] * y ** 2 + B[..., None] * y + C[..., None]) * w
    return (E @ eta[:, None] ** np.arange(2 * D - 1))[..., HANKEL]


def x_form(q):
    return -q[..., 2] / S ** 2, q[..., 1] / S, q[..., 0]


def pair_form(qf, qg):
    # exponent of conj(exp(phi_f)) exp(phi_g) for all pairs (qf (nf, 3), qg (ng, 3))
    (af, bf, cf), (ag, bg, cg) = x_form(qf), x_form(qg)
    return (jnp.conj(af)[:, None] + ag[None, :], jnp.conj(bf)[:, None] + bg[None, :],
            jnp.conj(cf)[:, None] + cg[None, :])


def moments(ef, eg):
    px, py = pair_form(ef[0], eg[0]), pair_form(ef[1], eg[1])
    return {"x": hankel_r2(*px), "y": hankel_r2(*py), "faces": hankel_nodes(*py, FACE_ETA, FACE_W)}


def re_dot(f, g, spec):
    # Re of the contraction spec of conj(f) and g
    return jnp.einsum(spec, f.real, g.real) + jnp.einsum(spec, f.imag, g.imag)


def re_separable(F, G, Hx, Hy):
    # Re sum_abcd conj(F_jpab) Hx_jiac Hy_jibd G_iqcd
    Z = jnp.einsum("jiac,iqcd->jiqad", Hx, G)
    Z = jnp.einsum("jibd,jiqad->jiqab", Hy, Z)
    return re_dot(F, Z, "jpab,jiqab->jpiq")


def volume_inner(F, G, M):
    # Re <sum F_jp exp(phi_j), sum G_iq exp(psi_i)>_R^2 per packet pair: F (Kf, p, D, D), G (Kg, q, D, D)
    return re_separable(F, G, M["x"], M["y"])


def boundary_inner(F, ef, G, eg, M, alpha):
    # Re (<f, g>_Gamma + alpha <d_tan f, d_tan g>_Gamma), Gamma = the walls
    total = 0
    for s in FACES:  # faces x = const: the x-part at the point, the y-part by moments
        powers = s ** np.arange(D)
        f_val = jnp.exp(jnp.sum(ef[0] * s ** np.arange(3), axis=-1))[:, None, None]
        g_val = jnp.exp(jnp.sum(eg[0] * s ** np.arange(3), axis=-1))[:, None, None]
        for Tf, Tg, weight in [(F, G, 1.0), (grad_factor(F, ef[1][:, None], -1), grad_factor(G, eg[1][:, None], -1),
                                             alpha)]:
            f = jnp.einsum("...ab,a->...b", Tf, powers) * f_val
            g = jnp.einsum("...ab,a->...b", Tg, powers) * g_val
            total = total + weight * re_dot(f, jnp.einsum("jibd,iqd->jiqb", M["faces"], g), "jpb,jiqb->jpiq")
    for xi, eta, tx, ty, w in ARCS:
        def on_arc(T, e):
            value = point_values(T, e, xi, eta)
            tangential = (tx * point_values(grad_factor(T, e[0][:, None], -2), e, xi, eta)
                          + ty * point_values(grad_factor(T, e[1][:, None], -1), e, xi, eta))
            return value, tangential
        (f, ft), (g, gt) = on_arc(F, ef), on_arc(G, eg)
        total = total + re_dot(f, g * w, "jpm,iqm->jpiq") + alpha * re_dot(ft, gt * w, "jpm,iqm->jpiq")
    return total


# ---------------------------------------------------------------- scheme

def make_step(theta=0.5, alpha=1.0, lam=1.0, gauss_steps=GN_STEPS, recompute=RECOMPUTE):
    eye = jnp.eye(N_PARAMS)

    def system(wj, w, w0, active, tau, gram=True):
        # the Jacobian at wj and the residual at w: Re(J^H J) (if gram) and Re(J^H r)
        m = active[:, None, None]
        _, _, dU, dL, qx, qy = vmap(tangents)(wj.reshape(K_MAX, P_PACKET), RHOS)
        U, L, qxw, qyw = vmap(values)(w.reshape(K_MAX, P_PACKET), RHOS)
        U0, L0, qx0, qy0 = vmap(values)(w0.reshape(K_MAX, P_PACKET), RHOS)
        U, L, U0, L0, dU, dL = U * m, L * m, U0 * m, L0 * m, dU * m[..., None], dL * m[..., None]
        ef, eg = (qx, qy), (jnp.concatenate([qxw, qx0]), jnp.concatenate([qyw, qy0]))
        M = moments(ef, eg)
        J = dU / tau - 1j * theta * dL
        R_vol = jnp.concatenate([U / tau - 1j * theta * L, -U0 / tau - 1j * (1 - theta) * L0])[:, None]
        Jb = dU / tau
        Rb = jnp.concatenate([U / tau, -lam * U0 / tau])[:, None]
        rhs = (volume_inner(J, R_vol, M) + boundary_inner(Jb, ef, Rb, eg, M, alpha)).sum(axis=(2, 3)).ravel()
        if not gram:
            return rhs
        M_j = moments(ef, ef)
        G = volume_inner(J, J, M_j) + boundary_inner(Jb, ef, Jb, ef, M_j, alpha)
        return G.reshape(N_PARAMS, N_PARAMS), rhs

    @jit
    def step(w0, active, tau, reg_eps, w_init):
        # one time step from w0, Gauss-Newton started at w_init; returns w_{n+1} and |last update| / |first update|
        reg = reg_eps ** 2 / tau ** 2
        w = w_init
        for k in range(gauss_steps):
            if k % recompute == 0:
                wj = w
                G, rhs = system(wj, w, w0, active, tau)
                factor = jax.scipy.linalg.cho_factor(G + 1.5 * reg * eye)
            else:
                rhs = system(wj, w, w0, active, tau, gram=False)
            rhs = rhs + 0.5 * reg * (w - w0)
            du = jax.scipy.linalg.cho_solve(factor, -rhs)
            w = w + du
            first = jnp.linalg.norm(du) if k == 0 else first
        return w, jnp.linalg.norm(du) / first

    return step


# ---------------------------------------------------------------- evaluation and initial value

@jit
def _u(w, active, x):
    U, L, qx, qy = vmap(values)(w.reshape(K_MAX, P_PACKET), RHOS)
    return point_values(U[:, None] * active[:, None, None, None], (qx, qy), (x[0] - CX) / S, x[1] / S).sum(axis=(0, 1))


def evaluate(frame, x, chunk=16384):
    # u of a frame (parameters and active mask) at the physical points x (2, M), in chunks of fixed size
    frame = np.asarray(frame)
    w, active = jnp.array(frame[:N_PARAMS]), jnp.array(frame[N_PARAMS:])
    x = np.asarray(x)
    n = x.shape[1]
    padded = np.pad(x, ((0, 0), (0, -n % chunk)))
    return np.asarray(jnp.concatenate([_u(w, active, jnp.array(padded[:, i:i + chunk]))
                                       for i in range(0, padded.shape[1], chunk)])[:n])


def extra_packets():
    # centers and wave vectors (x, y, kx, ky) of the 99 packets of amplitude 0 (problem.LAYOUT), k = 4 / DELTA
    if problem.LAYOUT == "slit":
        return slit_packets()
    # grid: 3 in the opening
    # (x = 0, y = 0, +-0.6), transmitted (+x); 20 behind the slit (x = 0.75 ... 2.25, y = -1.5 ... 1.5), transmitted;
    # 20 in front (x = -2.5 ... -1, y = -2 ... 2), incoming; the same 20 reflected (-x); 16 behind (x = 1, 2;
    # y = +-0.5, +-1.5), diffracted at +-30 degrees; 16 in front (x = -2, -1; y = +-1, +-2), reflected at +-30 degrees;
    # 4 next to the caps (x = +-0.6, y = +-0.9), transmitted
    k = 4 / problem.DELTA
    c, s = k * np.cos(np.pi / 6), k * np.sin(np.pi / 6)
    front = [(x, y) for x in (-2.5, -2.0, -1.5, -1.0) for y in (-2.0, -1.0, 0.0, 1.0, 2.0)]
    return ([(0.0, y, k, 0.0) for y in (0.0, -0.6, 0.6)]
            + [(x, y, k, 0.0) for x in (0.75, 1.25, 1.75, 2.25) for y in (-1.5, -0.75, 0.0, 0.75, 1.5)]
            + [(x, y, k, 0.0) for x, y in front] + [(x, y, -k, 0.0) for x, y in front]
            + [(x, y, c, sy * s) for x in (1.0, 2.0) for y in (-1.5, -0.5, 0.5, 1.5) for sy in (1, -1)]
            + [(x, y, -c, sy * s) for x in (-2.0, -1.0) for y in (-2.0, -1.0, 1.0, 2.0) for sy in (1, -1)]
            + [(x, y, k, 0.0) for x in (-0.6, 0.6) for y in (-0.9, 0.9)])


def slit_packets():
    # the 99 packets concentrated at the opening and the walls (k = 4 / DELTA, d30 = the wave vector at 30 degrees):
    # 9 in the opening (x = 0, y = -0.8 ... 0.8), transmitted; 10 just behind it (x = 0.6, 0.9; y = -0.8 ... 0.8),
    # transmitted, and 8 at x = 0.75 (y = +-0.2, +-0.6) diffracted at +-30 degrees; 10 just in front of the opening
    # (x = -0.65, -0.9; y = -0.8 ... 0.8), incoming; in front of the wall faces (x = -0.65, -0.9; |y| = 1.1, 1.4, 1.8,
    # 2.2) 16 incoming and 16 reflected; 14 around the caps (distance 0.65 from their centers, angles 180 ... 360
    # degrees towards the opening), transmitted; 8 behind (x = 1.2, y = +-0.3, +-1) diffracted at +-30 degrees and 8
    # in front (x = -1, |y| = 1.2, 2) reflected at +-30 degrees
    k = 4 / problem.DELTA
    c, s = k * np.cos(np.pi / 6), k * np.sin(np.pi / 6)
    ys = np.linspace(-0.8, 0.8, 5)
    faces = [(x, sy * y) for x in (-0.65, -0.9) for y in (1.1, 1.4, 1.8, 2.2) for sy in (1, -1)]
    caps = [(0.65 * np.cos(a), sy * (YC + 0.65 * np.sin(a))) for a in np.radians([180, 210, 240, 270, 300, 330, 360])
            for sy in (1, -1)]
    return ([(0.0, y, k, 0.0) for y in np.linspace(-0.8, 0.8, 9)]
            + [(x, y, k, 0.0) for x in (0.6, 0.9) for y in ys]
            + [(0.75, y, c, sy * s) for y in (-0.6, -0.2, 0.2, 0.6) for sy in (1, -1)]
            + [(x, y, k, 0.0) for x in (-0.65, -0.9) for y in ys]
            + [(x, y, k, 0.0) for x, y in faces] + [(x, y, -k, 0.0) for x, y in faces]
            + [(x, y, k, 0.0) for x, y in caps]
            + [(1.2, y, c, sy * s) for y in (-1.0, -0.3, 0.3, 1.0) for sy in (1, -1)]
            + [(-1.0, sy0 * y, -c, sy * s) for y in (1.2, 2.0) for sy0 in (1, -1) for sy in (1, -1)])


def initial_value():
    # packet 0 = u_0 = exp(LOG_AMP - alpha_x (x - q_x)^2 - alpha_y (y - q_y)^2), the others amplitude 0; T0 > 0:
    # packet 0 = exact_free(T0) (coherent state at q = Q0_x cos(OMEGA T0) with momentum p, the free Gaussian in y with
    # the complex width 1 / (2 s2))
    if problem.INIT:
        return _INIT_W.ravel(), np.ones(K_MAX)
    W = np.zeros((K_MAX, P_PACKET))
    if problem.T0 == 0:
        alpha = np.array([1 / (2 * problem.SIGMA_X ** 2), 1 / (2 * problem.SIGMA_Y ** 2)])
        log_amp = -0.5 * np.log(np.pi * problem.SIGMA_X * problem.SIGMA_Y)
        q = problem.Q0
        W[0] = pack_packet(np.sqrt(alpha - RHOS[0]), [q[0] - CX, q[1]], [0.0, 0.0], [0j, 0j], log_amp, np.eye(NB)[0])
    else:
        t, d, sy = problem.T0, problem.DELTA, problem.SIGMA_Y
        q, p = problem.Q0[0] * np.cos(problem.OMEGA * t), -problem.Q0[0] * problem.OMEGA * np.sin(problem.OMEGA * t)
        s2 = sy ** 2 * (1 + 1j * d * t / sy ** 2)
        alpha = np.array([1 / (2 * d), 1 / (2 * s2)])
        zeta = (np.log((np.pi * d) ** -0.25 * (np.pi * sy ** 2) ** -0.25 * np.sqrt(sy ** 2 / s2))
                + 1j * p * q / (2 * d) - 0.5j * problem.OMEGA * t)
        W[0] = pack_packet(np.sqrt(alpha.real - RHOS[0]), [q - CX, problem.Q0[1]], alpha.imag, [1j * p / d, 0j], zeta,
                           np.eye(NB)[0])
    extra = extra_packets()
    assert len(extra) == K_MAX - 1
    for j, (x, y, kx, ky) in enumerate(extra, start=1):
        W[j] = pack_packet([np.sqrt(ALPHA_EXTRA - RHOS[j])] * 2, [x - CX, y], [0.0, 0.0], [1j * kx, 1j * ky], 0,
                           np.zeros(NB))
    active = np.ones(K_MAX)
    if problem.INIT:  # the packets of the fit (its last iterate) instead
        return _INIT_W.ravel(), active
    return W.ravel(), active


# ---------------------------------------------------------------- run

def run(eps, N, T=problem.T_END):
    # N steps from T0 to T; frames (parameters and active mask) every FRAME_DT (NaN after a divergence)
    FRAMES = int(round((T - problem.T0) / FRAME_DT))
    assert N % FRAMES == 0
    w, active = initial_value()
    step = make_step()
    tau = (T - problem.T0) / N
    frames, ratios = [np.concatenate([w, active])], []
    start = time.time()
    for n in range(N):
        w_new, ratio = step(jnp.array(w), jnp.array(active), tau, eps, jnp.array(w))
        w = np.asarray(w_new)
        ratios.append(float(ratio))
        if not np.all(np.isfinite(w)):
            print(f"diverged at step {n + 1} (t = {problem.T0 + (n + 1) * tau:.3f})", flush=True)
            frames += [np.full(N_PARAMS + K_MAX, np.nan)] * (FRAMES + 1 - len(frames))
            break
        if (n + 1) % (N // FRAMES) == 0:
            frames.append(np.concatenate([w, active]))
        if (n + 1) % (N // 10) == 0:
            print(f"step {n + 1}, t = {problem.T0 + (n + 1) * tau:.2f}, GN ratio {ratio:.1e}", flush=True)
    return frames, ratios, time.time() - start
