import os
import sys

# Fast Gauss-Newton step for the slit grid study of qr_integrator (same scheme, same quadrature, same Gamma rows):
#     min_du || J du + r ||^2 + c || du + (w - w_n) / 3 ||^2,    c = 3/2 eps^2 / tau^2
# Differences to qr_integrator/qr_scheme.py (only in how the same least-squares problem is solved):
# 1. volume Jacobian analytically: the polynomial factor is P = c0 + c1 eta + c2 xi, and the 18 real parameters of a
#    packet are real or imaginary multiples of 10 complex directions (alpha1, alpha2, b1, b2, p1, p2, zeta, c0, c1, c2):
#    d/dtheta (P e^phi) = Q e^phi with Q = P dphi/dtheta (or the basis function), Delta(Q e^phi) = (Q_xx + Q_yy +
#    2 (Q_x f_x + Q_y f_y) + Q (f_x^2 + f_y^2 - 2 alpha1 - 2 alpha2)) e^phi, f = grad phi -> only u and Delta u of the
#    10 directions per packet and node (jacfwd: 18 tangents of u, Delta u, u_x, u_y), the rows
#    J_d = E (Q_d (1/tau - i theta L0) - i theta (Q_xx + Q_yy + 2 grad Q . f)) written directly (one output array)
# 2. normal equations from the complex Gram matrix H = Jd^H Jd of the directions (920 columns, m rows; formed from
#    real products: Re H = A^T A + B^T B, Im H = X - X^T, X = A^T B, Jd = A + i B) instead of
#    QR of the real rows (1656 columns, 2 m rows): G = Re(C^H H C), C (920 x 1656) the block-diagonal map from
#    directions to real parameters; Gamma rows (few) as before, as real rows; the Gram products in numpy (Accelerate)
# 3. (G + c I) du = rhs solved by Cholesky after Jacobi scaling (diag -> 1), then FAST_REFINE (default 1) steps of
#    corrected semi-normal equations: the least-squares residual from the rows themselves (J du and J^H s, not via
#    the rounded Gram matrix), the correction by the same Cholesky factor -> QR-level accuracy (normal equations
#    alone: errors ~ cond^2 u per step, which the late-time dynamics at small eps amplify by ~1e4); the rows of the
#    first pass are kept for this if they need less than FAST_STORE_GB (default 3), else recomputed
# FAST_SOLVER=qr: the TSQR of qr_scheme instead (reference)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "qr_integrator"))
import numpy as np  # noqa: E402
import scipy.linalg as sl  # noqa: E402

import qr_scheme as Q  # noqa: E402

G, M, jnp, jax = Q.G, Q.M, Q.jnp, Q.jax
K, NF, S = M.K_MAX, Q.NF, M.S
ND = 10  # complex directions per packet
assert M.NB == 3 and M.INDICES == [(0, 0), (0, 1), (1, 0)] and M.P_PACKET == 18 and M.FREE.all()
CHUNK = int(os.environ.get("FAST_CHUNK", 4096))
FAST_SOLVER = os.environ.get("FAST_SOLVER", "chol")
FAST_REFINE = int(os.environ.get("FAST_REFINE", 1))
FAST_STORE_GB = float(os.environ.get("FAST_STORE_GB", 3.0))
FAST_TAG = "_fast" + ("" if FAST_SOLVER == "chol" else f"_{FAST_SOLVER}") + ("" if FAST_REFINE == 1 else f"_ref{FAST_REFINE}")


def _dirs(W, rhos, xp, y):
    # u, Delta u of all packets (m, K) and of their 10 directions (m, K, 10) at the points (xp shifted x, y)
    a, b, g = W[:, 0:2], W[:, 2:4], W[:, 4:6]
    z = W[:, 6:6 + M.NZ] + 1j * W[:, 6 + M.NZ:]
    p, zeta, c = z[:, 0:2], z[:, 2], z[:, 3:]
    al = a ** 2 + rhos[:, None] + 1j * g
    X, Y = xp[:, None] - b[None, :, 0], y[:, None] - b[None, :, 1]
    a0, a1 = al[None, :, 0], al[None, :, 1]
    fx, fy = -2 * a0 * X + p[None, :, 0], -2 * a1 * Y + p[None, :, 1]
    E = jnp.exp(-a0 * X ** 2 + p[None, :, 0] * X + zeta[None, :] - a1 * Y ** 2 + p[None, :, 1] * Y)
    xi, eta = (xp / S)[:, None], (y / S)[:, None]
    P = c[None, :, 0] + c[None, :, 1] * eta + c[None, :, 2] * xi
    Px, Py = (c[:, 2] / S)[None, :], (c[:, 1] / S)[None, :]
    L0 = fx ** 2 + fy ** 2 - 2 * a0 - 2 * a1
    zero = jnp.zeros_like(X)
    one = jnp.ones_like(X)

    def lap(Qv, Qx, Qy, Qxx, Qyy):
        return Qxx + Qyy + 2 * (Qx * fx + Qy * fy) + Qv * L0

    dirs = [  # (Q, Q_x, Q_y, Q_xx, Q_yy)
        (-X ** 2 * P, -2 * X * P - X ** 2 * Px, -X ** 2 * Py, -2 * P - 4 * X * Px, zero),  # alpha1
        (-Y ** 2 * P, -Y ** 2 * Px, -2 * Y * P - Y ** 2 * Py, zero, -2 * P - 4 * Y * Py),  # alpha2
        (-fx * P, 2 * a0 * P - fx * Px, -fx * Py, 4 * a0 * Px + zero, zero),  # b1
        (-fy * P, -fy * Px, 2 * a1 * P - fy * Py, zero, 4 * a1 * Py + zero),  # b2
        (X * P, P + X * Px, X * Py, 2 * Px + zero, zero),  # p1
        (Y * P, Y * Px, P + Y * Py, zero, 2 * Py + zero),  # p2
        (P, Px + zero, Py + zero, zero, zero),  # zeta
        (one, zero, zero, zero, zero),  # c0 (1)
        (eta + zero, zero, one / S, zero, zero),  # c1 (eta)
        (xi + zero, one / S, zero, zero, zero),  # c2 (xi)
    ]
    du = jnp.stack([d[0] for d in dirs], -1) * E[..., None]
    dlap = jnp.stack([lap(*d) for d in dirs], -1) * E[..., None]
    u = P * E
    Lu = lap(P, Px + zero, Py + zero, zero, zero) * E
    return u, Lu, du, dlap


def _jacobian_rows(W, rhos, xp, y, tau, theta, act, s):
    # sqrt(weight) * active * d/dir of (u - u0)/tau - i theta Delta u for the 10 directions of all packets, written
    # directly (one output array): J_d = s E (Q_d (1/tau - i theta L0) - i theta (Q_d,xx + Q_d,yy + 2 grad Q_d . f)),
    # plus u, Delta u of all packets
    a, b, g = W[:, 0:2], W[:, 2:4], W[:, 4:6]
    z = W[:, 6:6 + M.NZ] + 1j * W[:, 6 + M.NZ:]
    p, zeta, c = z[:, 0:2], z[:, 2], z[:, 3:]
    al = a ** 2 + rhos[:, None] + 1j * g
    X, Y = xp[:, None] - b[None, :, 0], y[:, None] - b[None, :, 1]
    a0, a1 = al[None, :, 0], al[None, :, 1]
    fx, fy = -2 * a0 * X + p[None, :, 0], -2 * a1 * Y + p[None, :, 1]
    E = jnp.exp(-a0 * X ** 2 + p[None, :, 0] * X + zeta[None, :] - a1 * Y ** 2 + p[None, :, 1] * Y)
    xi, eta = (xp / S)[:, None], (y / S)[:, None]
    P = c[None, :, 0] + c[None, :, 1] * eta + c[None, :, 2] * xi
    Px, Py = (c[:, 2] / S)[None, :], (c[:, 1] / S)[None, :]
    L0 = fx ** 2 + fy ** 2 - 2 * a0 - 2 * a1
    it = 1j * theta
    Es = E * (act * s[:, None])
    A0 = 1 / tau - it * L0

    def J(Qv, Qx, Qy, Qxx, Qyy):
        return Es * (Qv * A0 - it * (Qxx + Qyy + 2 * (Qx * fx + Qy * fy)))

    X2, Y2 = X ** 2, Y ** 2
    out = [  # (Q, Q_x, Q_y, Q_xx, Q_yy) of the directions as in _dirs
        J(-X2 * P, -2 * X * P - X2 * Px, -X2 * Py, -2 * P - 4 * X * Px, 0.0),  # alpha1
        J(-Y2 * P, -Y2 * Px, -2 * Y * P - Y2 * Py, 0.0, -2 * P - 4 * Y * Py),  # alpha2
        J(-fx * P, 2 * a0 * P - fx * Px, -fx * Py, 4 * a0 * Px, 0.0),  # b1
        J(-fy * P, -fy * Px, 2 * a1 * P - fy * Py, 0.0, 4 * a1 * Py),  # b2
        J(X * P, P + X * Px, X * Py, 2 * Px, 0.0),  # p1
        J(Y * P, Y * Px, P + Y * Py, 0.0, 2 * Py),  # p2
        J(P, Px, Py, 0.0, 0.0),  # zeta
        Es * A0,  # c0: Q = 1
        Es * (eta * A0 - it * 2 * fy / S),  # c1: Q = eta
        Es * (xi * A0 - it * 2 * fx / S),  # c2: Q = xi
    ]
    u = P * E
    Lu = (2 * (Px * fx + Py * fy) + P * L0) * E
    return jnp.stack(out, -1).reshape(xp.shape[0], K * ND), u, Lu


@jax.jit
def volume_dirs(w, w0, active, tau, nodes, weights, theta=0.5):
    # sqrt(weight) * (Jd (m, K*10) as real and imaginary part, r (m,)) at the volume nodes: Jd = d/dir of
    # (u - u0)/tau - i theta Delta u
    rhos = jnp.array(M.RHOS)
    s = jnp.sqrt(weights)
    act = active[None, :]
    Jm, u, Lu = _jacobian_rows(w.reshape(K, M.P_PACKET), rhos, nodes[0], nodes[1], tau, theta, act, s)
    u0, Lu0, _, _ = _dirs(w0.reshape(K, M.P_PACKET), rhos, nodes[0], nodes[1])  # (directions unused: compiled away)
    r = ((u - u0) * act).sum(1) / tau - 1j * (theta * (Lu * act).sum(1) + (1 - theta) * (Lu0 * act).sum(1))
    return Jm.real, Jm.imag, r * s  # separate (contiguous) real and imaginary part for the real products


def direction_blocks(w, active):
    # the blocks (K, 10, 18) of direction_map
    W = np.asarray(w).reshape(K, M.P_PACKET)
    C = np.zeros((K, ND, M.P_PACKET), complex)
    C[:, 0, 0], C[:, 1, 1] = 2 * W[:, 0], 2 * W[:, 1]
    C[:, 2, 2] = C[:, 3, 3] = 1
    C[:, 0, 4] = C[:, 1, 5] = 1j
    for d, (re, im) in enumerate(zip(range(6, 12), range(12, 18))):
        C[:, 4 + d, re], C[:, 4 + d, im] = 1, 1j
    return C * np.asarray(active, float)[:, None, None]


def direction_map(w, active):
    # C (K*10, NF) complex: real parameter columns = directions times 2a (a), 1 (b), i (g), 1 / i (Re / Im of p,
    # zeta, c); zero for inactive packets
    W = np.asarray(w).reshape(K, M.P_PACKET)
    C = np.zeros((K, ND, M.P_PACKET), complex)
    C[:, 0, 0], C[:, 1, 1] = 2 * W[:, 0], 2 * W[:, 1]
    C[:, 2, 2] = C[:, 3, 3] = 1
    C[:, 0, 4] = C[:, 1, 5] = 1j
    for d, (re, im) in enumerate(zip(range(6, 12), range(12, 18))):  # p1, p2, zeta, c0, c1, c2
        C[:, 4 + d, re], C[:, 4 + d, im] = 1, 1j
    C *= np.asarray(active, float)[:, None, None]
    out = np.zeros((K * ND, NF), complex)
    for j in range(K):
        out[j * ND:(j + 1) * ND, j * M.P_PACKET:(j + 1) * M.P_PACKET] = C[j]
    return out


def chunks(nodes, weights, size=None):
    # chunks of size nodes, the rest in chunks of size / 4 (padded with zero weights: two compiled shapes, little
    # padding)
    size = size or CHUNK
    small = max(size // 4, 1)
    m = nodes.shape[1]
    n_big = m // size
    n = n_big * size + -(-(m - n_big * size) // small) * small
    nodes = np.pad(nodes, ((0, 0), (0, n - m)), constant_values=1e3)
    weights = np.pad(weights, (0, n - m))
    i = 0
    while i < n:
        step = size if i + size <= n_big * size else small
        yield jnp.array(nodes[:, i:i + step]), jnp.array(weights[i:i + step])
        i += step


def normal_equations(w, w0, active, tau, nodes, weights):
    # (G, g): G = Re(J^H J) over volume + Gamma, g = -Re(J^H r)
    wj, w0j, aj = jnp.array(w), jnp.array(w0), jnp.array(active)
    n = K * ND
    ReH, X = np.zeros((n, n)), np.zeros((n, n))
    h = np.zeros(n, complex)
    keep = nodes.shape[1] * n * 16 < FAST_STORE_GB * 1e9
    kept = []

    def add(pending):
        # H = Jd^H Jd = A^T A + B^T B + i (A^T B - B^T A), Jd = A + i B: Re H from the stacked rows [A; B] (one
        # product), Im H = X - X^T with X = A^T B (real products: Accelerate's complex products are slower)
        A, B, r = (np.asarray(v) for v in pending)
        if keep:
            kept.append((A, B, r))
        ReH[...] += A.T @ A  # symmetric products (numpy detects X.T @ X)
        ReH[...] += B.T @ B
        X[...] += A.T @ B
        h[...] += jh_times(A, B, r)

    pending = None
    for nd, wt in chunks(nodes, weights):
        nxt = volume_dirs(wj, w0j, aj, tau, nd, wt)
        if pending is not None:
            add(pending)
        pending = nxt
    add(pending)
    H = ReH + 1j * (X - X.T)
    C = direction_map(w, active)
    Cb = direction_blocks(w, active)  # C is block diagonal: G = Re(C^H H C) block by block
    T = H.reshape(K, ND, K, ND).transpose(2, 0, 1, 3) @ Cb[:, None]  # (l, j, d, b): H_jl C_l (batched products)
    T = T.transpose(1, 2, 0, 3).reshape(K, ND, NF)
    Gm = (np.conj(Cb).transpose(0, 2, 1) @ T).real.reshape(NF, NF)  # (j, a, l b): C_j^H H_jl C_l
    g = -(C.conj().T @ h).real
    if Q.QR_GAMMA == "value":
        B, rg = Q.gamma_rows(wj, w0j, aj, 1.0, lam=0.0)
    else:
        B, rg = Q.gamma_rows(wj, w0j, aj, tau)
    B, rg = np.asarray(B), np.asarray(rg)
    return Gm + B.T @ B, g - B.T @ rg, (C, (B, rg), kept if keep else None)


def j_times(A, B, y):
    # J y, J = A + i B, y complex: real products only
    Y = np.stack([y.real, y.imag], 1)
    AY, BY = A @ Y, B @ Y
    return (AY[:, 0] - BY[:, 1]) + 1j * (AY[:, 1] + BY[:, 0])


def jh_times(A, B, r):
    # J^H r = (A^T - i B^T) r, r complex: real products only
    R = np.stack([r.real, r.imag], 1)
    AR, BR = A.T @ R, B.T @ R
    return (AR[:, 0] + BR[:, 1]) + 1j * (AR[:, 1] - BR[:, 0])


def ls_gradient(w, w0, active, tau, nodes, weights, x, rows):
    # Re J^H (-r - J x) over volume + Gamma, from the rows (kept or recomputed), not from the Gram matrix
    C, (Bg, rg), kept = rows
    y = C @ x
    acc = np.zeros(K * ND, complex)
    if kept is None:
        wj, w0j, aj = jnp.array(w), jnp.array(w0), jnp.array(active)
        kept = (volume_dirs(wj, w0j, aj, tau, nd, wt) for nd, wt in chunks(nodes, weights))
    for A, B, r in kept:
        A, B, r = np.asarray(A), np.asarray(B), np.asarray(r)
        acc += jh_times(A, B, -r - j_times(A, B, y))
    return (C.conj().T @ acc).real + Bg.T @ (-rg - Bg @ x)


def factor(Gm, c):
    A = Gm + c * np.eye(NF)
    s = 1 / np.sqrt(np.diag(A))
    return sl.cho_factor(A * s[:, None] * s[None, :], lower=True, check_finite=False), s


def solve_with(fac, b):
    L, s = fac
    return s * sl.cho_solve(L, s * b, check_finite=False)


def gauss_newton_update(w, w0, active, tau, eps, info=None):
    if FAST_SOLVER == "qr":
        return Q.gauss_newton_update(w, w0, active, tau, eps, info)
    c = 1.5 * eps ** 2 / tau ** 2
    d = (np.asarray(w) - np.asarray(w0))[M.FREE_IDX] / 3
    try:
        nodes, weights, n_cells = Q.build_nodes(Q.packet_data(w, active), Q.packet_data(w0, active))
    except (Q.QuadratureOverflow, ValueError) as err:
        print(f"  [fast] {err}: update discarded", flush=True)
        if info is not None:
            info.update(nodes=-1, cells=-1)
        return np.full(M.N_PARAMS, np.nan)
    Gm, g, rows = normal_equations(w, w0, active, float(tau), nodes, weights)
    try:
        fac = factor(Gm, c)
        du = solve_with(fac, g - c * d)
        for _ in range(FAST_REFINE):  # corrected semi-normal equations
            res = ls_gradient(w, w0, active, float(tau), nodes, weights, du, rows) - c * (d + du)
            du = du + solve_with(fac, res)
    except (np.linalg.LinAlgError, ValueError):
        du = np.full(NF, np.nan)
    if info is not None:
        info.update(nodes=nodes.shape[1], cells=n_cells)
    out = np.zeros(M.N_PARAMS)
    out[M.FREE_IDX] = du
    return out


def make_step(with_rejected=True, gauss_steps=None):
    # drop-in for M.make_step (as qr_scheme.make_step)
    gauss_steps = gauss_steps or G.GN
    info = {}

    def step(w0, active, tau, eps, w_init):
        w0, active = np.asarray(w0), np.asarray(active)
        w = np.asarray(w_init).copy()
        rejected, first, du = 0, None, None
        for k in range(gauss_steps):
            du = gauss_newton_update(w, w0, active, float(tau), float(eps), info)
            if not np.all(np.isfinite(w + du)):
                rejected += 1
                du = np.zeros_like(du)
            w = w + du
            first = np.linalg.norm(du) if k == 0 else first
        ratio = np.linalg.norm(du) / first if first else np.nan
        return (w, ratio, rejected) if with_rejected else (w, ratio)

    step.info = info
    return step, None
