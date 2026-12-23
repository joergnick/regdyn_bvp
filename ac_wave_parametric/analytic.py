import jax
from jax import numpy as jnp
import numpy as np
from functools import partial
from jax.scipy.special import erfc

# Closed form normal equations for the packets  P(s, t) exp(-(s^2 + t^2) / 2), s = l_1 (x - x_k), t = l_2 (y - y_k)
# (architectures.Packets, "poly", axis) on the corner of 270 degrees  Omega = R^2 \ {x > 0, y < 0} (without outer arc),
# Gamma = {x > 0, y = 0} + {x = 0, y < 0}, for the linear part of the midpoint rule with c = 1:
#     rows  p / tau + div v / 2,  v / tau + grad p / 2  in Omega;  p / tau, d_tan p / tau  on Gamma.
# Every row of a tangent function is (polynomial of degree <= 5) x (its Gaussian), and int_Omega = int_{R^2} - int_{x > 0} int_{y < 0},
# so all entries are products of the 1D moments  int s_k^a s_l^b exp(-(s_k^2 + s_l^2) / 2)  over R or a half-line (erfc).
D = 6  # coefficients of 1, s, ..., s^5 in each direction (d / d l has degree 4, its gradient degree 5)
BASIS = np.array([(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)])


def raise_(T, axis):  # multiplication by s (or t); the highest coefficient is zero by construction
    T = jnp.moveaxis(T, axis, -1)
    return jnp.moveaxis(jnp.concatenate([jnp.zeros_like(T[..., :1]), T[..., :-1]], axis=-1), -1, axis)


def lower(T, axis):  # derivative of the polynomial
    T = jnp.moveaxis(T, axis, -1) * jnp.arange(D)
    return jnp.moveaxis(jnp.concatenate([T[..., 1:], jnp.zeros_like(T[..., :1])], axis=-1), -1, axis)


def split(params):
    q = params.reshape(-1, 22)
    return q[:, :2], jnp.exp(q[:, 2:4]), q[:, 4:].reshape(-1, 3, 6)


def solution(params):
    # polynomials (K, 3, D, D) of (p, v_1, v_2)
    C = split(params)[2]
    return jnp.zeros(C.shape[:2] + (D, D)).at[:, :, BASIS[:, 0], BASIS[:, 1]].set(C)


def gradient(T, L):
    # d_x, d_y of T(s, t) exp(-(s^2 + t^2) / 2) as polynomials; T (K, ..., D, D)
    l1, l2 = (L[:, i].reshape((-1,) + (1,) * (T.ndim - 1)) for i in (0, 1))
    return l1 * (lower(T, -2) - raise_(T, -2)), l2 * (lower(T, -1) - raise_(T, -1))


def tangents(params):
    # derivatives with respect to the 22 parameters of each packet, (K, 22, 3, D, D)
    _, L, _ = split(params)
    U = solution(params)
    gx, gy = gradient(U, L)
    # d / d log l_1 = s d_s, d / d log l_2 = t d_t
    r1, r2 = raise_(lower(U, -2) - raise_(U, -2), -2), raise_(lower(U, -1) - raise_(U, -1), -1)
    unit = np.zeros((18, 3, D, D))
    for o in range(3):
        for j, (a, b) in enumerate(BASIS):
            unit[6 * o + j, o, a, b] = 1.0
    return jnp.concatenate([jnp.stack([-gx, -gy, r1, r2], axis=1), jnp.broadcast_to(unit, (U.shape[0],) + unit.shape)], axis=1)


def interior_rows(T, L, tau, sign=1.0):
    # (K, ..., 3, D, D) -> rows of sign * Phi / tau + A Phi / 2
    gx, gy = gradient(T, L)
    p, v1, v2 = 0, 1, 2
    return jnp.stack([sign * T[..., p, :, :] / tau + (gx[..., v1, :, :] + gy[..., v2, :, :]) / 2,
                      sign * T[..., v1, :, :] / tau + gx[..., p, :, :] / 2, sign * T[..., v2, :, :] / tau + gy[..., p, :, :] / 2], axis=-3)


def moments(x, l, y, k, side):
    # int s^a s'^b exp(-(s^2 + s'^2) / 2), s = l (z - x), s' = k (z - y), over R (side 0), z > 0 (1), z < 0 (-1); (K, K', D, D)
    x, l, y, k = x[:, None], l[:, None], y[None], k[None]
    A = l ** 2 + k ** 2
    m, h = (l ** 2 * x + k ** 2 * y) / A, 1 / jnp.sqrt(A)  # exponent -(z - m)^2 / (2 h^2) - E
    E = l ** 2 * k ** 2 / A * (x - y) ** 2 / 2
    f = jnp.exp(-E) * h
    # M_n = int w^n exp(-w^2 / 2) dw, w = (z - m) / h
    if side == 0:
        M = [jnp.sqrt(2 * jnp.pi) * jnp.ones_like(m), jnp.zeros_like(m)]
        for n in range(1, 2 * D - 2):
            M.append(n * M[n - 1])
    else:
        w0 = -m / h
        e = jnp.exp(-w0 ** 2 / 2)
        M = [jnp.sqrt(jnp.pi / 2) * erfc(side * w0 / jnp.sqrt(2.0)), side * e]
        power = w0
        for n in range(1, 2 * D - 2):
            M.append(n * M[n - 1] + side * power * e)
            power = power * w0
    M = f[..., None] * jnp.stack(M, axis=-1)
    # s = a0 + a1 w, s' = b0 + b1 w: multiply step by step, W[a][b] = moments of s^a s'^b w^n
    a0, a1, b0, b1 = (q[..., None] for q in (l * (m - x), l * h, k * (m - y), k * h))
    rows, S = [], M
    for a in range(D):
        cols, Q = [], S
        for b in range(D):
            cols.append(Q[..., 0])
            if b < D - 1:
                Q = b0 * Q[..., :-1] + b1 * Q[..., 1:]
        rows.append(jnp.stack(cols, axis=-1))
        S = a0 * S[..., :-1] + a1 * S[..., 1:]
    return jnp.stack(rows, axis=-2)


def pair(T, S, Mx, My):
    # sum_rows int T_i S_j: T (K, i, r, D, D), S (K', j, r, D, D), Mx, My (K, K', D, D) -> (K, K', i, j)
    K, n, r = T.shape[:3]
    K2, n2 = S.shape[:2]

    def block(t, Mxk, Myk):  # one packet k against all: t (i, r, D, D)
        a = jnp.einsum("irab,lac->lircb", t, Mxk)  # (K', i, r, D, D)
        a = jnp.einsum("lircb,lbd->lircd", a, Myk)
        return a.reshape(K2, n, -1) @ jnp.swapaxes(S.reshape(K2, n2, -1), 1, 2)
    return jax.lax.map(lambda q: block(*q), (T, Mx, My), batch_size=8)


def trace(T, l, x):
    # polynomials (K, ..., D, D) at t = -l x (y = 0): contraction of the last axis, with the Gaussian factor
    t = -l * x
    v = jnp.exp(-t ** 2 / 2)[:, None] * t[:, None] ** jnp.arange(D)
    return jnp.einsum("k...ab,kb->k...a", T, v)


def boundary_rows(T, c, L, tau, alpha):
    # p and d_tan p on both walls: two arrays (K, ..., rows, D)
    p = T[..., 0, :, :]
    gx, gy = gradient(p, L)
    wall1 = [trace(p, L[:, 1], c[:, 1])] + ([trace(gx, L[:, 1], c[:, 1])] if alpha else [])
    swap = lambda Q: jnp.swapaxes(Q, -1, -2)
    wall2 = [trace(swap(p), L[:, 0], c[:, 0])] + ([trace(swap(gy), L[:, 0], c[:, 0])] if alpha else [])
    return jnp.stack(wall1, axis=-2) / tau, jnp.stack(wall2, axis=-2) / tau


def products(params, T, params2, S, tau, alpha, sign=1.0, lam=1.0, first=1.0):
    # inner products (K, K', i, j) of the rows of T (packets of params) with those of S (packets of params2). sign, first:
    # sign of 1 / tau in the interior rows of S and T; lam: factor of the boundary terms
    (c, L, _), (d, N, _) = split(params), split(params2)
    m = [[moments(c[:, i], L[:, i], d[:, i], N[:, i], s) for s in (0, side)] for i, side in ((0, 1), (1, -1))]
    A, B = interior_rows(T, L, tau, first), interior_rows(S, N, tau, sign)
    out = pair(A, B, m[0][0], m[1][0]) - pair(A, B, m[0][1], m[1][1])
    for P, Q, M in zip(boundary_rows(T, c, L, tau, alpha), boundary_rows(S, d, N, tau, alpha), (m[0][1], m[1][1])):
        half = jnp.einsum("kira,klac->klirc", P, M)
        out = out + lam * jnp.einsum("klirc,ljrc->klij", half, Q)
    return out


@partial(jax.jit, static_argnums=2)
def gram(params, tau, alpha):
    T = tangents(params)
    G = products(params, T, params, T, tau, alpha)
    n = params.shape[0]
    return jnp.swapaxes(G, 1, 2).reshape(n, n)


def concatenated(params, params0, tau, alpha):
    # the residual rows(Phi(params) / tau + A Phi(params) / 2 - Phi(params0) / tau + A Phi(params0) / 2) as one family of 2 K
    # packets: centres, scales, interior rows (2 K, 3, D, D) and rows on the two walls (2 K, rows, D)
    parts = []
    for q, sign in ((params, 1.0), (params0, -1.0)):
        (c, L, _), U = split(q), solution(q)
        parts.append((c, L, interior_rows(U, L, tau, sign), *(sign * b for b in boundary_rows(U, c, L, tau, alpha))))
    return [jnp.concatenate(p) for p in zip(*parts)]


def apply(c, L, family):
    # int s^a t^b exp(..) (residual) for all packets (c, L): (K, 3, D, D) in Omega and (K, rows, D) on both walls
    d, N, S, S1, S2 = family
    m = [[moments(c[:, i], L[:, i], d[:, i], N[:, i], s) for s in (0, side)] for i, side in ((0, 1), (1, -1))]

    def integrate(Mx, My):
        half = jnp.einsum("klac,lrcd->klrad", Mx, S)
        return jnp.einsum("klrad,klbd->krab", half, My)
    return (integrate(m[0][0], m[1][0]) - integrate(m[0][1], m[1][1]),
            jnp.einsum("klac,lrc->kra", m[0][1], S1), jnp.einsum("klac,lrc->kra", m[1][1], S2))


@partial(jax.jit, static_argnums=3)
def linear_residual(params, params0, tau, alpha):
    # (J^T r, |r|^2) of the linear part r of the residual
    family = concatenated(params, params0, tau, alpha)
    (c, L, _), T = split(params), tangents(params)
    V, V1, V2 = apply(c, L, family)
    T1, T2 = boundary_rows(T, c, L, tau, alpha)
    rhs = jnp.einsum("kirab,krab->ki", interior_rows(T, L, tau), V) + jnp.einsum("kira,kra->ki", T1, V1) + jnp.einsum("kira,kra->ki", T2, V2)
    W, W1, W2 = apply(family[0], family[1], family)
    return rhs.ravel(), jnp.sum(W * family[2]) + jnp.sum(W1 * family[3]) + jnp.sum(W2 * family[4])
