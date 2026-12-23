import os
import sys

# Gauss-Newton step of the slit grid scheme (schroedinger_2d_slit_gauss_grid: 92 Gaussians x linear polynomials,
# theta = 1/2, L2 + H1 seminorm of (u - u_n)/tau on Gamma, 3/2 and 1/2 eps^2/tau^2 regularization) with the linear
# systems solved through a QR decomposition of the Jacobian instead of the normal equations.
#
# The Jacobian Phi' (parameters -> residual functions) is made a matrix by a quadrature of the residual norm:
# - volume part over R^2 minus the walls: an adaptive tree of cells (Gauss-Legendre QR_NODES x QR_NODES per cell),
#   refined until every cell resolves all packets that are not negligible in it (width: h sqrt(2 max Re alpha) <=
#   QR_CG, oscillation: 2 h max |local wave number| <= QR_CK); cells where all packets (of u and u_n) are below
#   exp(-QR_TAIL) of their maximum are dropped; cells never straddle a wall (regions x < -0.5, x > 0.5 and the
#   opening |x| <= 0.5, |y| <= 1); built from the packets of u and u_n in every Gauss-Newton iteration
# - Gamma: the point rules of the closed-form scheme (faces x = +-0.5, 1 <= |y| <= 6, ends y = +-1), values and
#   alpha-weighted tangential derivatives
# The packets are evaluated pointwise in their own coordinates (x - b): no monomial expansion around the origin,
# hence no cancellation (the closed-form Gram matrix G = Re(J^H J) loses up to eps * 1e18 for narrow packets).
#
# The step solves the regularized least-squares problem
#     min_du || J du + r ||^2 + c || du + (w - w_n) / 3 ||^2,    c = 3/2 eps^2 / tau^2,
# whose normal equations (G + c I) du = -(Re J^H r + 1/2 eps^2/tau^2 (w - w_n)) are the ones of the closed-form
# scheme: the rows [sqrt(c) I | -sqrt(c) (w - w_n) / 3] start a streaming (TS)QR, the quadrature rows [J | -r] are
# added chunk by chunk (R <- qr([R; rows]).R), du = R^-1 Q^T y. No SVD cutoff, no normal equations.
# QR_SOLVER=normal: the same quadrature rows, but the normal equations G_q = B^T B (+ c I) solved by the SVD
# (cutoff ADAPT_SVD_RCOND) - separates the effect of the pointwise quadrature from the one of the QR.
# QR_GAMMA=value: the boundary rows || u ||_Gamma^2 (no u_n, no 1/tau) instead of || (u - u_n) / tau ||_Gamma^2.
# QR_SOLVER=cholesky: the same normal equations by Cholesky, no cutoff (same du as QR in exact arithmetic).
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
for _k, _v in dict(GRID_CHECKER="1", GRID_GN="2", GRID_SOLVER="svd", GRID_VOLUME="exterior", GRID_T="0.4",
                   GRID_RHO="0.05").items():
    os.environ.setdefault(_k, _v)
import numpy as np  # noqa: E402

import schroedinger_2d_slit_gauss_grid as G  # noqa: E402

M = G.M
jnp = M.jnp
import jax  # noqa: E402

QR_NODES = int(os.environ.get("QR_NODES", 10))
QR_CG = float(os.environ.get("QR_CG", 4.0))
QR_CK = float(os.environ.get("QR_CK", 8.0))
QR_TAIL = float(os.environ.get("QR_TAIL", 12.0))
QR_SOLVER = os.environ.get("QR_SOLVER", "qr")
# cap on the quadrature nodes (the largest regular step so far: ~2e5): a tree beyond it (packets collapsing to
# extremely narrow widths, i.e. a blowing-up run) gives a non-finite update, which the step discards -> after
# GRID_MAX_STALL such steps G.run stops the run as blown up (instead of refining for hours)
QR_MAX_NODES = float(os.environ.get("QR_MAX_NODES", 2e6))
# boundary term of the residual: "diff" (default) || (u - u_n) / tau ||_Gamma^2; "value": || u ||_Gamma^2 (same
# Gamma norm, L2 + alpha H1 seminorm, but of u itself and without the 1/tau^2 factor)
QR_GAMMA = os.environ.get("QR_GAMMA", "diff")
assert QR_GAMMA in ("diff", "value"), QR_GAMMA


class QuadratureOverflow(RuntimeError):
    pass
CHUNK = int(os.environ.get("QR_CHUNK", 2048))  # quadrature nodes per chunk (2 CHUNK real rows)
QR_TAG = (f"_{QR_SOLVER}_p{QR_NODES}_cg{QR_CG:g}_ck{QR_CK:g}_tail{QR_TAIL:g}"
          + ("" if QR_GAMMA == "diff" else f"_gamma{QR_GAMMA}"))
FREE_IDX = jnp.array(M.FREE_IDX)
NF = len(M.FREE_IDX)
X_WALL = (M.WX - M.R, M.WX + M.R)  # shifted x of the walls
A_OPEN = M.A_OPEN
_T, _W = np.polynomial.legendre.leggauss(QR_NODES)


# ---------------------------------------------------------------- the quadrature tree

def packet_data(w, active):
    # per active packet: Re alpha (2,), center of |u_j| (2,), radius of significance (2,), g, b, Im p
    W = np.asarray(w).reshape(M.K_MAX, M.P_PACKET)
    on = np.asarray(active) > 0
    a, b, g = W[:, 0:2], W[:, 2:4], W[:, 4:6]
    p = W[:, M.N_REAL:M.N_REAL + 2] + 1j * W[:, M.N_REAL + M.NZ:M.N_REAL + M.NZ + 2]
    re_al = a ** 2 + M.RHOS[:, None]
    center = b + p.real / (2 * re_al)
    radius = np.sqrt(QR_TAIL / re_al)
    return re_al[on], center[on], radius[on], g[on], b[on], p.imag[on]


def build_nodes(*packet_sets):
    # adaptive cells over R^2 minus the walls for the union of the packet sets; returns nodes (2, m) (shifted x, y)
    # and weights (m,)
    re_al, center, radius, g, b, kp = (np.concatenate(v) for v in zip(*packet_sets))
    lo, hi = (center - radius).min(0), (center + radius).max(0)
    regions = []
    if lo[0] < X_WALL[0]:
        regions.append((lo[0], X_WALL[0], lo[1], hi[1]))
    if hi[0] > X_WALL[1]:
        regions.append((X_WALL[1], hi[0], lo[1], hi[1]))
    regions.append((X_WALL[0], X_WALL[1], -A_OPEN, A_OPEN))
    max_cells = QR_MAX_NODES / QR_NODES ** 2
    start = sum(np.ceil((x1 - x0) / 2) * np.ceil((y1 - y0) / 2) for x0, x1, y0, y1 in regions)
    if not np.isfinite(start) or start > max_cells:  # blown-up packets: the region alone is too large
        raise QuadratureOverflow(f"quadrature tree beyond {QR_MAX_NODES:g} nodes (start grid {start:g} cells)")
    cells = []
    for x0, x1, y0, y1 in regions:  # start: cells of size <= 2
        nx, ny = max(1, int(np.ceil((x1 - x0) / 2))), max(1, int(np.ceil((y1 - y0) / 2)))
        ex, ey = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
        cells += [(ex[i], ex[i + 1], ey[j], ey[j + 1]) for i in range(nx) for j in range(ny)]
    cells = np.array(cells)
    leaves = []
    max_cells = QR_MAX_NODES / QR_NODES ** 2
    for _ in range(40):
        if not len(cells):
            break
        if len(cells) + sum(len(v) for v in leaves) > max_cells:
            raise QuadratureOverflow(f"quadrature tree beyond {QR_MAX_NODES:g} nodes")
        x0, x1, y0, y1 = (cells[:, i, None] for i in range(4))
        dx = np.maximum(0, np.maximum(x0 - center[None, :, 0], center[None, :, 0] - x1)) / radius[None, :, 0]
        dy = np.maximum(0, np.maximum(y0 - center[None, :, 1], center[None, :, 1] - y1)) / radius[None, :, 1]
        sig = dx ** 2 + dy ** 2 <= 1  # (cells, packets)
        keep = sig.any(1)
        cells, sig = cells[keep], sig[keep]
        x0, x1, y0, y1 = (cells[:, i, None] for i in range(4))
        # local wave numbers |Im p - 2 g (x - b)| at the cell ends (linear in x), largest over the significant packets
        kx = np.maximum(np.abs(kp[None, :, 0] - 2 * g[None, :, 0] * (x0 - b[None, :, 0])),
                        np.abs(kp[None, :, 0] - 2 * g[None, :, 0] * (x1 - b[None, :, 0])))
        ky = np.maximum(np.abs(kp[None, :, 1] - 2 * g[None, :, 1] * (y0 - b[None, :, 1])),
                        np.abs(kp[None, :, 1] - 2 * g[None, :, 1] * (y1 - b[None, :, 1])))
        ax = np.where(sig, re_al[None, :, 0], 0).max(1)
        ay = np.where(sig, re_al[None, :, 1], 0).max(1)
        kx, ky = np.where(sig, kx, 0).max(1), np.where(sig, ky, 0).max(1)
        hx_req = np.minimum(QR_CG / np.sqrt(2 * ax), QR_CK / (2 * kx + 1e-300))
        hy_req = np.minimum(QR_CG / np.sqrt(2 * ay), QR_CK / (2 * ky + 1e-300))
        hx, hy = cells[:, 1] - cells[:, 0], cells[:, 3] - cells[:, 2]
        sx, sy = hx > hx_req, hy > hy_req
        done = ~(sx | sy)
        leaves.append(cells[done])
        c = cells[~done]
        sx, sy = sx[~done], sy[~done]
        xm, ym = 0.5 * (c[:, 0] + c[:, 1]), 0.5 * (c[:, 2] + c[:, 3])
        new = []
        for side_x in (0, 1):
            for side_y in (0, 1):
                take = (sx | (side_x == 0)) & (sy | (side_y == 0))
                cx0 = np.where(sx, np.where(side_x, xm, c[:, 0]), c[:, 0])
                cx1 = np.where(sx, np.where(side_x, c[:, 1], xm), c[:, 1])
                cy0 = np.where(sy, np.where(side_y, ym, c[:, 2]), c[:, 2])
                cy1 = np.where(sy, np.where(side_y, c[:, 3], ym), c[:, 3])
                new.append(np.stack([cx0, cx1, cy0, cy1], 1)[take])
        cells = np.concatenate(new)
    else:
        raise QuadratureOverflow("quadrature tree: no convergence in 40 levels")
    leaves = np.concatenate(leaves)
    mx, hx = 0.5 * (leaves[:, 0] + leaves[:, 1]), 0.5 * (leaves[:, 1] - leaves[:, 0])
    my, hy = 0.5 * (leaves[:, 2] + leaves[:, 3]), 0.5 * (leaves[:, 3] - leaves[:, 2])
    X = (mx[:, None, None] + hx[:, None, None] * _T[None, :, None]) + 0 * _T[None, None, :]
    Y = (my[:, None, None] + hy[:, None, None] * _T[None, None, :]) + 0 * _T[None, :, None]
    Wt = (hx * hy)[:, None, None] * _W[None, :, None] * _W[None, None, :]
    return np.stack([X.ravel(), Y.ravel()]), Wt.ravel(), len(leaves)


def gamma_nodes():
    # the Gamma point rules of the closed-form scheme: (x shifted, y, tangent x, tangent y, weight)
    rows = []
    for xf in X_WALL:  # faces x = const: tangent (0, 1), y-rule FACE_ETA * S, FACE_W
        y = M.FACE_ETA * M.S
        rows.append(np.stack([np.full_like(y, xf), y, np.zeros_like(y), np.ones_like(y), M.FACE_W]))
    for xi, eta, tx, ty, wt in M.ARCS:
        rows.append(np.stack([xi * M.S, eta * M.S, tx, ty, wt]))
    return np.concatenate(rows, axis=1)


GAMMA = gamma_nodes()


# ---------------------------------------------------------------- pointwise packets

def fields(wk, rho, xp, y):
    # u, Delta u, u_x, u_y of one packet at the point (xp shifted, y), in the packet's own coordinates X = xp - b1,
    # Y = y - b2 (the polynomial factor in xi = xp / S, eta = y / S as in the closed-form scheme, degree <= 1 there)
    a, b, g, p, zeta, _ = M.unpack(wk)
    al = a ** 2 + rho + 1j * g
    X, Y = xp - b[0], y - b[1]
    fx, fy = -2 * al[0] * X + p[0], -2 * al[1] * Y + p[1]
    e = jnp.exp(-al[0] * X ** 2 + p[0] * X + zeta - al[1] * Y ** 2 + p[1] * Y)
    Pm = M.polynomial(wk)
    px, py = (xp / M.S) ** np.arange(M.D), (y / M.S) ** np.arange(M.D)

    def ev(T):
        return px @ T @ py

    P = ev(Pm)
    Px, Py = ev(M.der(Pm, -2)) / M.S, ev(M.der(Pm, -1)) / M.S
    Pxx, Pyy = ev(M.der(M.der(Pm, -2), -2)) / M.S ** 2, ev(M.der(M.der(Pm, -1), -1)) / M.S ** 2
    u = P * e
    ux, uy = (Px + P * fx) * e, (Py + P * fy) * e
    lap = (Pxx + Pyy + 2 * (Px * fx + Py * fy) + P * (fx ** 2 + fy ** 2 - 2 * al[0] - 2 * al[1])) * e
    return jnp.stack([u, lap, ux, uy])


_fields_all = jax.vmap(jax.vmap(fields, (0, 0, None, None)), (None, None, 0, 0))  # (m, K, 4)
_jac = jax.vmap(jax.vmap(jax.jacfwd(fields), (0, 0, None, None)), (None, None, 0, 0))  # (m, K, 4, P)


def _rows_real(B, r):
    # complex rows (m, n), (m,) -> real [Re; Im]
    return jnp.concatenate([B.real, B.imag]), jnp.concatenate([r.real, r.imag])


@jax.jit
def volume_rows(w, w0, active, tau, nodes, weights, theta=0.5):
    # sqrt(weight) * [J | r] at the volume nodes: J = du/tau - i theta d(Delta u), r = (u - u0)/tau - i (theta
    # Delta u + (1 - theta) Delta u0)
    Wk, W0 = w.reshape(M.K_MAX, M.P_PACKET), w0.reshape(M.K_MAX, M.P_PACKET)
    rhos = jnp.array(M.RHOS)
    act = active[None, :]
    F = (_fields_all(Wk, rhos, nodes[0], nodes[1]) * act[..., None]).sum(1)
    F0 = (_fields_all(W0, rhos, nodes[0], nodes[1]) * act[..., None]).sum(1)
    dF = _jac(Wk, rhos, nodes[0], nodes[1]) * act[..., None, None]  # (m, K, 4, P)
    J = (dF[:, :, 0] / tau - 1j * theta * dF[:, :, 1]).reshape(nodes.shape[1], -1)[:, FREE_IDX]
    r = (F[:, 0] - F0[:, 0]) / tau - 1j * (theta * F[:, 1] + (1 - theta) * F0[:, 1])
    s = jnp.sqrt(weights)
    return _rows_real(J * s[:, None], r * s)


@jax.jit
def gamma_rows(w, w0, active, tau, alpha=1.0, lam=1.0):
    # sqrt(weight) * [J | r] on Gamma: values (u - lam u0)/tau and sqrt(alpha) tangential derivatives
    Wk, W0 = w.reshape(M.K_MAX, M.P_PACKET), w0.reshape(M.K_MAX, M.P_PACKET)
    rhos = jnp.array(M.RHOS)
    g = jnp.array(GAMMA)
    act = active[None, :]
    F = (_fields_all(Wk, rhos, g[0], g[1]) * act[..., None]).sum(1)
    F0 = (_fields_all(W0, rhos, g[0], g[1]) * act[..., None]).sum(1)
    dF = _jac(Wk, rhos, g[0], g[1]) * act[..., None, None]
    m = g.shape[1]
    Jv = dF[:, :, 0].reshape(m, -1)[:, FREE_IDX] / tau
    Jt = (g[2][:, None, None] * dF[:, :, 2] + g[3][:, None, None] * dF[:, :, 3]).reshape(m, -1)[:, FREE_IDX] / tau
    rv = (F[:, 0] - lam * F0[:, 0]) / tau
    rt = (g[2] * (F[:, 2] - lam * F0[:, 2]) + g[3] * (F[:, 3] - lam * F0[:, 3])) / tau
    s, st = jnp.sqrt(g[4]), jnp.sqrt(alpha * g[4])
    return _rows_real(jnp.concatenate([Jv * s[:, None], Jt * st[:, None]]), jnp.concatenate([rv * s, rt * st]))


@jax.jit
def tsqr_add(Ry, B, r):
    # [R | Q^T y] (NF, NF + 1) updated with the rows [B | -r]
    stacked = jnp.concatenate([Ry, jnp.concatenate([B, -r[:, None]], axis=1)])
    return jnp.linalg.qr(stacked, mode="r")[:NF]


@jax.jit
def normal_add(Gg, B, r):
    # [G | g] (NF, NF + 1) updated with B^T [B | -r]
    return Gg + B.T @ jnp.concatenate([B, -r[:, None]], axis=1)


def chunks(nodes, weights):
    # fixed-size chunks (zero weights in the padding: no recompilation)
    m = nodes.shape[1]
    n = -(-m // CHUNK) * CHUNK
    nodes = np.pad(nodes, ((0, 0), (0, n - m)), constant_values=1e3)  # far away (weight 0, values underflow)
    weights = np.pad(weights, (0, n - m))
    for i in range(0, n, CHUNK):
        yield jnp.array(nodes[:, i:i + CHUNK]), jnp.array(weights[i:i + CHUNK])


def solve(acc, c, d, solver=None):
    # du from the accumulated system: "qr": acc = [R | Q^T y] (R from [sqrt(c) I; J]) -> back substitution;
    # "normal": acc = [B^T B | B^T y] -> SVD of B^T B + c I with cutoff M.SVD_RCOND; "cholesky": the same matrix by
    # Cholesky (no cutoff; same du as "qr" in exact arithmetic)
    solver = solver or QR_SOLVER
    if solver == "qr":
        return jax.scipy.linalg.solve_triangular(acc[:, :NF], acc[:, NF], lower=False)
    A = acc[:, :NF] + c * jnp.eye(NF)
    b = acc[:, NF] - c * jnp.array(d)
    if solver == "cholesky":
        return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A, lower=True), b)  # nan if not pos. definite
    U, sv, Vh = jnp.linalg.svd(A, hermitian=True)
    return Vh.T @ (jnp.where(sv > M.SVD_RCOND * sv[0], 1 / sv, 0.0) * (U.T @ b))


def gauss_newton_update(w, w0, active, tau, eps, info=None):
    # du of one Gauss-Newton iteration (all parameters; the non-free ones 0)
    reg = eps ** 2 / tau ** 2
    c = 1.5 * reg
    d = (np.asarray(w) - np.asarray(w0))[M.FREE_IDX] / 3
    try:
        nodes, weights, n_cells = build_nodes(packet_data(w, active), packet_data(w0, active))
    except (QuadratureOverflow, ValueError) as err:  # ValueError: non-finite packet data
        print(f"  [qr] {err}: update discarded", flush=True)
        if info is not None:
            info.update(nodes=-1, cells=-1)
        return np.full(M.N_PARAMS, np.nan)
    wj, w0j, aj = jnp.array(w), jnp.array(w0), jnp.array(active)
    if QR_SOLVER == "qr":
        acc = jnp.concatenate([np.sqrt(c) * jnp.eye(NF), -np.sqrt(c) * jnp.array(d)[:, None]], axis=1)
        add = tsqr_add
    else:
        acc = jnp.zeros((NF, NF + 1))
        add = normal_add
    if QR_GAMMA == "value":  # || u ||_Gamma^2: lam = 0, no 1/tau
        acc = add(acc, *gamma_rows(wj, w0j, aj, 1.0, lam=0.0))
    else:
        acc = add(acc, *gamma_rows(wj, w0j, aj, tau))
    for nd, wt in chunks(nodes, weights):
        acc = add(acc, *volume_rows(wj, w0j, aj, tau, nd, wt))
    du = solve(acc, c, d, QR_SOLVER)
    if info is not None:
        info.update(nodes=nodes.shape[1], cells=n_cells)
    return _full(du)


def _full(du):
    out = np.zeros(M.N_PARAMS)
    out[M.FREE_IDX] = np.asarray(du)
    return out


def make_step(with_rejected=True, gauss_steps=None):
    # drop-in for M.make_step (used by G.run): step(w0, active, tau, eps, w_init) -> (w, GN ratio, discarded)
    gauss_steps = gauss_steps or G.GN
    info = {}

    def step(w0, active, tau, eps, w_init):
        w0, active = np.asarray(w0), np.asarray(active)
        w = np.asarray(w_init).copy()
        rejected, first, du = 0, None, None
        for k in range(gauss_steps):
            du = gauss_newton_update(w, w0, active, float(tau), float(eps), info)
            if not np.all(np.isfinite(w + du)):  # as GUARD = 1: a non-finite update is discarded
                rejected += 1
                du = np.zeros_like(du)
            w = w + du
            first = np.linalg.norm(du) if k == 0 else first
        ratio = np.linalg.norm(du) / first if first else np.nan
        return (w, ratio, rejected) if with_rejected else (w, ratio)

    step.info = info
    return step, None
