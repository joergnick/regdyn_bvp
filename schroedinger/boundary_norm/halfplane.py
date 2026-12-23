import json
import os
import sys
import time

# Half-plane test of the trace norm on Gamma: Omega = {x > 0}, homogeneous Dirichlet at x = 0, a Gaussian pulse
# (Schroedinger: i u_t = -Delta u, Crank-Nicolson theta = 1/2; heat: u_t = Delta u, implicit Euler theta = 1).
# Exact solution by the method of images: u = psi(x) - psi(-x) (psi the free evolution of the pulse), times the free
# evolution in y. Same scheme as the slit study: packets P(x, y) exp(-alpha1 X^2 - alpha2 Y^2 + p.(X, Y) + zeta),
# X = x - b1, Y = y - b2, alpha = a^2 + RHO + i g, P = c0 + c1 X + c2 Y (18 real parameters per packet, all free),
# per step GN iterations (Jacobian recomputed) on
#     || (u - u_n)/tau - L(theta u + (1 - theta) u_n) ||_Omega^2 + || (u - u_n)/tau ||_Gamma,BN^2
#     + 3/2 eps^2/tau^2 || w - w_n ||^2 + 1/2 eps^2/tau^2 ... (as the slit: min ||J du + r||^2 + c ||du + (w - w_n)/3||^2)
# with the trace norm  ||v||_Gamma,BN^2 = BETA ||v||_L2(Gamma)^2 + ALPHA ||d_y v||_L2(Gamma)^2  ("diff" variant).
# Linear algebra: normal equations + one CSNE step (../fast/csne.py). Quadrature: fixed composite Gauss-Legendre.
# usage: python halfplane.py CASE eps N [ALPHA [BETA]]     (CASE: see CASES)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fast"))
import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from csne import csne_solve  # noqa: E402

RHO = 0.05
GN = int(os.environ.get("BN_GN", 2))
NP = 18
# name: (pde, theta, q, sigma, k, T, box (x1, y0, y1), wall grid x positions, grid width)
CASES = {
    # pulse towards the wall, normal incidence: reflection
    "S0": dict(pde="schroedinger", theta=0.5, q=(2.0, 0.0), sigma=0.7, k=(-4.0, 0.0), T=0.4),
    # the same with tangential momentum k_y (Galilean transform of S0 for the PDE, the BC and the L2 trace; not for
    # the H1 seminorm, which weights boundary errors by ~ 1 + ALPHA k_y^2)
    "S2": dict(pde="schroedinger", theta=0.5, q=(2.0, 0.0), sigma=0.7, k=(-4.0, 2.0), T=0.4),
    "S4": dict(pde="schroedinger", theta=0.5, q=(2.0, 0.0), sigma=0.7, k=(-4.0, 4.0), T=0.4),
    # narrow pulse starting next to the wall (u_0 at the wall ~ e^-2 of its maximum; the data u_0 - mirror are
    # compatible but steep at Gamma): boundary layer from t = 0
    "SN": dict(pde="schroedinger", theta=0.5, q=(0.7, 0.0), sigma=0.35, k=(-4.0, 0.0), T=0.2),
    # heat: narrow bump next to the wall (the same steepness), implicit Euler
    "HN": dict(pde="heat", theta=1.0, q=(0.6, 0.0), sigma=0.3, k=(0.0, 0.0), T=0.2),
    # heat: bump with a tangential oscillation cos(4 y) (complex data e^{4 i y}: decays like e^{-16 t})
    "H4": dict(pde="heat", theta=1.0, q=(0.6, 0.0), sigma=0.3, k=(0.0, 4.0), T=0.1),
}
CELL, NQ = float(os.environ.get("BN_CELL", 0.5)), int(os.environ.get("BN_NQ", 8))  # quadrature: cells, NQ x NQ Gauss-Legendre
N_FRAMES = 4
CACHE = os.path.join(HERE, "results", "frames")


def setup(name):
    c = dict(CASES[name])
    T, (q1, q2), (k1, k2), s = c["T"], c["q"], c["k"], c["sigma"]
    # y extent: the pulse moves by 2 k_y T (Schroedinger) and spreads
    shift = 2 * k2 * T if c["pde"] == "schroedinger" else 0.0
    spread = s * np.sqrt(1 + (2 * T / s ** 2) ** 2) if c["pde"] == "schroedinger" else np.sqrt(s ** 2 + 2 * T)
    reach = 4 * max(s, spread)
    c["box"] = (q1 + reach, q2 + min(0.0, shift) - reach, q2 + max(0.0, shift) + reach)
    # packets: 9 fitted to u_0 (3 x 3, spacing sigma, width 1/(2 sigma^2), momentum k), then a checkerboard grid in
    # front of the wall (x = 0.25 .. 1.75, spacing 0.5, over the y range of the pulse; width 2) with the incoming and
    # the reflected momentum (k1, k2), (-k1, k2) (heat: momentum 0, one packet per point)
    w0 = 1 / (2 * s ** 2)
    pts = [(q1 + i * s, q2 + j * s, k1, k2, w0, 0.1) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    if q1 - s <= 0.05:
        raise ValueError("pulse too close to the wall for the 3 x 3 start grid")
    ys = np.arange(np.floor((q2 + min(0, shift) - 2 * s) * 2) / 2, q2 + max(0, shift) + 2 * s + 0.01, 0.5)
    for x in (0.25, 0.75, 1.25, 1.75):
        for y in ys:
            if (round(x / 0.25) // 2 + round(y / 0.5)) % 2:  # checkerboard (rotated lattice)
                continue
            for sgn in ((1, -1) if k1 != 0 else (1,)):
                pts.append((x, y, sgn * k1, k2, 2.0, 0.0))
    c["layout"] = pts
    return c


def pack(x, y, kx, ky, width, c0):
    a = np.sqrt(width - RHO)
    return np.array([a, a, x, y, 0, 0, 0, 0, kx, ky, 0, 0, c0, 0, 0, 0, 0, 0], float)


def unpack(wk):
    a, b, g = wk[0:2], wk[2:4], wk[4:6]
    p = wk[6:8] + 1j * wk[8:10]
    zeta = wk[10] + 1j * wk[11]
    c = wk[12:15] + 1j * wk[15:18]
    return a ** 2 + RHO + 1j * g, b, p, zeta, c


def fields(wk, x, y):
    # u, Delta u, d_y u of one packet at (x, y)
    al, b, p, zeta, c = unpack(wk)
    X, Y = x - b[0], y - b[1]
    fx, fy = -2 * al[0] * X + p[0], -2 * al[1] * Y + p[1]
    e = jnp.exp(-al[0] * X ** 2 - al[1] * Y ** 2 + p[0] * X + p[1] * Y + zeta)
    P = c[0] + c[1] * X + c[2] * Y
    lap = (2 * (c[1] * fx + c[2] * fy) + P * (fx ** 2 + fy ** 2 - 2 * al[0] - 2 * al[1])) * e
    return jnp.stack([P * e, lap, (c[2] + P * fy) * e])


_F = jax.vmap(jax.vmap(fields, (0, None, None)), (None, 0, 0))  # (m, K, 3)
_J = jax.vmap(jax.vmap(jax.jacfwd(fields), (0, None, None)), (None, 0, 0))  # (m, K, 3, NP)


@jax.jit
def evaluate(w, x, y):
    return _F(w.reshape(-1, NP), x, y).sum(1)  # (m, 3)


def nodes_box(x0, x1, y0, y1, cell=CELL, nq=NQ):
    t, wt = np.polynomial.legendre.leggauss(nq)
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    ex, ey = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    hx, hy = np.diff(ex) / 2, np.diff(ey) / 2
    X = ((ex[:-1] + hx)[:, None] + hx[:, None] * t[None, :]).ravel()
    WX = (hx[:, None] * wt[None, :]).ravel()
    Y = ((ey[:-1] + hy)[:, None] + hy[:, None] * t[None, :]).ravel()
    WY = (hy[:, None] * wt[None, :]).ravel()
    return (np.repeat(X, len(Y)), np.tile(Y, len(X)), np.repeat(WX, len(Y)) * np.tile(WY, len(X)))


def nodes_line(y0, y1, cell=CELL / 2, nq=NQ):
    t, wt = np.polynomial.legendre.leggauss(nq)
    ey = np.linspace(y0, y1, int(np.ceil((y1 - y0) / cell)) + 1)
    hy = np.diff(ey) / 2
    return ((ey[:-1] + hy)[:, None] + hy[:, None] * t).ravel(), (hy[:, None] * wt).ravel()


# ------------------------------------------------------------------ exact solution (method of images)

def psi1(x, t, q, s, k, pde):
    # free evolution in 1D of exp(-(x - q)^2 / (2 s^2) + i k (x - q))
    a = 1 / (2 * s ** 2)
    if pde == "schroedinger":  # u_t = i u_xx
        d = 1 + 4j * a * t
        return d ** -0.5 * np.exp((-a * (x - q) ** 2 + 1j * k * (x - q) - 1j * k ** 2 * t) / d)
    d = 1 + 4 * a * t  # u_t = u_xx
    return d ** -0.5 * np.exp((-a * (x - q) ** 2 + 1j * k * (x - q) - k ** 2 * t) / d)


def exact(c, x, y, t):
    (q1, q2), (k1, k2), s, pde = c["q"], c["k"], c["sigma"], c["pde"]
    return ((psi1(x, t, q1, s, k1, pde) - psi1(-x, t, q1, s, k1, pde)) * psi1(y, t, q2, s, k2, pde))


# ------------------------------------------------------------------ the step

def make_rows(c, tau, alpha, beta):
    theta = c["theta"]
    Lc = -1j if c["pde"] == "schroedinger" else -1.0  # residual (u - u_n)/tau + Lc (theta Lap u + ...)

    @jax.jit
    def volume(w, w0, x, y, s):
        Wk, W0 = w.reshape(-1, NP), w0.reshape(-1, NP)
        F, F0 = _F(Wk, x, y).sum(1), _F(W0, x, y).sum(1)
        dF = _J(Wk, x, y)  # (m, K, 3, NP)
        J = (dF[:, :, 0] / tau + Lc * theta * dF[:, :, 1]).reshape(x.shape[0], -1)
        r = (F[:, 0] - F0[:, 0]) / tau + Lc * (theta * F[:, 1] + (1 - theta) * F0[:, 1])
        return J * s[:, None], r * s

    @jax.jit
    def gamma(w, w0, y, s):
        x = jnp.zeros_like(y)
        Wk, W0 = w.reshape(-1, NP), w0.reshape(-1, NP)
        F, F0 = _F(Wk, x, y).sum(1), _F(W0, x, y).sum(1)
        dF = _J(Wk, x, y)
        m = y.shape[0]
        Jv, Jt = dF[:, :, 0].reshape(m, -1) / tau, dF[:, :, 2].reshape(m, -1) / tau
        rv, rt = (F[:, 0] - F0[:, 0]) / tau, (F[:, 2] - F0[:, 2]) / tau
        sv, st = jnp.sqrt(beta * s), jnp.sqrt(alpha * s)
        return (jnp.concatenate([Jv * sv[:, None], Jt * st[:, None]]),
                jnp.concatenate([rv * sv, rt * st]))

    return volume, gamma


def real_rows(J, r):
    J, r = np.asarray(J), np.asarray(r)
    return np.concatenate([J.real, J.imag]), np.concatenate([-r.real, -r.imag])


def run(name, eps, N, alpha=1.0, beta=1.0, chunk=4096, verbose=True):
    c = setup(name)
    T = c["T"]
    tau = T / N
    x1, y0, y1 = c["box"]
    xv, yv, wv = nodes_box(0.0, x1, y0, y1)
    yg, wg = nodes_line(y0, y1)
    # u_0: the 9 first packets fitted (Levenberg-Marquardt, all their parameters) to the exact u(0) on the nodes
    W = np.stack([pack(*p) for p in c["layout"]])
    K = len(W)
    w, fit = fit_initial(c, W.ravel(), xv, yv, wv)
    volume, gamma = make_rows(c, tau, alpha, beta)
    xs, ys, ss = (np.array_split(v, max(1, len(v) // chunk)) for v in (xv, yv, np.sqrt(wv)))
    reg = eps ** 2 / tau ** 2
    frames, ratios, t0 = [w.copy()], [], time.time()
    for n in range(N):
        wn = w.copy()
        first = None
        for it in range(GN):
            wj, wnj = jnp.array(w), jnp.array(wn)

            def chunks():
                yield real_rows(*gamma(wj, wnj, jnp.array(yg), jnp.array(wg)))
                for a, b, s in zip(xs, ys, ss):
                    yield real_rows(*volume(wj, wnj, jnp.array(a), jnp.array(b), jnp.array(s)))

            # min ||J du + r||^2 + 1.5 reg ||du + (w - w_n)/3||^2  (rows: A = J, b = -r; x_ref = -(w - w_n)/3)
            try:
                du = csne_solve(chunks, K * NP, c=1.5 * reg, x_ref=-(w - wn) / 3, refine=1)
            except np.linalg.LinAlgError:
                du = np.full(K * NP, np.nan)
            if not np.all(np.isfinite(du)):
                break
            w = w + du
            first = np.linalg.norm(du) if first is None else first
        ratios.append(float(np.linalg.norm(du) / first) if first else float("nan"))
        if not np.all(np.isfinite(w)):
            frames += [np.full_like(w, np.nan)] * (N_FRAMES + 1 - len(frames))
            break
        if (n + 1) % (N // N_FRAMES) == 0:
            frames.append(w.copy())
        if verbose and (n + 1) % max(1, N // 10) == 0:
            print(f"  step {n + 1}/{N}, t = {(n + 1) * tau:.3f}, GN ratio {ratios[-1]:.1e}, "
                  f"{(time.time() - t0) / (n + 1):.2f} s per step", flush=True)
    runtime = time.time() - t0
    ts = [T * i / N_FRAMES for i in range(N_FRAMES + 1)]
    err = [errors(c, fr, t) for fr, t in zip(frames, ts)]
    out = dict(case=name, eps=eps, N=N, alpha=alpha, beta=beta, gn=GN, T=T, t=ts, packets=K, fit_error=fit,
               error=[e[0] for e in err], rel_error=[e[1] for e in err], gamma_l2=[e[2] for e in err],
               gamma_h1=[e[3] for e in err], runtime=runtime, gn_ratios=ratios)
    return out, frames


def errors(c, w, t):
    # L2(Omega) error (absolute and relative) on a finer independent rule, ||u||_L2(Gamma), ||d_y u||_L2(Gamma)
    if not np.all(np.isfinite(w)):
        return [float("nan")] * 4
    x1, y0, y1 = c["box"]
    x, y, wt = nodes_box(0.0, x1, y0, y1, cell=0.125, nq=8)
    u = np.concatenate([np.asarray(evaluate(jnp.array(w), jnp.array(a), jnp.array(b)))[:, 0]
                        for a, b in zip(np.array_split(x, 20), np.array_split(y, 20))])
    ue = exact(c, x, y, t)
    yg, wg = nodes_line(y0, y1, cell=0.0625, nq=8)
    ug = np.asarray(evaluate(jnp.array(w), jnp.zeros(len(yg)), jnp.array(yg)))
    e = float(np.sqrt(np.sum(wt * np.abs(u - ue) ** 2)))
    return [e, e / float(np.sqrt(np.sum(wt * np.abs(ue) ** 2))), float(np.sqrt(np.sum(wg * np.abs(ug[:, 0]) ** 2))),
            float(np.sqrt(np.sum(wg * np.abs(ug[:, 2]) ** 2)))]


def fit_initial(c, w, x, y, wt, n_fit=9, iterations=300):
    target = exact(c, x, y, 0.0)
    s = np.sqrt(wt)
    free = np.zeros(len(w), bool)
    free[:n_fit * NP] = True

    @jax.jit
    def rows(w):
        Wk = w.reshape(-1, NP)
        F = _F(Wk[:n_fit], x, y).sum(1)[:, 0]
        dF = _J(Wk[:n_fit], x, y)[:, :, 0].reshape(len(x), -1)
        return dF * s[:, None], (F - target) * s

    lam = 1e-3
    J, r = rows(jnp.array(w))
    cost = float(jnp.sum(jnp.abs(r) ** 2))
    for _ in range(iterations):
        A = np.concatenate([np.asarray(J).real, np.asarray(J).imag])
        b = -np.concatenate([np.asarray(r).real, np.asarray(r).imag])
        Gm = A.T @ A
        g = A.T @ b
        dw = np.linalg.solve(Gm + lam * (np.diag(np.diag(Gm)) + 1e-12 * np.eye(len(g))), g)
        trial = w.copy()
        trial[free] += dw
        Jt, rt = rows(jnp.array(trial))
        ct = float(jnp.sum(jnp.abs(rt) ** 2))
        if np.isfinite(ct) and ct < cost:
            w, J, r, cost, lam = trial, Jt, rt, ct, max(lam / 3, 1e-12)
        else:
            lam *= 4
        if lam > 1e8:
            break
    norm = float(np.sqrt(np.sum(wt * np.abs(target) ** 2)))
    return w, float(np.sqrt(cost)) / norm


if __name__ == "__main__":
    name, eps, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    beta = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    c = setup(name)
    print(f"{name}: {c['pde']}, {len(c['layout'])} packets, box {c['box']}, eps {eps}, N {N}, "
          f"Gamma: {beta:g} L2 + {alpha:g} H1 seminorm", flush=True)
    out, frames = run(name, eps, N, alpha, beta)
    print(f"fit error {out['fit_error']:.1e}; t: " + " ".join(f"{t:.2f}" for t in out["t"]), flush=True)
    print("rel. L2 error: " + " ".join(f"{e:.3e}" for e in out["rel_error"]), flush=True)
    print("||u||_Gamma:   " + " ".join(f"{e:.3e}" for e in out["gamma_l2"]), flush=True)
    print("||u_y||_Gamma: " + " ".join(f"{e:.3e}" for e in out["gamma_h1"]), flush=True)
    print(f"runtime {out['runtime']:.1f} s", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(HERE, "results", f"halfplane_{name}.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    np.save(os.path.join(CACHE, f"{name}_eps{eps:g}_N{N}_a{alpha:g}_b{beta:g}.npy"), np.array(frames))
