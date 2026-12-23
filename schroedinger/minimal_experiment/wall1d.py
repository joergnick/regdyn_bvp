import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

# 1D half-line version of the wall experiment: i DELTA u_t = -DELTA^2 / 2 u_xx + x^2 / 2 u on x < 0, u(0) = 0,
# u_0 = Gaussian at rest at Q0 = -4, width sigma_0 = sqrt(DELTA) / s (s = 1: coherent state; the width at the contact
# t = pi / 2 is sigma_c = s sqrt(DELTA)). Exact solution: u_free(x) - u_free(-x) (the oscillator Gaussian).
# Ansatz: ONE packet, a polynomial of degree DEG in the local variable xi = (x - b) sqrt(2 (a^2 + RHO)):
#     u = sum_n c_n h_n(xi) exp(-alpha (x - b)^2 + p (x - b) + zeta),  alpha = a^2 + RHO + i g,
# h_n the orthonormal Hermite polynomials (weight exp(-xi^2)); a, b, g real, p, zeta, c complex. Evaluated stably as
# sum_n c_n psi_n(xi) exp(-i g (x - b)^2 + p (x - b) + zeta) (psi_n the Hermite functions).
# All integrals over R exact: conj(f) g = polynomial times exp(-A x^2 + B x + C), integrated with the
# M-point Gauss-Hermite rule on the shifted, rotated line x = B / (2 A) + t / sqrt(A) (exact for degree <= 2 M - 1).
# Scheme as gauss_packets.py: theta = 1/2 least squares, minimize over w_{n+1}
#     ||(u_{n+1} - u_n) / tau - i (A u_{n+1} + A u_n) / 2||^2_L2(R) + |(u_{n+1}(0) - u_n(0)) / tau|^2
#     + eps^2 / tau^2 |w_{n+1} - w_n|^2 (Gauss-Newton: 3/2 in the matrix, 1/2 in the right-hand side),
# A = DELTA / 2 d_xx - x^2 / (2 DELTA); GN_STEPS = 10 iterations, the Jacobian every iteration.
# u_0: Levenberg-Marquardt fit in L2(R) from a plain Gaussian start (c = e_0).
#     python wall1d.py all                 fits and runs of all (s, DEG, N), in parallel
#     python wall1d.py fit S DEG           python wall1d.py run S DEG N           python wall1d.py plot
DELTA = float(os.environ.get("MINI_DELTA", 0.1))
DEG = int(os.environ.get("MINI_DEG", 0))
EPS = 1e-3
T = np.pi
FRAMES = 64
RHO = 0.1
Q0 = -4.0
GN_STEPS = 10
SS = (0.5, 1.0, 2.0, 4.0)
DEGS = (0, 4, 8, 16, 32, 64, 128)
NS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
JOBS = int(os.environ.get("MINI_JOBS", 4))  # parallel runs (the machine stays usable)
NB = DEG + 1
NZ = 2 + NB  # complex: p, zeta, c
P = 3 + 2 * NZ
M_NODES = DEG + 6  # conj(f) g has degree <= 2 DEG + 4 (A u: degree DEG + 2)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "wall1d", "plots")
CACHE = os.path.join(os.path.expanduser("~/.cache/regdyn_bvp/minimal_experiment"), "wall1d")
# x < 0 for the error: composite Gauss-Legendre, panels 0.02, 10 nodes
_g, _w = np.polynomial.legendre.leggauss(10)
_e = np.linspace(-14.0, 0.0, 701)
XE = np.concatenate([(a + b) / 2 + (b - a) / 2 * _g for a, b in zip(_e[:-1], _e[1:])])
WE = np.concatenate([(b - a) / 2 * _w for a, b in zip(_e[:-1], _e[1:])])


def exact_free(x, t, s):
    # (pi sigma_0^2)^(-1/4) Z^(-1/2) exp(i / DELTA (A (x - q)^2 / 2 + p (x - q) + p q / 2)), Z = cos t + A_0 sin t,
    # A = Z' / Z, A_0 = i DELTA / sigma_0^2 (Im Z > 0 for 0 < t < pi: principal root)
    s0 = np.sqrt(DELTA) / s
    A0 = 1j * DELTA / s0 ** 2
    Z = np.cos(t) + A0 * np.sin(t)
    A = (-np.sin(t) + A0 * np.cos(t)) / Z
    q, p = Q0 * np.cos(t), -Q0 * np.sin(t)
    return (np.pi * s0 ** 2) ** -0.25 / np.sqrt(Z) * np.exp(1j / DELTA * (A / 2 * (x - q) ** 2 + p * (x - q) + p * q / 2))


def exact(x, t, s):
    return exact_free(x, t, s) - exact_free(-x, t, s)


def names(s, deg, n=None):
    base = f"d{DELTA:g}_s{s:g}_deg{deg}"
    return os.path.join(CACHE, "fit_" + base + ".pickle") if n is None else \
        os.path.join(CACHE, "runs", f"{base}_N{n}_eps{EPS:g}.pickle")


def solver():
    # the jitted pieces for DEG (imports jax only here: the driver stays light)
    import jax
    from jax import jit, jacfwd, numpy as jnp
    jax.config.update("jax_enable_x64", True)
    t_nodes, w_nodes = np.polynomial.hermite.hermgauss(M_NODES)
    w_hat = w_nodes * np.exp(t_nodes ** 2)

    def unpack(w):
        z = w[3:3 + NZ] + 1j * w[3 + NZ:]
        return w[0], w[1], w[2], z[0], z[1], z[2:]

    NH = NB + 2  # psi_0 ... psi_{NB+1}: u'' needs two more than u
    ks = np.arange(1, NH)
    rec = np.stack([np.sqrt(2 / (ks + 1)), np.sqrt(ks / (ks + 1))], axis=1)  # psi_{k+1} = r0 xi psi_k - r1 psi_{k-1}
    LAD_DN = np.sqrt(np.arange(NH + 2) / 2)  # psi_n' = sqrt(n / 2) psi_{n-1} - sqrt((n + 1) / 2) psi_{n+1}

    def ladder(psi):
        # rows 0 ... K-2 of the xi-derivative of psi_0 ... psi_{K-1} (K, m) (tridiagonal: by shifts, not a matrix)
        K = psi.shape[0]
        lower = jnp.concatenate([jnp.zeros_like(psi[:1]), psi[:K - 2]])
        return LAD_DN[:K - 1, None] * lower - LAD_DN[1:K, None] * psi[1:K]

    def recurrence(xi, n):
        # psi_0 ... psi_{n-1} at xi (one scan)
        psi0 = jnp.pi ** -0.25 * jnp.exp(-xi ** 2 / 2)
        psi1 = np.sqrt(2.0) * xi * psi0

        def body(carry, r):
            prev, cur = carry
            nxt = r[0] * xi * cur - r[1] * prev
            return (cur, nxt), nxt

        _, rest = jax.lax.scan(body, (psi0, psi1), rec[:n - 2])
        return jnp.concatenate([psi0[None], psi1[None], rest])

    @jax.custom_jvp
    def hermite_functions(xi):
        return recurrence(xi, NH)

    @hermite_functions.defjvp
    def hermite_jvp(primals, tangents):
        # the derivative by the ladder relation: no differentiation through the scan
        (xi,), (dxi,) = primals, tangents
        psi = recurrence(xi, NH + 1)
        return psi[:NH], ladder(psi) * dxi

    def basis(v, z, rho=None):
        # the basis functions (u and A u of c = e_n, (NB, m)) for the nonlinear parameters
        # v = (a, b, g, Re p, Re zeta, Im p, Im zeta)
        a, b, g = v[0], v[1], v[2]
        p, zeta = v[3] + 1j * v[5], v[4] + 1j * v[6]
        s = jnp.sqrt(2 * (a ** 2 + (RHO if rho is None else rho)))
        psi = hermite_functions((z - b) * s)
        Ep = -2j * g * (z - b) + p
        e = jnp.exp(-1j * g * (z - b) ** 2 + p * (z - b) + zeta)
        Bu = psi[:NB] * e
        d1 = ladder(psi)  # rows 0 ... NB
        upp = (s ** 2 * ladder(d1) + 2 * s * Ep * d1[:NB] + (-2j * g + Ep ** 2) * psi[:NB]) * e
        return Bu, DELTA / 2 * upp - z ** 2 / (2 * DELTA) * Bu

    NL = np.array([0, 1, 2, 3, 4, 3 + NZ, 4 + NZ])  # positions of v in w
    P_ = P

    def fields(w, z, rho=None):
        # u and A u at the (complex) points z (rho: the decay floor of this packet, default RHO)
        c = unpack(w)[5]
        Bu, BA = basis(w[NL], z, rho)
        return c @ Bu, c @ BA

    def combine(v, z, P0, P1, P2):
        # u and A u from Psi_k = d^k / dxi^k sum_n c_n psi_n (at xi) and the nonlinear parameters v
        a, b, g = v[0], v[1], v[2]
        p, zeta = v[3] + 1j * v[5], v[4] + 1j * v[6]
        s = jnp.sqrt(2 * (a ** 2 + RHO))
        Ep = -2j * g * (z - b) + p
        e = jnp.exp(-1j * g * (z - b) ** 2 + p * (z - b) + zeta)
        u = P0 * e
        upp = (s ** 2 * P2 + 2 * s * Ep * P1 + (-2j * g + Ep ** 2) * P0) * e
        return u, DELTA / 2 * upp - z ** 2 / (2 * DELTA) * u

    def jac_fields(w, z):
        # u, A u and their Jacobians (m, P) w.r.t. w: the c-columns are the basis functions; the 7 nonlinear
        # parameters by forward differentiation of combine, with d Psi_k / d xi = Psi_{k+1} (c contracted first)
        v, c = w[NL], unpack(w)[5]
        a, b = v[0], v[1]
        s = jnp.sqrt(2 * (a ** 2 + RHO))
        psi = recurrence((z - b) * s, NB + 4)  # psi_0 ... psi_{NB+3}
        d1 = ladder(psi)
        d2 = ladder(d1)
        d3 = ladder(d2)
        P = [c @ psi[:NB], c @ d1[:NB], c @ d2[:NB], c @ d3[:NB]]
        dxi = jnp.stack([(z - b) * 2 * a / s, -s * jnp.ones_like(z)] + [jnp.zeros_like(z)] * 5)  # d xi / d v (7, m)
        (u, Au), (du, dAu) = jax.vmap(
            lambda e, dx: jax.jvp(lambda v_, P0, P1, P2: combine(v_, z, P0, P1, P2), (v, P[0], P[1], P[2]),
                                  (e, P[1] * dx, P[2] * dx, P[3] * dx)), out_axes=(None, 0))(jnp.eye(7), dxi)
        # the basis functions: u and A u of c = e_n (NB, m)
        p_, zeta_ = v[3] + 1j * v[5], v[4] + 1j * v[6]
        g = v[2]
        Ep = -2j * g * (z - b) + p_
        e = jnp.exp(-1j * g * (z - b) ** 2 + p_ * (z - b) + zeta_)
        Bu = psi[:NB] * e
        BA = DELTA / 2 * (s ** 2 * d2[:NB] + 2 * s * Ep * d1[:NB] + (-2j * g + Ep ** 2) * psi[:NB]) * e - z ** 2 / (2 * DELTA) * Bu
        out = []
        for f, df, B in ((u, du, Bu), (Au, dAu, BA)):
            J = jnp.zeros((z.shape[0], P_), complex)
            J = J.at[:, NL].set(df.T)
            J = J.at[:, 5:5 + NB].set(B.T).at[:, 5 + NZ:].set(1j * B.T)
            out += [f, J]
        return out

    def nodes(wf, wg, rho_f=None, rho_g=None):
        # quadrature for conj(f) g, f with the Gaussian of wf, g with that of wg: points z, weights q
        af, bf, gf, pf, _, _ = unpack(wf)
        ag, bg, gg, pg, _, _ = unpack(wg)
        alf = af ** 2 + (RHO if rho_f is None else rho_f) + 1j * gf
        alg = ag ** 2 + (RHO if rho_g is None else rho_g) + 1j * gg
        A = jnp.conj(alf) + alg
        B = jnp.conj(2 * alf * bf + pf) + 2 * alg * bg + pg
        sA = jnp.sqrt(A)
        return jax.lax.stop_gradient(B / (2 * A) + t_nodes / sA), jax.lax.stop_gradient(w_hat / sA)

    def u_at(w, z):
        return fields(w, z)[0]

    def r_new(w, z, tau):
        u, Au = fields(w, z)
        return u / tau - 0.5j * Au

    def r_old(w, z, tau):
        u, Au = fields(w, z)
        return -u / tau - 0.5j * Au

    zero = jnp.zeros(1)

    def jac_r(w, z, tau):
        u, Ju, Au, JA = jac_fields(w, z)
        return u / tau - 0.5j * Au, Ju / tau - 0.5j * JA

    def system(w, w0, tau):
        zn, qn = nodes(w, w)
        zc, qc = nodes(w, w0)
        m = M_NODES
        # all points of w in one evaluation: conj(zn), zn, conj(zc), 0 (left factors: conj(J)(conj z))
        u, Ju, Au, JA = jac_fields(w, jnp.concatenate([jnp.conj(zn), zn, jnp.conj(zc), zero + 0j]))
        r, J = u / tau - 0.5j * Au, Ju / tau - 0.5j * JA
        Jn_l, rn, Jn_r, Jc_l = jnp.conj(J[:m]), r[m:2 * m], J[m:2 * m], jnp.conj(J[2 * m:3 * m])
        u0, Au0 = fields(w0, jnp.concatenate([zc, zero + 0j]))
        G = jnp.real(jnp.einsum("m,mi,mj->ij", qn, Jn_l, Jn_r))
        rhs = jnp.real(jnp.einsum("m,mi,m->i", qn, Jn_l, rn)
                       + jnp.einsum("m,mi,m->i", qc, Jc_l, -u0[:m] / tau - 0.5j * Au0[:m]))
        Jb = Ju[3 * m] / tau
        rb = (u[3 * m] - u0[m]) / tau
        G = G + jnp.real(jnp.outer(jnp.conj(Jb), Jb))
        rhs = rhs + jnp.real(jnp.conj(Jb) * rb)
        return G, rhs

    eye = jnp.eye(P)

    @jit
    def step(w0, tau, reg_eps):
        reg = reg_eps ** 2 / tau ** 2

        def body(k, state):
            w, first, last = state
            G, rhs = system(w, w0, tau)
            factor = jax.scipy.linalg.cho_factor(G + 1.5 * reg * eye)
            du = jax.scipy.linalg.cho_solve(factor, -(rhs + 0.5 * reg * (w - w0)))
            n = jnp.linalg.norm(du)
            return w + du, jnp.where(k == 0, n, first), n

        w, first, last = jax.lax.fori_loop(0, GN_STEPS, body, (w0, 1.0, 1.0))
        return w, last / first

    @jit
    def fit_parts(w, target):
        zn, qn = nodes(w, w)
        zc, qc = nodes(w, target)
        zt, qt = nodes(target, target)
        J_l = jnp.conj(jac_fields(w, jnp.conj(zn))[1])
        J_r = jac_fields(w, zn)[1]
        Jc_l = jnp.conj(jac_fields(w, jnp.conj(zc))[1])
        G = jnp.real(jnp.einsum("m,mi,mj->ij", qn, J_l, J_r))
        rhs = jnp.real(jnp.einsum("m,mi,m->i", qn, J_l, u_at(w, zn)) - jnp.einsum("m,mi,m->i", qc, Jc_l, u_at(target, zc)))
        uu = jnp.real(jnp.sum(qn * jnp.conj(u_at(w, jnp.conj(zn))) * u_at(w, zn)))
        ut = jnp.real(jnp.sum(qc * jnp.conj(u_at(w, jnp.conj(zc))) * u_at(target, zc)))
        tt = jnp.real(jnp.sum(qt * jnp.conj(u_at(target, jnp.conj(zt))) * u_at(target, zt)))
        return uu - 2 * ut + tt, G, rhs

    u_real = jit(lambda w, x: u_at(w, x + 0j))
    solver.parts = dict(jac_fields=jac_fields, fields=fields, system=system, nodes=nodes)  # for profiling
    return step, fit_parts, u_real, jit(fields)


def pack(a, b, g, p, zeta, c):
    z = np.concatenate([[p, zeta], np.asarray(c, complex)])
    return np.concatenate([[a, b, g], z.real, z.imag])


def fit(s):
    _, fit_parts, _, _ = solver()
    s0 = np.sqrt(DELTA) / s
    target = pack(np.sqrt(1 / (2 * s0 ** 2) - RHO), Q0, 0.0, 0j, -0.5 * np.log(s0) + 0j, np.eye(NB)[0])
    v = pack(np.sqrt(1.0 - RHO), -3.0, 0.0, 0j, 0j, np.eye(NB)[0])  # a plain Gaussian start
    err2, G, rhs = fit_parts(v, target)
    errors, mu = [float(np.sqrt(max(err2, 0)))], 1e-3
    for k in range(500):
        d = np.diag(G)
        for _ in range(40):
            dv = np.linalg.solve(G + mu * np.diag(d + 1e-12 * np.max(d)), -rhs)
            new = fit_parts(v + dv, target)
            if new[0] < err2:
                mu = max(mu / 3, 1e-12)
                break
            mu *= 3
        else:
            break
        v = v + dv
        err2, G, rhs = new
        errors.append(float(np.sqrt(max(err2, 0))))
        if errors[-1] < 1e-10:
            break
    print(f"fit s {s:g} deg {DEG}: {len(errors) - 1} LM iterations, L2(R) error {errors[0]:.3e} -> {errors[-1]:.3e}",
          flush=True)
    os.makedirs(CACHE, exist_ok=True)
    with open(names(s, DEG), "wb") as f:
        pickle.dump({"w": np.asarray(v), "errors": errors}, f)


def run(s, n):
    step, _, u_real, _ = solver()
    with open(names(s, DEG), "rb") as f:
        fd = pickle.load(f)
    w, fit_error = np.asarray(fd["w"]), fd["errors"][-1]
    tau = T / n
    frames, ratios = [w], []
    start = time.time()
    for k in range(n):
        w_new, ratio = step(w, tau, EPS)
        w = np.asarray(w_new)
        ratios.append(float(ratio))
        if not np.all(np.isfinite(w)):
            print(f"diverged at step {k + 1} (t = {(k + 1) * tau:.3f})", flush=True)
            frames += [np.full(P, np.nan)] * (FRAMES + 1 - len(frames))
            break
        if (k + 1) % (n // FRAMES) == 0:
            frames.append(w)
        if (k + 1) % (n // 8) == 0:
            print(f"step {k + 1}, t = {(k + 1) * tau:.2f}, GN ratio {ratio:.1e}", flush=True)
    runtime = time.time() - start
    times = T / FRAMES * np.arange(FRAMES + 1)
    norm0 = np.sqrt(np.sum(WE * np.abs(exact(XE, 0.0, s)) ** 2))
    xr = np.linspace(0.0, 14.0, 7001)
    diag = {k: [] for k in ("rel_error", "boundary", "mass_right")}
    for t, fr in zip(times, frames):
        if not np.all(np.isfinite(fr)):
            for k in diag:
                diag[k].append(np.nan)
            continue
        uh = np.asarray(u_real(fr, XE))
        diag["rel_error"].append(float(np.sqrt(np.sum(WE * np.abs(uh - exact(XE, t, s)) ** 2)) / norm0))
        diag["boundary"].append(float(abs(np.asarray(u_real(fr, np.zeros(1)))[0])))
        diag["mass_right"].append(float(np.sum(np.abs(np.asarray(u_real(fr, xr))) ** 2) * (xr[1] - xr[0])))
    os.makedirs(os.path.dirname(names(s, DEG, n)), exist_ok=True)
    with open(names(s, DEG, n), "wb") as f:
        pickle.dump({"s": s, "deg": DEG, "N": n, "eps": EPS, "T": T, "fit_error": fit_error, "times": times,
                     "frames": frames, "gn_ratios": ratios, "runtime": runtime, "diag": diag, "norm0": norm0}, f)
    print(json.dumps({"s": s, "deg": DEG, "N": n, "runtime": runtime, "rel_error_T": diag["rel_error"][-1]}), flush=True)


def run_all():
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
               OMP_NUM_THREADS="1", MINI_DELTA=str(DELTA))
    log = os.path.join(OUT, "logs")
    os.makedirs(log, exist_ok=True)

    def launch(jobs, width):
        running = []
        for args, deg, name in jobs:
            while len([p for p in running if p.poll() is None]) >= width:
                time.sleep(1)
            running.append(subprocess.Popen(["caffeinate", "-i", "nice", "-n", "10", sys.executable, __file__] + args,
                                            env=dict(env, MINI_DEG=str(deg)),
                                            stdout=open(os.path.join(log, name + ".log"), "w"), stderr=subprocess.STDOUT))
        for p in running:
            p.wait()

    launch([(["fit", str(s)], d, f"fit_s{s:g}_deg{d}") for s in SS for d in DEGS if not os.path.exists(names(s, d))], JOBS)
    launch([(["run", str(s), str(n)], d, f"run_s{s:g}_deg{d}_N{n}") for n in NS[::-1] for d in DEGS[::-1] for s in SS
            if not os.path.exists(names(s, d, n))], JOBS)


def plot(parameters=True, degs=DEGS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    runs = {}
    for s in SS:
        for d in DEGS:
            for n in NS:
                if os.path.exists(names(s, d, n)):
                    with open(names(s, d, n), "rb") as f:
                        runs[s, d, n] = pickle.load(f)
    sq = np.sqrt(DELTA)
    cmap = plt.get_cmap("viridis")
    colors = {d: cmap(i / (len(DEGS) - 1) * 0.9) for i, d in enumerate(DEGS)}
    styles = {0.5: ("-", "o"), 1.0: ("--", "s"), 2.0: ("-.", "^"), 4.0: (":", "D")}
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for d in degs:
        for s in SS:
            ns = [n for n in NS if (s, d, n) in runs]
            if ns:
                ax.loglog([T / n for n in ns], [runs[s, d, n]["diag"]["rel_error"][-1] for n in ns], color=colors[d],
                          ls=styles[s][0], marker=styles[s][1], ms=4, lw=1.3, label=rf"degree {d}, $\sigma_c = {s * sq:.2f}$")
    ax.set_xlabel(r"$\tau = T / N$")
    ax.set_ylabel(r"$\|u_h(T) - u(T)\|_{L^2(x<0)} \;/\; \|u(0)\|_{L^2(x<0)}$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6, ncol=3)
    ax.set_title(rf"1D, one Gaussian packet $\times$ Hermite polynomial (local variable), wall $x = 0$, "
                 rf"$\delta = {DELTA:g}$, $T = \pi$ (after one reflection), $\varepsilon = {EPS:g}$" + "\n"
                 rf"colour: polynomial degree; line/marker: x-width at the contact $\sigma_c = s\sqrt{{\delta}}$; "
                 f"GN {GN_STEPS}, Jacobian every iteration", fontsize=9)
    fig.tight_layout()
    out = os.path.join(OUT, f"h_convergence_1d_d{DELTA:g}_eps{EPS:g}"
                       + ("" if tuple(degs) == DEGS else "_deg" + "_".join(map(str, degs))) + ".png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)
    pdir = os.path.join(OUT, "parameters")
    if not parameters:
        runs_for_parameters = {}
    else:
        runs_for_parameters = runs
    os.makedirs(pdir, exist_ok=True)
    for (s, d, n), r in runs_for_parameters.items():  # all parameters over time: a, b, g, Re/Im p, zeta; Re/Im c_n as images
        W = np.array(r["frames"])
        t = r["times"]
        nz = 2 + d + 1
        fig, axes = plt.subplots(2, 6, figsize=(17, 5.2))
        for k, nm in enumerate(["a", "b", "g"]):
            axes[0, k].plot(t, W[:, k])
            axes[0, k].set_title(nm, fontsize=9)
            axes[1, k].axis("off")
        for k, nm in enumerate(["p", "zeta"]):
            axes[0, 3 + k].plot(t, W[:, 3 + k])
            axes[0, 3 + k].set_title(f"Re {nm}", fontsize=9)
            axes[1, 3 + k].plot(t, W[:, 3 + nz + k], color="C1")
            axes[1, 3 + k].set_title(f"Im {nm}", fontsize=9)
        for row, (off, nm) in enumerate([(3 + 2, "Re c_n"), (3 + nz + 2, "Im c_n")]):
            C = W[:, off:off + d + 1]
            vm = np.nanmax(np.abs(C)) if np.any(np.isfinite(C)) else 1
            im = axes[row, 5].pcolormesh(t, np.arange(d + 1), C.T, cmap="RdBu_r", vmin=-vm, vmax=vm, shading="auto")
            axes[row, 5].set_title(f"{nm} (rows: n)", fontsize=9)
            fig.colorbar(im, ax=axes[row, 5])
        for a in axes.ravel():
            a.tick_params(labelsize=7)
            if a.has_data():
                a.axvline(np.pi / 2, color="0.6", lw=0.8, ls="--")
        fig.suptitle(rf"1D, parameters, $\sigma_c = {s * sq:.2f}$, degree {d}, N = {n}, eps = {EPS:g}", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, f"parameters_s{s:g}_deg{d}_N{n}.png"), dpi=70)
        plt.close(fig)
    print(f"{'deg':>3} {'sigma_c':>7} {'fit err':>8} | " + " ".join(f"{'N=' + str(n):>9}" for n in NS) + " | runtimes [s]")
    for d in DEGS:
        for s in SS:
            row = [runs.get((s, d, n)) for n in NS]
            fe = next((r["fit_error"] for r in row if r), np.nan)
            print(f"{d:>3} {s * sq:>7.2f} {fe:>8.1e} | "
                  + " ".join(f"{r['diag']['rel_error'][-1]:>9.3e}" if r else f"{'-':>9}" for r in row) + " | "
                  + " ".join(f"{r['runtime']:.0f}" if r else "-" for r in row))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fit":
        fit(float(sys.argv[2]))
    elif mode == "run":
        run(float(sys.argv[2]), int(sys.argv[3]))
    elif mode == "all":
        run_all()
    elif mode == "plot":
        plot()
    elif mode == "plot_quick":  # the error plot and the table only; optional: the degrees to show
        plot(parameters=False, degs=tuple(int(d) for d in sys.argv[2:]) or DEGS)
