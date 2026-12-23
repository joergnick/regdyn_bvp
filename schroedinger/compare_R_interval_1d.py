import json
import os
import subprocess
import sys

import numpy as np

# 1D comparison: the volume residual of the scheme integrated over Omega = (-2, 2) vs over (practically) R.
# Problem, ansatz and scheme of schroedinger_1d_study.py: i u_t = -u_xx on Omega, u(+-2) = 0, Gaussian packet
# (sigma 0.5, k = 4) at x = -0.5, reflected at x = 2 at t ~ 0.31, T = 0.5; 10 Gaussians x polynomial of degree 10
# (ANSATZ, default gauss_cpoly_K10_deg10: polynomials in x - b_j; gauss_poly_K10_deg10: in x, the first run, whose
# Gram matrix overflows Cholesky for packets near |x| = 12)
# (LM fit of u_0: on Omega for "Omega" (the cached fit of the study), on (-12, 12) for "R"); boundary terms at x = +-2 in both; theta = 1/2, GN 10,
# damping 1, Jacobian every iteration. The only difference: the Gauss-Legendre rule of the volume residual
#     "Omega": 16 panels x 8 nodes on (-2, 2)        "R": 96 panels x 8 nodes on (-12, 12)
# Error: L2(Omega) against the exact solution (images), as in the study; also the mass of u_h outside Omega.
#     python compare_R_interval_1d.py all       python compare_R_interval_1d.py run DOMAIN EPS N
#     python compare_R_interval_1d.py plot
HERE = os.path.dirname(os.path.abspath(__file__))
ANSATZ = os.environ.get("ANSATZ", "gauss_cpoly_K10_deg10")
OUT = os.path.join(HERE, "1d_plots", "compare_R_interval" + ("" if ANSATZ == "gauss_poly_K10_deg10" else f"_{ANSATZ}"))
RESULTS = os.path.join(OUT, "results.jsonl")
QUADS = {"Omega": (16, 8, -2.0, 2.0), "R_free": (96, 8, -12.0, 12.0), "R_images": (96, 8, -12.0, 12.0)}
# the u_0 fits on (-12, 12): the node density of the Omega fit (X_REF: 32 panels x 8 nodes per unit length); on the
# coarser rule of the scheme the free fit hid a narrow spike (alpha ~ 1e3) between the nodes at x ~ -2
QUAD_FIT = (768, 8, -12.0, 12.0)
EPSS = (1e-3, 1e-4)
NS = (320, 640, 1280)
N_FRAMES = 20


def patched_study():
    import schroedinger_1d_study as S
    base = S.gauss_legendre

    def gauss_legendre(n_panels, n_nodes, lo=None, hi=None):
        # composite Gauss-Legendre rule on (lo, hi) (default Omega)
        if lo is None:
            return base(n_panels, n_nodes)
        t, w = np.polynomial.legendre.leggauss(n_nodes)
        edges = np.linspace(lo, hi, n_panels + 1)
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
        return S.jnp.array((mid[:, None] + half[:, None] * t).ravel()), S.jnp.array((half[:, None] * w).ravel())

    S.gauss_legendre = gauss_legendre
    return S


def fit_R(S, ansatz, kind, steps=4000):
    # Levenberg-Marquardt (as fit_initial_condition of the study) for ||u(q) - v||^2 on (-12, 12) + |u(q)(+-2)|^2,
    # same start; the extension v of u_0 to R: "free": the free initial Gaussian (differs from u_0 on Omega by the
    # image at x = -2: 3.1e-3 in L2(Omega)); "images": the exact solution at t = 0 with all images (the odd extension,
    # = u_0 on Omega)
    import jax
    from jax import jit, numpy as jnp
    file = os.path.join(S.CACHE, f"fit1d_R12{kind}_{ansatz.name}_rho{S.RHO}_x{S.X0}_k{S.K_MOMENTUM}_s{S.SIGMA}_seed0"
                                  f"{'' if ansatz.kind == 'poly' else f'_q{QUAD_FIT[0]}'}.npy")
    if os.path.exists(file):
        return jnp.array(np.load(file))
    x, w = S.gauss_legendre(*(QUADS["R_free"] if ansatz.kind == "poly" else QUAD_FIT))
    target = S.free_gaussian(x, 0.0) if kind == "free" else S.exact(x, 0.0)
    sw = jnp.sqrt(w)

    def residual(q):
        r = jnp.concatenate([sw * (ansatz.u(q, x) - target), ansatz.u(q, S.X_BORDER)])
        return jnp.concatenate([r.real, r.imag])

    @jit
    def proposal(q, mu):
        J = jax.jacfwd(residual)(q)
        return q - jnp.linalg.solve(J.T @ J + mu * jnp.eye(q.shape[0]), J.T @ residual(q))

    loss = jit(lambda q: jnp.sum(residual(q) ** 2))
    q, mu = ansatz.initial_guess(0), 1.0
    if kind == "images":  # the start centers equidistant on (-12, 12) (the study's rule, on the integration interval)
        K, L = ansatz.K, QUADS["R_free"][3]
        h = 2 * L / K
        q = q.at[K:2 * K].set(jnp.array(np.linspace(-L + h / 2, L - h / 2, K)))
    current = loss(q)
    for k in range(steps):
        q_new = proposal(q, mu)
        new = loss(q_new)
        if new < current:
            q, current, mu = q_new, new, max(mu / 3, 1e-12)
        else:
            mu = min(mu * 4, 1e8)
    xf = jnp.linspace(-12.0, 12.0, 240001)  # check between the nodes
    vf = S.free_gaussian(xf, 0.0) if kind == "free" else S.exact(xf, 0.0)
    fine = float(jnp.sqrt(jnp.sum(jnp.abs(ansatz.u(q, xf) - vf) ** 2) * (xf[1] - xf[0])))
    print(f"fit on (-12, 12), {kind}: error {np.sqrt(current):.3e} (fine grid {fine:.3e})", flush=True)
    np.save(file, np.asarray(q))
    return q


def run(domain, eps, n):
    S = patched_study()
    import jax
    if domain != "Omega":  # the initial value: a fit on (-12, 12) (the cached fit on Omega has mass 24 outside)
        ansatz_R = S.make_ansatz(ANSATZ)
        q_R = fit_R(S, ansatz_R, domain[2:])
        S.fit_initial_condition = lambda ansatz, verbose=False: q_R
    r = S.run(ANSATZ, eps, n, gauss_steps=10, damping=1.0, recompute_jacobian=True, quad=QUADS[domain],
              n_frames=N_FRAMES)
    ansatz = S.make_ansatz(ANSATZ)
    u = jax.jit(ansatz.u)
    xo = np.concatenate([np.linspace(-12, -2, 4001), np.linspace(2, 12, 4001)])
    h = xo[1] - xo[0]
    outside, edge = [], []
    for p in r["frames"]:
        p = np.asarray(p)
        if np.all(np.isfinite(p)):
            v = np.asarray(u(S.jnp.array(p), S.jnp.array(xo)))
            outside.append(float(np.sum(np.abs(v) ** 2) * h))
            edge.append(float(np.abs(np.asarray(u(S.jnp.array(p), S.jnp.array([-12.0, 12.0])))).max()))
        else:
            outside.append(float("nan"))
            edge.append(float("nan"))
    r.update(domain=domain, quad=list(QUADS[domain]), mass_outside=outside, abs_at_pm12=edge)
    os.makedirs(OUT, exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps({k: r[k] for k in ("domain", "eps", "N", "ok", "runtime")} | {"error_T": r["error"][-1]}), flush=True)


def run_all():
    import time
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
               OMP_NUM_THREADS="1")
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    jobs = [(d, e, n) for n in NS for e in EPSS for d in QUADS]
    running = []
    for d, e, n in jobs:
        while len([p for p in running if p.poll() is None]) >= 4:
            time.sleep(1)
        log = open(os.path.join(OUT, "logs", f"{d}_eps{e:g}_N{n}.log"), "w")
        running.append(subprocess.Popen(["caffeinate", "-i", "nice", "-n", "10", sys.executable, __file__, "run", d,
                                         str(e), str(n)], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=HERE))
    for p in running:
        p.wait()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = {}
    for line in open(RESULTS):
        r = json.loads(line)
        runs[r["domain"], r["eps"], r["N"]] = r
    styles = {"Omega": ("C0", "-"), "R_free": ("C3", "--"), "R_images": ("C2", "-.")}
    markers = {1e-3: "o", 1e-4: "s"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for d in QUADS:
        for e in EPSS:
            ok = [n for n in NS if (d, e, n) in runs and runs[d, e, n]["ok"]]
            lab = {"Omega": "Omega", "R_free": "R, u_0 free", "R_images": "R, u_0 with images"}[d] + f", eps = {e:g}"
            axes[0].loglog([0.5 / n for n in ok], [runs[d, e, n]["error"][-1] for n in ok], color=styles[d][0],
                           ls=styles[d][1], marker=markers[e], mfc="none", label=lab)
            bad = [n for n in NS if (d, e, n) in runs and not runs[d, e, n]["ok"]]
            axes[0].plot([0.5 / n for n in bad], [3.0] * len(bad), ls="none", marker=markers[e], color=styles[d][0],
                         label=f"{lab}: diverged" if bad else None)
            n = max(ok) if ok else None
            if n:
                r = runs[d, e, n]
                axes[1].semilogy(r["t"], r["error"], color=styles[d][0], ls=styles[d][1], marker=markers[e], ms=4,
                                 mfc="none", label=f"{lab}, N = {n}")
                axes[2].semilogy(r["t"], np.maximum(r["mass_outside"], 1e-16), color=styles[d][0], ls=styles[d][1],
                                 marker=markers[e], ms=4, mfc="none", label=f"{lab}, N = {n}")
    axes[0].set(xlabel="time step tau", ylabel="L2(Omega) error at T = 0.5", title="error at T (markers at 3: diverged)")
    axes[1].set(xlabel="t", ylabel="L2(Omega) error", title="error over time (finest N that reached T)")
    axes[2].set(xlabel="t", ylabel="mass of u_h outside Omega", title="mass outside Omega")
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    for ax in axes[1:]:
        ax.axvline(2.5 / 8, color="0.6", ls=":", lw=1)
    fig.suptitle(f"1D, i u_t = -u_xx, Dirichlet at x = +-2, {ANSATZ}: "
                 "volume residual integrated over Omega vs R\ntheta = 1/2, GN 10, damping 1, Jacobian every "
                 "iteration; boundary terms at +-2 in both; dotted: wall contact of the packet center", fontsize=10)
    fig.tight_layout()
    out = os.path.join(OUT, "compare_R_vs_Omega.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)
    # all parameters over time (Re / Im), per run
    import schroedinger_1d_study as S
    ans = S.make_ansatz(ANSATZ)
    K, nc = ans.K, ans.n_coef
    for (d, e, n), r in runs.items():
        F = np.array(r["frames"])
        t = r["t"]
        a, b = F[:, :K], F[:, K:2 * K]
        w = F[:, 2 * K:2 * K + ans.n_complex] + 1j * F[:, 2 * K + ans.n_complex:]
        p, z, c = w[:, :K], w[:, K:2 * K], w[:, 2 * K:].reshape(len(t), K, nc)
        fig, axes = plt.subplots(2, 5, figsize=(20, 7))
        for ax, (y, name) in zip(axes[0], [(a, "a"), (b, "b"), (p.real, "Re p"), (p.imag, "Im p"), (z.real, "Re zeta")]):
            ax.plot(t, y)
            ax.set_title(name)
        axes[1, 0].plot(t, z.imag)
        axes[1, 0].set_title("Im zeta")
        for ax, (y, name) in zip(axes[1, 1:3], [(c.real, "Re c"), (c.imag, "Im c")]):
            vm = np.nanmax(np.abs(y)) if np.any(np.isfinite(y)) else 1
            im = ax.pcolormesh(t, np.arange(K * nc), y.reshape(len(t), -1).T, cmap="RdBu_r", vmin=-vm, vmax=vm,
                               shading="auto")
            ax.set_title(f"{name} (rows: packet x degree 0..{nc - 1})")
            fig.colorbar(im, ax=ax)
        axes[1, 3].semilogy(t, np.maximum(r["mass_outside"], 1e-16))
        axes[1, 3].set_title("mass outside Omega")
        axes[1, 4].semilogy(t, r["error"])
        axes[1, 4].set_title("L2(Omega) error")
        fig.suptitle(f"parameters of all 10 packets, residual over {d}, eps = {e:g}, N = {n}")
        fig.tight_layout()
        os.makedirs(os.path.join(OUT, "parameters"), exist_ok=True)
        fig.savefig(os.path.join(OUT, "parameters", f"parameters_{d}_eps{e:g}_N{n}.png"), dpi=70)
        plt.close(fig)
    print(f"{'domain':>6} {'eps':>6} {'N':>5} | {'ok':>5} {'err t=0.25':>10} {'err T':>9} | {'mass out T':>10} "
          f"{'|u|(+-12) max':>13} | runtime")
    for (d, e, n), r in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        print(f"{d:>6} {e:>6g} {n:>5} | {str(r['ok']):>5} {r['error'][N_FRAMES // 2]:>10.3e} {r['error'][-1]:>9.3e} | "
              f"{r['mass_outside'][-1]:>10.2e} {np.nanmax(r['abs_at_pm12']):>13.1e} | {r['runtime']:.0f} s")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        run(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    elif mode == "all":
        run_all()
    elif mode == "plot":
        plot()
