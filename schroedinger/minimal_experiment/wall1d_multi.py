import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

# The 1D wall experiment of wall1d.py with MANY small Gaussians instead of one packet: u_0 (width sigma_0 =
# sqrt(DELTA) / s) is approximated by K packets (polynomial degree DEG, default 0: plain Gaussians), each narrower
# than u_0: the decay floor RHO = 1 / (2 h^2), h = 6 sigma_0 / (K - 1) the spacing of the start centers
# (Re alpha >= RHO: widths <= h). Levenberg-Marquardt fit of u_0 in L2(R) from the centers uniform on
# Q0 +- 3 sigma_0, Re alpha = 1.25 RHO, amplitudes 0, at rest. Then the scheme of wall1d.py for the sum of the K
# packets (all pair integrals exact, Gauss-Hermite on the shifted line of each pair), eps = 1e-2, GN 10, the
# Jacobian every iteration, T = pi; error ||u_h(T) - u(T)||_L2(x<0) / ||u(0)||_L2(x<0).
#     python wall1d_multi.py all       python wall1d_multi.py fit S K       python wall1d_multi.py run S K N
#     python wall1d_multi.py plot      python wall1d_multi.py plot_quick
os.environ.setdefault("MINI_DEG", "0")
import wall1d as W

KS = (8, 16, 32, 64)
SS = W.SS
NS = (64, 128, 256, 512, 1024, 2048, 4096)  # ascending: the cheap runs first
EPS, T, FRAMES = 1e-2, W.T, W.FRAMES
JOBS = int(os.environ.get("MINI_JOBS", 4))
# MINI_BORDER=1: in addition, packets of amplitude 0 in front of the wall (added after the fit of u_0): at
# x = -1.5, -1.35, ..., -0.15, each with the incoming and the reflected wave number +-4 / DELTA (the momentum of the
# packet center at the contact), Re alpha = 1.25 RHO (as the start of the fit)
BORDER = os.environ.get("MINI_BORDER", "0") == "1"
BORDER_X = np.arange(1, 11) * -0.15
N_EXTRA = 2 * len(BORDER_X) if BORDER else 0
TAG = "_border" if BORDER else ""
OUT = os.path.join(W.HERE, "wall1d", "plots", "multi")
CACHE = os.path.join(W.CACHE, "multi")


def spacing(s, k):
    return 6 * np.sqrt(W.DELTA) / s / (k - 1)


def names(s, k, n=None):
    base = f"d{W.DELTA:g}_s{s:g}_K{k}_deg{W.DEG}"
    return os.path.join(CACHE, "fit_" + base + ".pickle") if n is None else \
        os.path.join(CACHE, "runs", f"{base}{TAG}_N{n}_eps{EPS:g}.pickle")


def solver(s, k, extra=0):
    # k packets for u_0 (they set RHO), extra further packets
    import jax
    from jax import jit, vmap, numpy as jnp
    jax.config.update("jax_enable_x64", True)
    W.RHO = 1 / (2 * spacing(s, k) ** 2)  # read by the packet routines of wall1d at trace time
    k = k + extra
    W.solver()
    parts = W.solver.parts
    jac_fields, fields, nodes = parts["jac_fields"], parts["fields"], parts["nodes"]
    P, M = W.P, W.M_NODES
    pair_nodes = vmap(vmap(nodes, (None, 0)), (0, None))  # (K, K', M): f = packet j of the first, g = i of the second
    zero = jnp.zeros((k, 1)) + 0j

    def system(Wn, W0, tau):
        zn, qn = pair_nodes(Wn, Wn)
        zc, qc = pair_nodes(Wn, W0)
        # left factors: packet j at conj(z) of its pairs (j, i) (new-new and new-old)
        Zl = jnp.concatenate([jnp.conj(zn), jnp.conj(zc)], axis=1).reshape(k, 2 * k * M)
        _, Jul, _, JAl = vmap(jac_fields)(Wn, Zl)
        Jl = jnp.conj(Jul / tau - 0.5j * JAl).reshape(k, 2, k, M, P)
        # right factors: packet i at z of the pairs (j, i), and u(0)
        Zr = jnp.concatenate([jnp.transpose(zn, (1, 0, 2)).reshape(k, k * M), zero], axis=1)
        ur, Jur, Aur, JAr = vmap(jac_fields)(Wn, Zr)
        rr = (ur / tau - 0.5j * Aur)[:, :k * M].reshape(k, k, M)  # (i, j, m)
        Jr = (Jur / tau - 0.5j * JAr)[:, :k * M].reshape(k, k, M, P)
        Zo = jnp.concatenate([jnp.transpose(zc, (1, 0, 2)).reshape(k, k * M), zero], axis=1)
        uo, Auo = vmap(fields)(W0, Zo)
        ro = (-uo / tau - 0.5j * Auo)[:, :k * M].reshape(k, k, M)
        G = jnp.real(jnp.einsum("jim,jima,ijmb->jaib", qn, Jl[:, 0], Jr)).reshape(k * P, k * P)
        rhs = jnp.real(jnp.einsum("jim,jima,ijm->ja", qn, Jl[:, 0], rr)
                       + jnp.einsum("jim,jima,ijm->ja", qc, Jl[:, 1], ro)).ravel()
        Jb = (Jur[:, -1] / tau).ravel()
        rb = (ur[:, -1].sum() - uo[:, -1].sum()) / tau
        G = G + jnp.real(jnp.outer(jnp.conj(Jb), Jb))
        rhs = rhs + jnp.real(jnp.conj(Jb) * rb)
        return G, rhs

    eye = jnp.eye(k * P)

    @jit
    def step(w0, tau, reg_eps):
        reg = reg_eps ** 2 / tau ** 2
        W0 = w0.reshape(k, P)

        def body(it, state):
            w, first, last = state
            G, rhs = system(w.reshape(k, P), W0, tau)
            factor = jax.scipy.linalg.cho_factor(G + 1.5 * reg * eye)
            du = jax.scipy.linalg.cho_solve(factor, -(rhs + 0.5 * reg * (w - w0)))
            nrm = jnp.linalg.norm(du)
            return w + du, jnp.where(it == 0, nrm, first), nrm

        w, first, last = jax.lax.fori_loop(0, W.GN_STEPS, body, (w0, 1.0, 1.0))
        return w, last / first

    @jit
    def fit_parts(w, target):
        Wn = w.reshape(k, P)
        zn, qn = pair_nodes(Wn, Wn)
        zt, qt = vmap(lambda wj: nodes(wj, target, None, 0.0))(Wn)  # (K, M); the target u_0 with rho 0
        Zl = jnp.concatenate([jnp.conj(zn).reshape(k, k * M), jnp.conj(zt)], axis=1)
        ul, Jl, _, _ = vmap(jac_fields)(Wn, Zl)
        ul, Jl = jnp.conj(ul), jnp.conj(Jl)
        ur, Jr, _, _ = vmap(jac_fields)(Wn, jnp.transpose(zn, (1, 0, 2)).reshape(k, k * M))
        ut = vmap(lambda z: fields(target, z, 0.0)[0])(zt)
        ulk, Jlk = ul[:, :k * M].reshape(k, k, M), Jl[:, :k * M].reshape(k, k, M, P)
        urk, Jrk = ur.reshape(k, k, M), Jr.reshape(k, k, M, P)
        G = jnp.real(jnp.einsum("jim,jima,ijmb->jaib", qn, Jlk, Jrk)).reshape(k * P, k * P)
        rhs = jnp.real(jnp.einsum("jim,jima,ijm->ja", qn, Jlk, urk)
                       - jnp.einsum("jm,jma,jm->ja", qt, Jl[:, k * M:], ut)).ravel()
        uu = jnp.real(jnp.einsum("jim,jim,ijm->", qn, ulk, urk))
        ut_ = jnp.real(jnp.einsum("jm,jm,jm->", qt, ul[:, k * M:], ut))
        z1, q1 = nodes(target, target, 0.0, 0.0)
        tt = jnp.real(jnp.sum(q1 * jnp.conj(fields(target, jnp.conj(z1), 0.0)[0]) * fields(target, z1, 0.0)[0]))
        return uu - 2 * ut_ + tt, G, rhs

    solver.system = system  # for checks
    u_one = vmap(lambda w, x: fields(w, x + 0j)[0], (0, None))
    u_real = jit(lambda w, x: u_one(w.reshape(k, P), x).sum(axis=0))
    return step, fit_parts, u_real


def fit(s, k):
    _, fit_parts, _ = solver(s, k)
    s0 = np.sqrt(W.DELTA) / s
    target = W.pack(np.sqrt(1 / (2 * s0 ** 2)), W.Q0, 0.0, 0j, -0.5 * np.log(s0) + 0j, np.eye(W.NB)[0])  # rho 0
    centers = W.Q0 + np.linspace(-3, 3, k) * s0
    v = np.concatenate([W.pack(np.sqrt(0.25 * W.RHO), c, 0.0, 0j, 0j, np.zeros(W.NB)) for c in centers])
    err2, G, rhs = fit_parts(v, target)
    errors, mu = [float(np.sqrt(max(err2, 0)))], 1e-3
    for it in range(500):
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
    print(f"fit s {s:g} K {k} deg {W.DEG} rho {W.RHO:.4g}: {len(errors) - 1} LM iterations, L2(R) error "
          f"{errors[0]:.3e} -> {errors[-1]:.3e}", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    with open(names(s, k), "wb") as f:
        pickle.dump({"w": np.asarray(v), "errors": errors, "rho": W.RHO}, f)


def run(s, k, n):
    step, _, u_real = solver(s, k, N_EXTRA)
    with open(names(s, k), "rb") as f:
        fd = pickle.load(f)
    w, fit_error = np.asarray(fd["w"]), fd["errors"][-1]
    if BORDER:
        a0 = np.sqrt(0.25 * W.RHO)
        w = np.concatenate([w] + [W.pack(a0, x, 0.0, sign * 4j / W.DELTA, 0j, np.zeros(W.NB))
                                  for x in BORDER_X for sign in (1, -1)])
    tau = T / n
    frames, ratios = [w], []
    start = time.time()
    for it in range(n):
        w_new, ratio = step(w, tau, EPS)
        w = np.asarray(w_new)
        ratios.append(float(ratio))
        if not np.all(np.isfinite(w)):
            print(f"diverged at step {it + 1} (t = {(it + 1) * tau:.3f})", flush=True)
            frames += [np.full(w.size, np.nan)] * (FRAMES + 1 - len(frames))
            break
        if (it + 1) % (n // FRAMES) == 0:
            frames.append(w)
        if (it + 1) % (n // 8) == 0:
            print(f"step {it + 1}, t = {(it + 1) * tau:.2f}, GN ratio {ratio:.1e}", flush=True)
    runtime = time.time() - start
    times = T / FRAMES * np.arange(FRAMES + 1)
    norm0 = np.sqrt(np.sum(W.WE * np.abs(W.exact(W.XE, 0.0, s)) ** 2))
    xr = np.linspace(0.0, 14.0, 7001)
    diag = {key: [] for key in ("rel_error", "boundary", "mass_right")}
    for t, fr in zip(times, frames):
        if not np.all(np.isfinite(fr)):
            for key in diag:
                diag[key].append(np.nan)
            continue
        uh = np.asarray(u_real(fr, W.XE))
        diag["rel_error"].append(float(np.sqrt(np.sum(W.WE * np.abs(uh - W.exact(W.XE, t, s)) ** 2)) / norm0))
        diag["boundary"].append(float(abs(np.asarray(u_real(fr, np.zeros(1)))[0])))
        diag["mass_right"].append(float(np.sum(np.abs(np.asarray(u_real(fr, xr))) ** 2) * (xr[1] - xr[0])))
    os.makedirs(os.path.dirname(names(s, k, n)), exist_ok=True)
    with open(names(s, k, n), "wb") as f:
        pickle.dump({"s": s, "K": k, "deg": W.DEG, "rho": W.RHO, "N": n, "eps": EPS, "T": T, "fit_error": fit_error,
                     "times": times, "frames": frames, "gn_ratios": ratios, "runtime": runtime, "diag": diag,
                     "norm0": norm0, "P": W.P, "n_packets": k + N_EXTRA, "border": BORDER}, f)
    print(json.dumps({"s": s, "K": k, "N": n, "runtime": runtime, "rel_error_T": diag["rel_error"][-1]}), flush=True)


def run_all():
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
               OMP_NUM_THREADS="1")
    log = os.path.join(OUT, "logs")
    os.makedirs(log, exist_ok=True)

    def launch(jobs):
        running = []
        for args, name in jobs:
            while len([p for p in running if p.poll() is None]) >= JOBS:
                time.sleep(1)
            running.append(subprocess.Popen(["caffeinate", "-i", "nice", "-n", "10", sys.executable, __file__] + args,
                                            env=env, stdout=open(os.path.join(log, name + ".log"), "w"),
                                            stderr=subprocess.STDOUT))
        for p in running:
            p.wait()

    launch([(["fit", str(s), str(k)], f"fit_s{s:g}_K{k}") for s in SS for k in KS if not os.path.exists(names(s, k))])
    launch([(["run", str(s), str(k), str(n)], f"run_s{s:g}_K{k}{TAG}_N{n}") for n in NS for k in KS for s in SS
            if not os.path.exists(names(s, k, n))])


def plot(parameters=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    runs = {}
    for s in SS:
        for k in KS:
            for n in NS:
                if os.path.exists(names(s, k, n)):
                    with open(names(s, k, n), "rb") as f:
                        runs[s, k, n] = pickle.load(f)
    sq = np.sqrt(W.DELTA)
    cmap = plt.get_cmap("viridis")
    colors = {k: cmap(i / (len(KS) - 1) * 0.9) for i, k in enumerate(KS)}
    styles = {0.5: ("-", "o"), 1.0: ("--", "s"), 2.0: ("-.", "^"), 4.0: (":", "D")}
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for k in KS:
        crossed = False
        for s in SS:
            ns = [n for n in NS if (s, k, n) in runs and np.isfinite(runs[s, k, n]["diag"]["rel_error"][-1])]
            if ns:
                ax.loglog([T / n for n in ns], [runs[s, k, n]["diag"]["rel_error"][-1] for n in ns], color=colors[k],
                          ls=styles[s][0], marker=styles[s][1], ms=4, lw=1.3, label=rf"K = {k}, $\sigma_c = {s * sq:.2f}$")
            div = [n for n in NS if (s, k, n) in runs and not np.isfinite(runs[s, k, n]["diag"]["rel_error"][-1])]
            if div:
                ax.plot([T / n for n in div], [10.0] * len(div), ls="none", marker="x", color=colors[k], ms=5,
                        label=None if crossed else f"K = {k}: diverged before T (any $\\sigma_c$)")
                crossed = True
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(T / NS[-1] / 1.5, T / NS[0] * 1.5)
    ax.set_ylim(1e-4, 30)
    ax.set_xlabel(r"$\tau = T / N$")
    ax.set_ylabel(r"$\|u_h(T) - u(T)\|_{L^2(x<0)} \;/\; \|u(0)\|_{L^2(x<0)}$")
    ax.grid(True, which="both", alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=6, ncol=2)
    ax.set_title(rf"1D, K Gaussians (degree {W.DEG}, widths $\leq$ spacing $h = 6\sigma_0/(K-1)$)"
                 + (f" + {N_EXTRA} at the wall (amplitude 0)" if BORDER else "") + rf", wall $x = 0$, "
                 rf""
                 rf"$\delta = {W.DELTA:g}$, $T = \pi$, $\varepsilon = {EPS:g}$" + "\n"
                 rf"colour: K; line/marker: $\sigma_c = s\sqrt{{\delta}}$; x at 10: diverged before T; "
                 f"GN {W.GN_STEPS}, Jacobian every iteration", fontsize=9)
    fig.tight_layout()
    out = os.path.join(OUT, f"h_convergence_1d_multi{TAG}_d{W.DELTA:g}_eps{EPS:g}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)
    if parameters:
        pdir = os.path.join(OUT, "parameters")
        os.makedirs(pdir, exist_ok=True)
        for (s, k, n), r in runs.items():  # all parameters of all packets over time (Re / Im)
            P = r["P"]
            nz = (P - 3) // 2
            kt = r.get("n_packets", k)
            A = np.array(r["frames"]).reshape(len(r["frames"]), kt, P)
            t = r["times"]
            labels = ["a", "b", "g"] + [f"Re {x}" for x in ["p", "zeta"] + [f"c_{i}" for i in range(nz - 2)]] + \
                     [f"Im {x}" for x in ["p", "zeta"] + [f"c_{i}" for i in range(nz - 2)]]
            fig, axes = plt.subplots(2, (P + 1) // 2, figsize=(2.6 * ((P + 1) // 2), 5.2), squeeze=False)
            for i, lab in enumerate(labels):
                a = axes.ravel()[i]
                a.plot(t, A[:, :, i], lw=0.7)
                a.set_title(lab, fontsize=8)
                a.axvline(np.pi / 2, color="0.6", lw=0.8, ls="--")
                a.tick_params(labelsize=6)
            for a in axes.ravel()[P:]:
                a.axis("off")
            fig.suptitle(rf"1D, all {kt} packets ({k} for u_0), $\sigma_c = {s * sq:.2f}$, N = {n}, eps = {EPS:g}", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(pdir, f"parameters_s{s:g}_K{k}{TAG}_N{n}_eps{EPS:g}.png"), dpi=70)
            plt.close(fig)
    print(f"{'K':>3} {'sigma_c':>7} {'rho':>8} {'fit err':>8} | " + " ".join(f"{'N=' + str(n):>9}" for n in NS)
          + " | runtimes [s]")
    for k in KS:
        for s in SS:
            row = [runs.get((s, k, n)) for n in NS]
            fe = next((r["fit_error"] for r in row if r), np.nan)
            rho = next((r["rho"] for r in row if r), np.nan)
            print(f"{k:>3} {s * sq:>7.2f} {rho:>8.3g} {fe:>8.1e} | "
                  + " ".join(f"{r['diag']['rel_error'][-1]:>9.3e}" if r else f"{'-':>9}" for r in row) + " | "
                  + " ".join(f"{r['runtime']:.0f}" if r else "-" for r in row))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fit":
        fit(float(sys.argv[2]), int(sys.argv[3]))
    elif mode == "run":
        run(float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "all":
        run_all()
    elif mode == "plot":
        plot()
    elif mode == "plot_quick":
        plot(parameters=False)
