import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

# One Gaussian wave packet (times Chebyshev polynomials of total degree DEG) for the complete wall x >= 0 (problem.py,
# GEOMETRY "wall"): how well does it keep u = 0 on x = 0 when it is narrow / wide at the wall contact?
# u_0 = Gaussian at rest at Q0 = (-4, 0), sigma_y = 1.5, width sigma_0 = sqrt(DELTA) / s in x (s = 1: the coherent
# state). In the oscillator the x-width at t = pi / 2 (the center at the wall) is DELTA / sigma_0 = s sqrt(DELTA):
# s < 1 narrow, s > 1 wide at the contact. Exact solution in x < 0: u_free - u_free(-x) (exact_free_s: the Gaussian
# of the oscillator, A' = -A^2 - 1).
# The packet: a damped Gauss-Newton (Levenberg-Marquardt) fit to u_0 in L2(R^2) from a generic start, then the time
# integrator of gauss_packets.py (GN 10, the Jacobian every iteration) from t = 0 to T = 3.
#     python single_packet_wall.py all            fits and runs of all (s, DEG, eps), in parallel
#     python single_packet_wall.py fit S DEG      python single_packet_wall.py run S DEG EPS N
#     python single_packet_wall.py plot
os.environ.setdefault("MINI_GEOMETRY", "wall")
os.environ.setdefault("MINI_DELTA", "0.5")
os.environ.setdefault("MINI_GN", "10")
os.environ.setdefault("MINI_RECOMPUTE", "1")
T = 3.0
SS = (0.5, 1.0, 2.0, 4.0)
DEGS = (0, 1, 2)
EPSS = (0.01, 0.001)
N = 3000
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "wall", "plots", "single_packet")
SNAP_T = (0.0, 1.2, 1.4, np.pi / 2, 1.8, 2.2, 3.0)


def fit_name(s, deg):
    return f"single_wall_d{os.environ['MINI_DELTA']}_s{s:g}_deg{deg}"


def run_file(s, deg, eps, n, cache):
    return os.path.join(cache, "runs", "single_wall", f"d{os.environ['MINI_DELTA']}_s{s:g}_deg{deg}_N{n}_eps{eps:g}.pickle")


def exact_free_s(x, y, t, s):
    # the solution without walls for sigma_0 = sqrt(DELTA) / s: (pi sigma_0^2)^(-1/4) Z^(-1/2)
    # exp(i / DELTA (A (x - q)^2 / 2 + p (x - q) + p q / 2)), Z = cos t + A_0 sin t, A = Z' / Z, A_0 = i DELTA / sigma_0^2
    # (OMEGA = 1; Im Z >= 0 for t < pi: principal root), times the free Gaussian in y
    import problem
    d = problem.DELTA
    s0 = np.sqrt(d) / s
    A0 = 1j * d / s0 ** 2
    Z = np.cos(t) + A0 * np.sin(t)
    A = (-np.sin(t) + A0 * np.cos(t)) / Z
    q, p = problem.Q0[0] * np.cos(t), -problem.Q0[0] * np.sin(t)
    X = (np.pi * s0 ** 2) ** -0.25 / np.sqrt(Z) * np.exp(1j / d * (A / 2 * (x - q) ** 2 + p * (x - q) + p * q / 2))
    sy = problem.SIGMA_Y
    s2 = sy ** 2 * (1 + 1j * d * t / sy ** 2)
    return X * (np.pi * sy ** 2) ** -0.25 * np.sqrt(sy ** 2 / s2) * np.exp(-(y - problem.Q0[1]) ** 2 / (2 * s2))


def exact_wall_s(x, y, t, s):
    return exact_free_s(x, y, t, s) - exact_free_s(-x, y, t, s)


def fit(s, deg):
    import jax
    from jax import jit, vmap, numpy as jnp
    import problem
    import gauss_packets as g
    P = g.P_PACKET
    s0 = np.sqrt(problem.DELTA) / s
    alpha = np.array([1 / (2 * s0 ** 2), 1 / (2 * problem.SIGMA_Y ** 2)])
    log_amp = -0.25 * np.log(np.pi * s0 ** 2) - 0.25 * np.log(np.pi * problem.SIGMA_Y ** 2)
    # the target u_0 (only for the closed-form L2 error) and the generic start of the fit
    target = jnp.array(g.pack_packet(np.sqrt(alpha - g.RHO), [problem.Q0[0] - g.CX, problem.Q0[1]], [0.0, 0.0],
                                     [0j, 0j], log_amp, np.eye(g.NB)[0]))
    v = jnp.array(g.pack_packet([np.sqrt(1.0 - g.RHO)] * 2, [-3.0 - g.CX, 0.5], [0.0, 0.0], [0j, 0j], 0.0,
                                np.eye(g.NB)[0]))
    rhos = np.full(1, g.RHO)

    @jit
    def parts(v):
        U, _, dU, _, qx, qy = vmap(g.tangents)(v.reshape(1, P), rhos)
        qxt, qyt = g.exponents(target, g.RHO)
        e = (jnp.concatenate([qx, qxt[None]]), jnp.concatenate([qy, qyt[None]]))
        Hx, Hy = g.hankel_r2(*g.pair_form(e[0], e[0])), g.hankel_r2(*g.pair_form(e[1], e[1]))
        F = jnp.concatenate([U[:, None], -g.polynomial(target)[None, None]])
        err2 = g.re_separable(F, F, Hx, Hy).sum()
        G = g.re_separable(dU, dU, Hx[:1, :1], Hy[:1, :1]).reshape(P, P)
        rhs = g.re_separable(dU, F, Hx[:1], Hy[:1]).sum(axis=(2, 3)).ravel()
        return err2, G, rhs

    err2, G, rhs = parts(v)
    errors, mu = [float(np.sqrt(max(err2, 0)))], 1e-3
    for k in range(500):
        d = jnp.diag(G)
        for _ in range(40):
            dv = jnp.linalg.solve(G + mu * jnp.diag(d + 1e-12 * jnp.max(d)), -rhs)
            new = parts(v + dv)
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
    print(f"fit s {s:g} deg {deg}: {len(errors) - 1} LM iterations, L2(R^2) error {errors[0]:.3e} -> {errors[-1]:.3e}",
          flush=True)
    with open(os.path.join(problem.CACHE, fit_name(s, deg) + ".pickle"), "wb") as f:
        pickle.dump({"iterates": [np.asarray(v)], "errors": errors}, f)


def run(s, deg, eps, n):
    os.environ["MINI_INIT"] = fit_name(s, deg)
    import problem
    import gauss_packets as g
    with open(os.path.join(problem.CACHE, fit_name(s, deg) + ".pickle"), "rb") as f:
        fit_error = pickle.load(f)["errors"][-1]
    assert g.K_MAX == 1
    frames, ratios, runtime = g.run(eps, n, T)
    times = problem.T0 + g.FRAME_DT * np.arange(len(frames))
    # diagnostics per frame: ||u_h||_L2(x = 0) (whole line), ||u_h||_L2(x<0), ||u_h||_L2(x>0), ||u_h - u||_L2(x<0)
    yb = np.linspace(-10, 10, 2001)
    hb = yb[1] - yb[0]
    h = 0.025
    gx, gy = np.arange(-9.0, 4.0 + h / 2, h), np.arange(-8.0, 8.0 + h / 2, h)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()])
    left = X < 0
    hs = 0.05
    sx, sy = np.arange(-6.0, 2.0 + hs / 2, hs), np.arange(-4.0, 4.0 + hs / 2, hs)
    SX, SY = np.meshgrid(sx, sy, indexing="ij")
    diag = {k: [] for k in ("boundary", "boundary_exact_free", "norm_left", "norm_right", "error")}
    snaps = {}
    for t, fr in zip(times, frames):
        if not np.all(np.isfinite(fr)):
            for k in diag:
                diag[k].append(np.nan)
            continue
        ub = g.evaluate(fr, np.stack([0 * yb, yb]))
        diag["boundary"].append(float(np.sqrt(np.sum(np.abs(ub) ** 2) * hb)))
        diag["boundary_exact_free"].append(float(np.sqrt(np.sum(np.abs(exact_free_s(0 * yb, yb, t, s)) ** 2) * hb)))
        u = g.evaluate(fr, pts).reshape(X.shape)
        ex = np.where(left, exact_wall_s(X, Y, t, s), 0)
        diag["norm_left"].append(float(np.sqrt(np.sum(np.abs(u[left]) ** 2)) * h))
        diag["norm_right"].append(float(np.sqrt(np.sum(np.abs(u[~left]) ** 2)) * h))
        diag["error"].append(float(np.sqrt(np.sum(np.abs((u - ex)[left]) ** 2)) * h))
    for ts in SNAP_T:
        k = int(round((ts - problem.T0) / g.FRAME_DT))
        fr = frames[k]
        uh = g.evaluate(fr, np.stack([SX.ravel(), SY.ravel()])).reshape(SX.shape) if np.all(np.isfinite(fr)) else np.full(SX.shape, np.nan)
        snaps[float(times[k])] = (uh, exact_wall_s(SX, SY, times[k], s) * (SX < 0))
    path = run_file(s, deg, eps, n, problem.CACHE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"s": s, "deg": deg, "eps": eps, "N": n, "T": T, "fit_error": fit_error, "times": times,
                     "frames": frames, "gn_ratios": ratios, "runtime": runtime, "diag": diag, "snaps": snaps,
                     "snap_grid": (sx, sy), "n_real": g.N_REAL, "nz": g.NZ, "nb": g.NB}, f)
    print(json.dumps({"s": s, "deg": deg, "eps": eps, "N": n, "runtime": runtime}), flush=True)


def run_all():
    import problem
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
               OMP_NUM_THREADS="1")
    log = os.path.join(OUT, "logs")
    os.makedirs(log, exist_ok=True)

    def launch(jobs, width):
        running = []
        for args, name in jobs:
            while len([p for p in running if p.poll() is None]) >= width:
                time.sleep(2)
            running.append(subprocess.Popen(["caffeinate", "-i", sys.executable, __file__] + args, env=env,
                                            stdout=open(os.path.join(log, name + ".log"), "w"), stderr=subprocess.STDOUT))
        for p in running:
            p.wait()

    launch([(["fit", str(s), str(d)], f"fit_s{s:g}_deg{d}") for s in SS for d in DEGS
            if not os.path.exists(os.path.join(problem.CACHE, fit_name(s, d) + ".pickle"))], 12)
    launch([(["run", str(s), str(d), str(e), str(N)], f"run_s{s:g}_deg{d}_eps{e:g}") for e in EPSS for d in DEGS
            for s in SS if not os.path.exists(run_file(s, d, e, N, problem.CACHE))], 12)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import problem
    os.makedirs(OUT, exist_ok=True)
    runs = {}
    for s in SS:
        for d in DEGS:
            for e in EPSS:
                p = run_file(s, d, e, N, problem.CACHE)
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        runs[s, d, e] = pickle.load(f)
    colors = {0.5: "#1f77b4", 1.0: "#2ca02c", 2.0: "#ff7f0e", 4.0: "#d62728"}
    sq = np.sqrt(problem.DELTA)
    for e in EPSS:
        fig, axes = plt.subplots(4, len(DEGS), figsize=(5 * len(DEGS), 13), sharex=True, sharey="row")
        for j, d in enumerate(DEGS):
            for s in SS:
                if (s, d, e) not in runs:
                    continue
                r = runs[s, d, e]
                t, D = r["times"], r["diag"]
                lab = rf"$\sigma_c = {s:g}\sqrt{{\delta}} = {s * sq:.2f}$"
                axes[0, j].semilogy(t, D["boundary"], color=colors[s], label=lab)
                axes[0, j].semilogy(t, D["boundary_exact_free"], color=colors[s], ls=":", lw=1)
                axes[1, j].semilogy(t, np.array(D["boundary"]) / np.array(D["norm_left"]), color=colors[s], label=lab)
                axes[2, j].semilogy(t, D["norm_right"], color=colors[s], label=lab)
                axes[3, j].semilogy(t, D["error"], color=colors[s], label=lab)
            axes[0, j].set_title(f"polynomial degree {d}")
            for ax in axes[:, j]:
                ax.axvline(np.pi / 2, color="0.6", lw=0.8, ls="--")
                ax.set_ylim(1e-8, 10)
                ax.grid(True, which="both", alpha=0.3)
            axes[-1, j].set_xlabel("t")
        axes[0, 0].set_ylabel(r"$\|u_h\|_{L^2(x=0)}$ (dotted: $\|u_{free}\|_{L^2(x=0)}$)")
        axes[1, 0].set_ylabel(r"$\|u_h\|_{L^2(x=0)} / \|u_h\|_{L^2(x<0)}$")
        axes[2, 0].set_ylabel(r"$\|u_h\|_{L^2(x>0)}$")
        axes[3, 0].set_ylabel(r"$\|u_h - u\|_{L^2(x<0)}$")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(rf"one Gaussian packet $\times$ polynomial, complete wall $x \geq 0$, $\delta = {problem.DELTA:g}$, "
                     rf"$V = x^2/2$, $u_0$ at rest at $(-4, 0)$, $\sigma_y = 1.5$, x-width at the contact $t = \pi/2$: "
                     rf"$\sigma_c$" + f"\nLM fit of u_0, then N = {N} steps to T = {T:g} (tau = {T / N:g}), eps = {e:g}, "
                     f"GN {problem.GN_STEPS}, Jacobian every iteration; dashed: t = pi/2", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out = os.path.join(OUT, f"boundary_d{problem.DELTA:g}_eps{e:g}.png")
        fig.savefig(out, dpi=90)
        plt.close(fig)
        print(out)
        for d in DEGS:  # snapshots |u_h|^2 and |u_h - u|^2
            sel = [s for s in SS if (s, d, e) in runs]
            if not sel:
                continue
            ts = sorted(runs[sel[0], d, e]["snaps"])
            fig, axes = plt.subplots(2 * len(sel), len(ts), figsize=(2.4 * len(ts), 2.6 * 2 * len(sel)),
                                     sharex=True, sharey=True)
            for i, s in enumerate(sel):
                r = runs[s, d, e]
                sx, sy = r["snap_grid"]
                for k, tk in enumerate(ts):
                    uh, ex = r["snaps"][tk]
                    vm = np.nanmax(np.abs(ex) ** 2)
                    a0, a1 = axes[2 * i, k], axes[2 * i + 1, k]
                    a0.pcolormesh(sx, sy, (np.abs(uh) ** 2).T, cmap="magma", vmin=0, vmax=vm, shading="auto", rasterized=True)
                    a1.pcolormesh(sx, sy, np.maximum(np.abs(uh - ex) ** 2, 1e-8).T, cmap="magma",
                                  norm=matplotlib.colors.LogNorm(1e-6, 1), shading="auto", rasterized=True)
                    for a in (a0, a1):
                        a.axvline(0, color="c", lw=0.8)
                        a.set_aspect("equal")
                    a0.set_title(rf"$\sigma_c={s * sq:.2f}$, t = {tk:.2f}: $|u_h|^2$", fontsize=8)
                    a1.set_title(r"$|u_h - u|^2$ (x<0: exact)", fontsize=8)
            fig.suptitle(f"one packet, degree {d}, eps = {e:g}, N = {N}; cyan: the wall x = 0", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.98))
            out = os.path.join(OUT, f"solution_d{problem.DELTA:g}_deg{d}_eps{e:g}.png")
            fig.savefig(out, dpi=80)
            plt.close(fig)
    for (s, d, e), r in runs.items():  # all parameters over time (Re / Im)
        W = np.array(r["frames"])[:, :-1]
        t = r["times"]
        nr, nz = r["n_real"], r["nz"]
        names = ["a_x", "a_y", "b_x", "b_y", "g_x", "g_y"] + ["p_x", "p_y", "zeta"] + [f"c_{k}" for k in range(r["nb"])]
        fig, axes = plt.subplots(2, len(names), figsize=(2.2 * len(names), 4.4), sharex=True)
        for k, nm in enumerate(names):
            re = W[:, k] if k < nr else W[:, nr + k - nr]
            im = None if k < nr else W[:, nr + nz + k - nr]
            axes[0, k].plot(t, re)
            axes[0, k].set_title(f"Re {nm}" if k >= nr else nm, fontsize=8)
            if im is not None:
                axes[1, k].plot(t, im, color="C1")
                axes[1, k].set_title(f"Im {nm}", fontsize=8)
            else:
                axes[1, k].axis("off")
            for a in axes[:, k]:
                a.axvline(np.pi / 2, color="0.6", lw=0.8, ls="--")
                a.tick_params(labelsize=7)
        fig.suptitle(rf"parameters of the packet, $\sigma_c = {s * sq:.2f}$, degree {d}, eps = {e:g}", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"parameters_d{problem.DELTA:g}_s{s:g}_deg{d}_eps{e:g}.png"), dpi=80)
        plt.close(fig)
    print(f"{'deg':>3} {'sigma_c':>7} {'eps':>6} | {'fit err':>8} | {'max bdry':>8} {'bdry@pi/2':>9} | "
          f"{'/free@pi/2':>10} {'int/free':>8} | {'err 1.2':>8} {'err pi/2':>8} {'err 2.2':>8} {'err 3':>8} | {'mass x>0 @3':>11} | runtime")
    for (s, d, e), r in sorted(runs.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
        D, t = r["diag"], r["times"]
        at = lambda key, tt: D[key][int(round(tt / 0.01))]
        print(f"{d:>3} {s * sq:>7.2f} {e:>6g} | {r['fit_error']:>8.1e} | {np.nanmax(D['boundary']):>8.2e} "
              f"{at('boundary', np.pi / 2):>9.2e} {at('boundary', np.pi / 2) / at('boundary_exact_free', np.pi / 2):>10.2f} "
              f"{np.sqrt(np.nansum(np.square(D['boundary'])) / np.nansum(np.square(D['boundary_exact_free']))):>8.2f} | {at('error', 1.2):>8.2e} {at('error', np.pi / 2):>8.2e} "
              f"{at('error', 2.2):>8.2e} {at('error', 3.0):>8.2e} | {at('norm_right', 3.0) ** 2:>11.2e} | "
              f"{r['runtime']:.0f} s")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fit":
        os.environ["MINI_DEG"] = sys.argv[3]
        fit(float(sys.argv[2]), int(sys.argv[3]))
    elif mode == "run":
        os.environ["MINI_DEG"] = sys.argv[3]
        run(float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
    elif mode == "all":
        run_all()
    elif mode == "plot":
        plot()
